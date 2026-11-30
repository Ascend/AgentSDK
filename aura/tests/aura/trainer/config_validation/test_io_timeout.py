#!/usr/bin/env python3
# coding=utf-8
# -------------------------------------------------------------------------
# This file is part of the AgentSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# AgentSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
"""Bound filesystem checks without waiting for stuck workers during process exit."""

import json
from threading import Event
from time import perf_counter
from unittest.mock import Mock

import pytest

from aura.trainer.config_validation import (
    ConfigValidationError, RuleRegistry, Severity,
    ValidationContext, ValidationIssue, ValidationOptions, ValidationRule,
)
from aura.trainer.config_validation.validator import ConfigValidator


class IoRule(ValidationRule):
    io_bound = True
    scopes = frozenset({"paths"})
    path = "extras.data_loader.train_data_path"

    def __init__(self, rule_id, check):
        self.rule_id = rule_id
        self.check = check

    def validate(self, context):
        return self.check()


def issue(rule_id):
    return ValidationIssue(rule_id=rule_id, severity=Severity.ERROR, path="test", value="invalid", expected="valid")


def validator_for(*rules):
    registry = RuleRegistry()
    registry.register_many(rules)
    return ConfigValidator(registry)


@pytest.mark.parametrize("strict", [True, False])
def test_timeout_keeps_completed_results_and_is_visible_in_report_and_logs(tmp_path, caplog, strict):
    release = Event()
    blocked = IoRule("paths.blocked", lambda: release.wait())
    memory = IoRule("memory.invalid", lambda: [issue("memory.invalid")])
    memory.io_bound = False
    validator = validator_for(memory, blocked, IoRule("paths.invalid", lambda: [issue("paths.invalid")]))
    report_path = tmp_path / "validation.json"
    context = ValidationContext(train_config={}, options=ValidationOptions(
        strict=strict, io_timeout=0.1, max_io_workers=2, report_path=str(report_path),
    ))
    logger = Mock()
    started = perf_counter()
    try:
        if strict:
            with pytest.raises(ConfigValidationError) as error:
                validator.execute(context, logger=logger)
            report = error.value.report
        else:
            report = validator.execute(context, logger=logger)
        assert perf_counter() - started < 2
        assert [item.rule_id for item in report.issues] == [
            "memory.invalid", "paths.blocked.timeout", "paths.invalid",
        ]
        timeout = report.issues[1]
        assert timeout.severity is Severity.ERROR
        assert timeout.path == blocked.path
        assert timeout.value == {"io_timeout": 0.1}
        assert "paths.blocked" in timeout.message
        assert "NFS" in timeout.suggestion
        assert json.loads(report_path.read_text(encoding="utf-8"))["valid"] is False
        assert "paths.blocked" in caplog.text
        assert "io_timeout=0.1" in caplog.text
        logger.error.assert_called()
    finally:
        release.set()


def test_queued_rules_are_cancelled_and_do_not_start_after_timeout():
    release, entered, finished = Event(), Event(), Event()
    queued_check = Mock(return_value=[])

    def block():
        entered.set()
        release.wait()
        finished.set()
        return []

    validator = validator_for(IoRule("paths.running", block), IoRule("paths.queued", queued_check))
    try:
        report = validator.validate(ValidationContext(
            train_config={}, options=ValidationOptions(max_io_workers=1, io_timeout=0.1),
        ))
        assert entered.is_set()
        assert {item.rule_id for item in report.issues} == {"paths.running.timeout", "paths.queued.timeout"}
        queued_check.assert_not_called()
    finally:
        release.set()
        assert finished.wait(timeout=2)
    queued_check.assert_not_called()


def test_all_pending_rules_share_one_deadline():
    release = Event()
    validator = validator_for(*(IoRule(f"paths.blocked.{index}", lambda: release.wait()) for index in range(4)))
    try:
        started = perf_counter()
        report = validator.validate(ValidationContext(
            train_config={}, options=ValidationOptions(max_io_workers=4, io_timeout=0.1),
        ))
        assert perf_counter() - started < 1
        assert report.error_count == 4
        assert all(item.rule_id.endswith(".timeout") for item in report.issues)
    finally:
        release.set()


def test_rule_exception_is_not_misreported_as_a_timeout():
    def fail():
        raise OSError("storage unavailable")

    report = validator_for(IoRule("paths.broken", fail)).validate(ValidationContext(train_config={}))
    assert [item.rule_id for item in report.issues] == ["paths.broken.internal"]
    assert "storage unavailable" in report.issues[0].message


def test_process_exit_inside_rule_is_aggregated_without_losing_other_results():
    def fail():
        raise SystemExit("unexpected rule exit")

    report = validator_for(IoRule("paths.exit", fail), IoRule("paths.ok", lambda: [])).validate(
        ValidationContext(train_config={}),
    )
    assert [item.rule_id for item in report.issues] == ["paths.exit.internal"]


def test_no_io_rules_do_not_start_workers(monkeypatch):
    from aura.trainer.config_validation import validator

    worker = Mock(side_effect=AssertionError("No I/O worker should start"))
    monkeypatch.setattr(validator, "Thread", worker)
    assert validator_for().validate(ValidationContext(train_config={})).valid
    worker.assert_not_called()
