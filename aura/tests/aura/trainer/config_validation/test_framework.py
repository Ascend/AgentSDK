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

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from aura.trainer.config_validation import (
    ConfigValidationError,
    MISSING,
    RuleRegistry,
    Severity,
    ValidationContext,
    ValidationIssue,
    ValidationOptions,
    ValidationReport,
    ValidationRule,
    get_config_value,
    has_config_value,
)
from aura.trainer.config_validation.reporter import write_aggregated_json_report, write_json_report
from aura.trainer.config_validation.validator import ConfigValidator


class StaticRule(ValidationRule):
    def __init__(
        self,
        rule_id,
        issues=None,
        scopes=frozenset({"common"}),
        io_bound=False,
        default_value_notice=False,
    ):
        self.rule_id = rule_id
        self.issues = issues or []
        self.scopes = scopes
        self.io_bound = io_bound
        self.default_value_notice = default_value_notice

    def validate(self, context):
        return self.issues


class BrokenRule(ValidationRule):
    rule_id = "test.broken"

    def validate(self, context):
        raise RuntimeError("broken rule")


class BarrierRule(ValidationRule):
    scopes = frozenset({"paths"})
    io_bound = True

    def __init__(self, rule_id, barrier):
        self.rule_id = rule_id
        self._barrier = barrier

    def validate(self, context):
        self._barrier.wait(timeout=2)
        return []


def make_issue(rule_id="test.error", severity=Severity.ERROR):
    return ValidationIssue(
        rule_id=rule_id,
        severity=severity,
        path="trainer.device",
        value="cuda",
        expected="npu",
        source="user_explicit",
        message="Unsupported device.",
        suggestion="Set trainer.device to npu.",
    )


def test_registry_registers_and_filters_rules():
    registry = RuleRegistry()
    common_rule = StaticRule("test.common")
    path_rule = StaticRule("test.path", scopes=frozenset({"paths"}))

    registry.register_many([common_rule, path_rule])

    assert len(registry) == 2
    assert registry.get_rules({"paths"}) == (path_rule,)
    assert registry.get_rules() == (common_rule, path_rule)


def test_registry_rejects_duplicate_rule_ids():
    registry = RuleRegistry()
    registry.register(StaticRule("test.duplicate"))

    with pytest.raises(ValueError, match="Duplicate validation rule"):
        registry.register(StaticRule("test.duplicate"))


def test_validator_aggregates_and_sorts_all_severities():
    registry = RuleRegistry()
    registry.register(StaticRule("test.info", [make_issue("test.info", Severity.INFO)]))
    registry.register(StaticRule("test.error", [make_issue("test.error", Severity.ERROR)]))
    registry.register(StaticRule("test.warning", [make_issue("test.warning", Severity.WARNING)]))

    report = ConfigValidator(registry).validate(ValidationContext(train_config={"trainer": {"device": "cuda"}}))

    assert [issue.severity for issue in report.issues] == [Severity.ERROR, Severity.WARNING, Severity.INFO]
    assert report.error_count == 1
    assert report.warning_count == 1
    assert report.info_count == 1
    assert report.valid is False


def test_validate_or_raise_raises_only_after_aggregation_in_strict_mode():
    registry = RuleRegistry()
    registry.register(StaticRule("test.first", [make_issue("test.first")]))
    registry.register(StaticRule("test.second", [make_issue("test.second")]))
    validator = ConfigValidator(registry)

    with pytest.raises(ConfigValidationError) as exc_info:
        validator.validate_or_raise(ValidationContext(train_config={}))

    assert exc_info.value.report.error_count == 2

    report = validator.validate_or_raise(
        ValidationContext(train_config={}, options=ValidationOptions(strict=False))
    )
    assert report.error_count == 2


def test_execute_exports_report_before_enforcing_strict_mode(tmp_path):
    registry = RuleRegistry()
    registry.register(StaticRule("test.error", [make_issue()]))
    report_path = tmp_path / "strict-validation-report.json"
    context = ValidationContext(
        train_config={},
        options=ValidationOptions(strict=True, report_path=str(report_path)),
    )

    with pytest.raises(ConfigValidationError):
        ConfigValidator(registry).execute(context)

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["summary"]["error"] == 1


def test_staged_execute_exports_before_enforcing_strict_mode(tmp_path):
    registry = RuleRegistry()
    registry.register(StaticRule("test.error", [make_issue()]))
    report_path = tmp_path / "strict-staged-validation-report.json"
    context = ValidationContext(
        train_config={},
        options=ValidationOptions(strict=True, report_path=str(report_path)),
    )

    with pytest.raises(ConfigValidationError) as exc_info:
        ConfigValidator(registry).execute(
            context,
            stage="train_executor",
            run_id="run-1",
        )

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert exc_info.value.report.stages == ("train_executor",)
    assert payload["run_id"] == "run-1"
    assert payload["summary"]["error"] == 1


def test_broken_rule_becomes_an_internal_issue_without_stopping_other_rules():
    registry = RuleRegistry()
    registry.register(BrokenRule())
    registry.register(StaticRule("test.valid", [make_issue("test.valid", Severity.WARNING)]))

    report = ConfigValidator(registry).validate(ValidationContext(train_config={}))

    assert [issue.rule_id for issue in report.issues] == ["test.broken.internal", "test.valid"]
    assert report.error_count == 1
    assert report.warning_count == 1


def test_default_value_notices_can_be_disabled_without_hiding_errors():
    registry = RuleRegistry()
    registry.register(
        StaticRule(
            "test.default",
            [make_issue("test.default", Severity.WARNING)],
            default_value_notice=True,
        )
    )
    registry.register(StaticRule("test.error", [make_issue("test.error")]))
    context = ValidationContext(
        train_config={},
        options=ValidationOptions(show_default_warnings=False),
    )

    report = ConfigValidator(registry).validate(context)

    assert [issue.rule_id for issue in report.issues] == ["test.error"]


def test_io_bound_rules_execute_in_parallel():
    barrier = threading.Barrier(2)
    registry = RuleRegistry()
    registry.register(BarrierRule("test.path.one", barrier))
    registry.register(BarrierRule("test.path.two", barrier))

    report = ConfigValidator(registry).validate(ValidationContext(train_config={}), scopes={"paths"})

    assert report.issues == ()


def test_context_snapshot_and_source_lookup_are_detached():
    train_config = {"trainer": {"device": "npu"}}
    context = ValidationContext(
        train_config=train_config,
        rollout_config={"n_samples_per_prompt": 8},
        work_mode="one_step_off",
        source_map={"train_config.trainer.device": "user_explicit"},
    )

    snapshot = context.snapshot()
    snapshot["train_config"]["trainer"]["device"] = "cuda"

    assert train_config["trainer"]["device"] == "npu"
    assert context.source_for("trainer.device") == "user_explicit"
    assert context.source_for("trainer.unknown") == "unknown"


def test_config_access_supports_mappings_and_sequences():
    config = {"items": [{"value": 3}]}

    assert get_config_value(config, "items.0.value") == 3
    assert get_config_value(config, "items.1.value") is MISSING
    assert get_config_value(config, "items.1.value", None) is None
    assert has_config_value(config, "items.0.value") is True
    assert has_config_value(config, "items.1.value") is False


def test_json_report_contains_config_sources_issues_and_summary(tmp_path):
    registry = RuleRegistry()
    registry.register(StaticRule("test.error", [make_issue()]))
    context = ValidationContext(
        train_config={"trainer": {"device": "cuda"}},
        source_map={"train_config.trainer.device": "user_explicit"},
    )
    report = ConfigValidator(registry).validate(context)

    output_path = write_json_report(report, tmp_path / "validation-report.json")
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["schema_version"] == "1.0"
    assert payload["valid"] is False
    assert payload["config"]["train_config"]["trainer"]["device"] == "cuda"
    assert payload["sources"]["train_config.trainer.device"] == "user_explicit"
    assert payload["issues"][0]["path"] == "trainer.device"
    assert payload["summary"] == {"error": 1, "warning": 0, "info": 0}


def test_stage_reports_are_merged_and_duplicate_issues_record_both_stages(tmp_path):
    report_path = tmp_path / "aggregated-validation-report.json"
    duplicate = make_issue("test.duplicate")
    executor_report = ValidationReport(
        issues=(duplicate,),
        duration_ms=10.0,
        scopes=("paths",),
        config={"train_config": {"trainer": {"device": "cuda"}}, "rollout_config": {"n": 4}},
        sources={"train_config.trainer.device": "user_explicit"},
    ).with_stage("train_executor", "run-1")
    runner_report = ValidationReport(
        issues=(duplicate, make_issue("test.runner", Severity.WARNING)),
        duration_ms=20.0,
        scopes=("aura",),
        config={"train_config": {"trainer": {"device": "cuda"}}, "rollout_config": None},
        sources={"train_config.trainer.strategy": "aura_default"},
    ).with_stage("fully_async_task_runner", "run-1")

    write_aggregated_json_report(executor_report, report_path, "train_executor")
    merged = write_aggregated_json_report(runner_report, report_path, "fully_async_task_runner")
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert merged.error_count == 1
    assert merged.warning_count == 1
    assert merged.duration_ms == 30.0
    assert payload["stages"] == ["train_executor", "fully_async_task_runner"]
    assert payload["scopes"] == ["aura", "paths"]
    assert payload["config"]["rollout_config"] == {"n": 4}
    assert set(payload["stage_reports"]) == {"train_executor", "fully_async_task_runner"}
    duplicate_payload = next(issue for issue in payload["issues"] if issue["rule_id"] == "test.duplicate")
    assert duplicate_payload["stages"] == ["train_executor", "fully_async_task_runner"]


def test_repeated_stage_replaces_its_previous_result(tmp_path):
    report_path = tmp_path / "retry-validation-report.json"
    first = ValidationReport(issues=(make_issue("test.executor"),)).with_stage("train_executor", "run-1")
    stale = ValidationReport(issues=(make_issue("test.stale"),)).with_stage("fully_async_task_runner", "run-1")
    replacement = ValidationReport().with_stage("fully_async_task_runner", "run-1")

    write_aggregated_json_report(first, report_path, "train_executor")
    write_aggregated_json_report(stale, report_path, "fully_async_task_runner")
    write_aggregated_json_report(replacement, report_path, "fully_async_task_runner")
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert [issue["rule_id"] for issue in payload["issues"]] == ["test.executor"]
    assert payload["summary"] == {"error": 1, "warning": 0, "info": 0}


def test_new_run_id_resets_an_existing_aggregated_report(tmp_path):
    report_path = tmp_path / "new-run-validation-report.json"
    old_report = ValidationReport(issues=(make_issue("test.old"),)).with_stage("train_executor", "old-run")
    new_report = ValidationReport(issues=(make_issue("test.new"),)).with_stage("train_executor", "new-run")

    write_aggregated_json_report(old_report, report_path, "train_executor")
    write_aggregated_json_report(new_report, report_path, "train_executor")
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert payload["run_id"] == "new-run"
    assert [issue["rule_id"] for issue in payload["issues"]] == ["test.new"]


def test_concurrent_stage_writes_do_not_lose_a_report(tmp_path):
    report_path = tmp_path / "concurrent-validation-report.json"
    barrier = threading.Barrier(2)

    def write_stage(stage, rule_id):
        report = ValidationReport(issues=(make_issue(rule_id),)).with_stage(stage, "run-1")
        barrier.wait(timeout=2)
        write_aggregated_json_report(report, report_path, stage)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(write_stage, "train_executor", "test.executor"),
            executor.submit(write_stage, "fully_async_task_runner", "test.runner"),
        ]
        for future in futures:
            future.result(timeout=3)

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert {issue["rule_id"] for issue in payload["issues"]} == {"test.executor", "test.runner"}
    assert payload["stages"] == ["train_executor", "fully_async_task_runner"]
