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

from time import sleep

from aura.trainer.config_validation import (
    ConfigValidator,
    RuleRegistry,
    ValidationContext,
    ValidationOptions,
    ValidationRule,
    build_default_registry,
)


class DelayedIoRule(ValidationRule):
    scopes = frozenset({"paths"})
    io_bound = True

    def __init__(self, rule_id: str, delay_seconds: float):
        self.rule_id = rule_id
        self._delay_seconds = delay_seconds

    def validate(self, context):
        sleep(self._delay_seconds)
        return []


def test_non_filesystem_validation_completes_within_one_second():
    context = ValidationContext(train_config={})
    report = ConfigValidator(build_default_registry()).validate(
        context,
        scopes={"aura", "verl", "consistency", "linkage", "defaults"},
    )

    assert report.duration_ms <= 1000


def test_parallel_filesystem_validation_completes_within_two_seconds():
    registry = RuleRegistry()
    registry.register_many(DelayedIoRule(f"performance.path.{index}", 0.35) for index in range(6))
    context = ValidationContext(
        train_config={},
        options=ValidationOptions(max_io_workers=6),
    )

    report = ConfigValidator(registry).validate(context, scopes={"paths"})

    assert report.issues == ()
    assert report.duration_ms <= 2000
