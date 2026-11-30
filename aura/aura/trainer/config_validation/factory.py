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

from aura.trainer.config_validation.registry import RuleRegistry
from aura.trainer.config_validation.rules.parallelism import build_parallelism_rules
from aura.trainer.config_validation.rules.validation_samples import ValidationSamplesRule
from aura.trainer.config_validation.rules.modes import ModeCompatibilityRule
from aura.trainer.config_validation.rules.fully_async import FullyAsyncSamplingRule, FullyAsyncStepBudgetRule
from aura.trainer.config_validation.rules import (
    build_aura_rules,
    build_consistency_rules,
    build_default_notice_rules,
    build_linkage_rules,
    build_path_rules,
    build_verl_rules,
)


def build_default_registry() -> RuleRegistry:
    """Build a new registry containing all built-in validation rules."""
    registry = RuleRegistry()
    registry.register_many(build_aura_rules())
    registry.register_many(build_verl_rules())
    registry.register_many(build_consistency_rules())
    registry.register_many(build_path_rules())
    registry.register_many(build_linkage_rules())
    registry.register_many(build_default_notice_rules())
    registry.register_many(build_parallelism_rules())
    registry.register(ValidationSamplesRule())
    registry.register(ModeCompatibilityRule())
    registry.register(FullyAsyncSamplingRule())
    registry.register(FullyAsyncStepBudgetRule())
    return registry
