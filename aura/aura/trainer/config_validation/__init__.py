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

from aura.trainer.config_validation.access import MISSING, get_config_value, has_config_value
from aura.trainer.config_validation.context import ValidationContext, ValidationOptions
from aura.trainer.config_validation.factory import build_default_registry
from aura.trainer.config_validation.models import (
    ConfigValidationError,
    Severity,
    ValidationIssue,
    ValidationReport,
    merge_validation_reports,
)
from aura.trainer.config_validation.provenance import (
    build_current_hydra_train_source_maps,
    build_hydra_train_source_maps,
)
from aura.trainer.config_validation.registry import RuleRegistry, ValidationRule
from aura.trainer.config_validation.reporter import (
    log_validation_report,
    write_aggregated_json_report,
    write_json_report,
)
from aura.trainer.config_validation.settings import STRICT_ENV_VAR, load_validation_options
from aura.trainer.config_validation.startup import (
    FULLY_ASYNC_TASK_RUNNER_SCOPES,
    FULLY_ASYNC_TASK_RUNNER_STAGE,
    PRE_RAY_SCOPES,
    REPORT_RUN_ID_TRANSPORT_KEY,
    SOURCE_MAP_TRANSPORT_KEY,
    TRAIN_EXECUTOR_SCOPES,
    TRAIN_EXECUTOR_STAGE,
    new_validation_run_id,
    prepare_train_config_for_dispatch,
    take_dispatched_report_run_id,
    take_dispatched_source_map,
    validate_preflight_config,
    validate_startup_config,
)
from aura.trainer.config_validation.sources import (
    AURA_DEFAULT,
    USER_EXPLICIT,
    VERL_DEFAULT,
    build_source_map,
    merge_source_maps,
)
from aura.trainer.config_validation.validator import ConfigValidator

__all__ = [
    "AURA_DEFAULT",
    "ConfigValidationError",
    "ConfigValidator",
    "FULLY_ASYNC_TASK_RUNNER_SCOPES",
    "FULLY_ASYNC_TASK_RUNNER_STAGE",
    "MISSING",
    "PRE_RAY_SCOPES",
    "RuleRegistry",
    "REPORT_RUN_ID_TRANSPORT_KEY",
    "Severity",
    "STRICT_ENV_VAR",
    "SOURCE_MAP_TRANSPORT_KEY",
    "TRAIN_EXECUTOR_SCOPES",
    "TRAIN_EXECUTOR_STAGE",
    "USER_EXPLICIT",
    "VERL_DEFAULT",
    "ValidationContext",
    "ValidationIssue",
    "ValidationOptions",
    "ValidationReport",
    "ValidationRule",
    "build_default_registry",
    "build_current_hydra_train_source_maps",
    "build_hydra_train_source_maps",
    "build_source_map",
    "get_config_value",
    "has_config_value",
    "log_validation_report",
    "load_validation_options",
    "merge_source_maps",
    "merge_validation_reports",
    "new_validation_run_id",
    "prepare_train_config_for_dispatch",
    "take_dispatched_report_run_id",
    "take_dispatched_source_map",
    "validate_preflight_config",
    "validate_startup_config",
    "write_aggregated_json_report",
    "write_json_report",
]
