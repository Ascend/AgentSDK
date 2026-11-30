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

import logging
import re
from collections.abc import Mapping, MutableMapping, Set
from copy import deepcopy
from typing import Any, Callable
from uuid import uuid4

from omegaconf import OmegaConf, open_dict

from aura.trainer.config_validation.access import MISSING, get_config_value
from aura.trainer.config_validation.context import ValidationContext, ValidationOptions
from aura.trainer.config_validation.factory import build_default_registry
from aura.trainer.config_validation.models import ConfigValidationError, ValidationReport
from aura.trainer.config_validation.reporter import log_validation_report, write_json_report
from aura.trainer.config_validation.settings import load_validation_options
from aura.trainer.config_validation.validator import ConfigValidator


TRAIN_EXECUTOR_SCOPES = frozenset({"consistency", "paths", "mode"})
FULLY_ASYNC_TASK_RUNNER_SCOPES = frozenset({"aura", "verl", "linkage", "defaults"})
PRE_RAY_SCOPES = TRAIN_EXECUTOR_SCOPES | FULLY_ASYNC_TASK_RUNNER_SCOPES
HYBRID_TRAIN_EXECUTOR_SCOPES = frozenset({"defaults", "mode"})
HYBRID_TASK_RUNNER_SCOPES = frozenset({"verl"})
HYBRID_PRE_RAY_SCOPES = HYBRID_TRAIN_EXECUTOR_SCOPES | HYBRID_TASK_RUNNER_SCOPES
TRAIN_EXECUTOR_STAGE = "train_executor"
FULLY_ASYNC_TASK_RUNNER_STAGE = "fully_async_task_runner"
HYBRID_TASK_RUNNER_STAGE = "hybrid_task_runner"
SOURCE_MAP_TRANSPORT_KEY = "_aura_config_validation_source_map"
REPORT_RUN_ID_TRANSPORT_KEY = "_aura_config_validation_run_id"
WORK_MODE_TRANSPORT_KEY = "_aura_config_validation_work_mode"
_LOGGER = logging.getLogger(__name__)


def validate_startup_config(
    train_config: Any,
    *,
    rollout_config: Any = None,
    work_mode: str = "",
    scopes: Set[str],
    source_map: Mapping[str, str] | None = None,
    metadata: Mapping[str, Any] | None = None,
    options: ValidationOptions | None = None,
    logger: Any = None,
    stage: str | None = None,
    run_id: str | None = None,
) -> ValidationReport:
    """Run one startup validation stage and apply its reporting controls."""
    selected_scopes = _normalize_scopes(scopes)
    resolved_run_id = _resolve_run_id(stage, run_id)
    resolved_options = options if options is not None else load_validation_options(train_config)
    context = ValidationContext(
        train_config=train_config,
        rollout_config=rollout_config,
        work_mode=work_mode,
        source_map={} if source_map is None else source_map,
        options=resolved_options,
        metadata=_validation_metadata(train_config, metadata),
    )
    validator = ConfigValidator(build_default_registry())
    execute_kwargs = {"scopes": selected_scopes, "logger": logger}
    if stage is not None:
        execute_kwargs.update({"stage": stage, "run_id": resolved_run_id})
    return validator.execute(context, **execute_kwargs)


def validate_preflight_config(
    train_config: Any,
    *,
    rollout_config: Any = None,
    work_mode: str = "",
    source_map: Mapping[str, str] | None = None,
) -> ValidationReport:
    """Report preflight errors before enforcing strict mode; keep successful checks silent."""
    context = ValidationContext(
        train_config=train_config,
        rollout_config=rollout_config,
        work_mode=work_mode,
        source_map={} if source_map is None else source_map,
        options=load_validation_options(train_config),
        metadata=_validation_metadata(train_config),
    )
    report = ConfigValidator(build_default_registry()).validate(
        context,
        scopes=set(HYBRID_PRE_RAY_SCOPES if work_mode == "hybrid" else PRE_RAY_SCOPES),
    )
    if report.has_errors:
        log_validation_report(report, _LOGGER, context.options.show_config_summary)
        if context.options.report_path:
            try:
                write_json_report(report, context.options.report_path)
            except OSError as exc:
                _LOGGER.error(
                    "Cannot write configuration validation report to %s: %s. "
                    "Check report_path permissions or choose a writable local path.",
                    context.options.report_path, exc,
                )
        if context.options.strict:
            raise ConfigValidationError(report)
    return report


def _validation_metadata(train_config: Any, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Infer task hints at every startup boundary without transporting extra config fields."""
    resolved = dict(metadata) if metadata is not None else {}
    if "task_type" in resolved or "task" in resolved:
        return resolved
    names = [get_config_value(train_config, path, default="")
             for path in ("trainer.project_name", "trainer.experiment_name")]
    task_types = {token for name in names if isinstance(name, str)
                  for token in re.findall(r"[a-z]+", name.lower()) if token in {"math", "code"}}
    if task_types:
        resolved["task_type"] = " ".join(sorted(task_types))
    return resolved


def _normalize_scopes(scopes: Set[str]) -> set[str]:
    if isinstance(scopes, (str, bytes)) or not isinstance(scopes, Set):
        raise TypeError("scopes must be a set of scope names")
    selected_scopes = set(scopes)
    if not selected_scopes:
        raise ValueError("scopes must not be empty")
    if any(not isinstance(scope, str) or not scope.strip() for scope in selected_scopes):
        raise ValueError("scopes must contain non-empty strings")
    return selected_scopes


def new_validation_run_id() -> str:
    """Create an identifier shared by all validation stages in one training run."""
    return uuid4().hex


def prepare_train_config_for_dispatch(
    train_config: Any,
    source_map: Mapping[str, str],
    report_run_id: str | None = None,
    *,
    work_mode: str | None = None,
) -> Any:
    """Copy a train config and attach validation metadata for the remote runner."""
    normalized_source_map = _normalize_source_map(source_map)
    normalized_run_id = _normalize_run_id(report_run_id)
    if work_mode is not None and (
        not isinstance(work_mode, str) or work_mode not in {"one_step_off", "hybrid", "fully_async"}
    ):
        raise ValueError("work_mode must be one_step_off, hybrid or fully_async")
    if not normalized_source_map and normalized_run_id is None and work_mode is None:
        return train_config

    dispatched_config = deepcopy(train_config)
    if OmegaConf.is_config(dispatched_config):
        OmegaConf.update(
            dispatched_config,
            SOURCE_MAP_TRANSPORT_KEY,
            normalized_source_map,
            force_add=True,
        )
        if normalized_run_id is not None:
            OmegaConf.update(
                dispatched_config,
                REPORT_RUN_ID_TRANSPORT_KEY,
                normalized_run_id,
                force_add=True,
            )
        if work_mode is not None:
            OmegaConf.update(dispatched_config, WORK_MODE_TRANSPORT_KEY, work_mode, force_add=True)
    elif isinstance(dispatched_config, MutableMapping):
        dispatched_config[SOURCE_MAP_TRANSPORT_KEY] = normalized_source_map
        if normalized_run_id is not None:
            dispatched_config[REPORT_RUN_ID_TRANSPORT_KEY] = normalized_run_id
        if work_mode is not None:
            dispatched_config[WORK_MODE_TRANSPORT_KEY] = work_mode
    else:
        raise TypeError("train_config must be an OmegaConf config or mutable mapping")
    return dispatched_config


def _take_value(train_config: Any, key: str, normalize: Callable[[Any], Any], default: Any = MISSING) -> Any:
    """Normalize transported metadata before removing it from a mutable config."""
    value = get_config_value(train_config, key, default=default)
    normalized = normalize(value)
    if value is MISSING:
        return normalized
    if OmegaConf.is_config(train_config):
        with open_dict(train_config):
            train_config.pop(key, None)
    elif isinstance(train_config, MutableMapping):
        train_config.pop(key, None)
    else:
        raise TypeError("train_config must be an OmegaConf config or mutable mapping")
    return normalized


def take_dispatched_work_mode(train_config: Any, default: str) -> str:
    """Consume the actual training mode before a shared runner validates config."""
    def normalize(work_mode):
        if not isinstance(work_mode, str) or work_mode not in {"one_step_off", "hybrid", "fully_async"}:
            raise ValueError("Invalid dispatched validation work_mode")
        return work_mode

    return _take_value(train_config, WORK_MODE_TRANSPORT_KEY, normalize, default=default)


def take_dispatched_source_map(train_config: Any) -> dict[str, str]:
    """Remove and return provenance transported inside a remote train config."""
    return _take_value(
        train_config, SOURCE_MAP_TRANSPORT_KEY,
        lambda value: {} if value is MISSING else _normalize_source_map(value),
    )


def take_dispatched_report_run_id(train_config: Any) -> str | None:
    """Remove and return the cross-process validation run identifier."""
    return _take_value(
        train_config, REPORT_RUN_ID_TRANSPORT_KEY,
        lambda value: None if value is MISSING else _normalize_run_id(value),
    )


def _normalize_source_map(source_map: Mapping[str, str]) -> dict[str, str]:
    if OmegaConf.is_config(source_map):
        source_map = OmegaConf.to_container(source_map, resolve=True)
    if not isinstance(source_map, Mapping):
        raise TypeError("source_map must be a mapping")
    normalized = dict(source_map)
    if any(not isinstance(path, str) or not path for path in normalized):
        raise ValueError("source_map paths must be non-empty strings")
    if any(not isinstance(source, str) or not source for source in normalized.values()):
        raise ValueError("source_map labels must be non-empty strings")
    return normalized


def _normalize_run_id(run_id: str | None) -> str | None:
    if run_id is None:
        return None
    if not isinstance(run_id, str):
        raise TypeError("report_run_id must be a string or None")
    if not run_id.strip():
        raise ValueError("report_run_id must not be empty")
    return run_id


def _resolve_run_id(stage: str | None, run_id: str | None) -> str | None:
    if stage is None:
        if run_id is not None:
            raise ValueError("run_id requires a validation stage")
        return None
    if not isinstance(stage, str) or not stage.strip():
        raise ValueError("stage must be a non-empty string")
    return _normalize_run_id(run_id) or new_validation_run_id()
