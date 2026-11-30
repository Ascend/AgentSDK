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

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from aura.trainer.config_validation.access import MISSING, get_config_value
from aura.trainer.config_validation.sources import USER_EXPLICIT, build_source_map, merge_source_maps


def build_hydra_train_source_maps(
    conf: Any,
    *,
    primary_config_path: str | Path,
    aura_config_dir: str | Path,
    task_overrides: Sequence[str] = (),
) -> dict[str, dict[str, str]]:
    """Rebuild per-training-instance provenance from Hydra's three input layers."""
    primary_path = Path(primary_config_path)
    aura_dir = Path(aura_config_dir)
    primary = OmegaConf.load(primary_path)
    aura_template_name = _find_packaged_default(primary, "verl_conf")
    if aura_template_name is None:
        return {}

    aura_root = aura_dir.resolve()
    aura_path = (aura_root / f"{aura_template_name}.yaml").resolve()
    try:
        aura_path.relative_to(aura_root)
    except ValueError as exc:
        raise ValueError("Aura default configuration must stay inside aura_config_dir") from exc
    aura_layer = _without_defaults(OmegaConf.load(aura_path)) if aura_path.is_file() else {}
    user_train_layer = get_config_value(primary, "verl_conf", default={})
    if not isinstance(_plain(user_train_layer), Mapping):
        raise TypeError("The primary configuration's verl_conf override must be a mapping")

    final_instances = get_config_value(conf, "train_instances", default=())
    raw_instances = get_config_value(primary, "train_instances", default=())
    if not _is_sequence_container(final_instances):
        return {}

    source_maps: dict[str, dict[str, str]] = {}
    for index, instance in enumerate(final_instances):
        if get_config_value(instance, "executor_kwargs.train_engine") != "verl":
            continue

        name = get_config_value(instance, "name")
        final_train = get_config_value(instance, "executor_kwargs.train_config")
        if not isinstance(name, str) or not name or final_train is MISSING:
            continue

        train_sources = build_source_map(
            verl_default=final_train,
            aura_default=aura_layer,
            user_explicit=user_train_layer,
            namespace="train_config",
        )

        raw_rollout = _sequence_item(raw_instances, index)
        raw_rollout = get_config_value(raw_rollout, "executor_kwargs.rollout_config", default={})
        rollout_sources = build_source_map(
            user_explicit=raw_rollout,
            namespace="rollout_config",
        )
        source_map = merge_source_maps(train_sources, rollout_sources)
        _apply_task_override_sources(source_map, task_overrides, index)
        source_maps[name] = source_map

    return source_maps


def build_current_hydra_train_source_maps(conf: Any) -> dict[str, dict[str, str]]:
    """Build provenance for the active Aura Hydra job, or return empty outside Hydra."""
    try:
        from hydra.core.hydra_config import HydraConfig

        hydra_conf = HydraConfig.get()
        config_name = hydra_conf.job.config_name
        task_overrides = tuple(hydra_conf.overrides.task)
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        return {}

    if not isinstance(config_name, str) or not config_name.strip():
        return {}

    config_root = Path(__file__).resolve().parents[3] / "configs" / "train"
    relative_name = Path(config_name)
    if relative_name.suffix not in {".yaml", ".yml"}:
        relative_name = relative_name.with_suffix(".yaml")
    primary_path = (config_root / relative_name).resolve()
    try:
        primary_path.relative_to(config_root.resolve())
    except ValueError:
        return {}
    if not primary_path.is_file():
        return {}

    return build_hydra_train_source_maps(
        conf,
        primary_config_path=primary_path,
        aura_config_dir=config_root / "verl_conf",
        task_overrides=task_overrides,
    )


def _find_packaged_default(config: Any, package: str) -> str | None:
    defaults = get_config_value(config, "defaults", default=())
    if not _is_sequence_container(defaults):
        return None

    suffix = f"@{package}"
    for entry in defaults:
        if isinstance(entry, str) and entry.endswith(suffix):
            return entry[: -len(suffix)]
        plain_entry = _plain(entry)
        if isinstance(plain_entry, Mapping):
            for key, value in plain_entry.items():
                if str(key).endswith(suffix) and isinstance(value, str):
                    return value
    return None


def _without_defaults(config: Any) -> dict[str, Any]:
    plain_config = _plain(config)
    if not isinstance(plain_config, Mapping):
        raise TypeError("Aura default configuration must be a mapping")
    result = dict(plain_config)
    result.pop("defaults", None)
    return result


def _apply_task_override_sources(source_map: dict[str, str], overrides: Sequence[str], index: int) -> None:
    prefixes = (
        ("verl_conf.", "train_config."),
        (f"train_instances.{index}.executor_kwargs.train_config.", "train_config."),
        (f"train_instances.{index}.executor_kwargs.rollout_config.", "rollout_config."),
    )
    for override in overrides:
        if not isinstance(override, str) or "=" not in override:
            continue
        path = override.split("=", 1)[0].lstrip("+~")
        for prefix, namespace in prefixes:
            if path.startswith(prefix) and len(path) > len(prefix):
                source_map[f"{namespace}{path[len(prefix):]}"] = USER_EXPLICIT
                break


def _sequence_item(value: Any, index: int) -> Any:
    if _is_sequence_container(value) and index < len(value):
        return value[index]
    return {}


def _is_sequence_container(value: Any) -> bool:
    return OmegaConf.is_list(value) or (
        isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))
    )


def _plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=False)
    return value
