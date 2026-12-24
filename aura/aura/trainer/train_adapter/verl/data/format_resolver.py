#!/usr/bin/env python3
# -*- coding: utf-8 -*-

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

"""Resolve the data source at startup without falling back on runtime failures."""
import errno
import glob
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass

logger = logging.getLogger(__name__)


class DatasetInputError(ValueError):
    """Represent invalid dataset input that permits fallback in auto mode."""


def reraise_runtime_cause(error):
    """Unwrap reader errors so OOM and runtime failures cannot trigger format fallback."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (MemoryError, RuntimeError)) or (
            isinstance(error, OSError) and error.errno == errno.ENOMEM
        ):
            raise error
        error = error.__cause__ or error.__context__


def option(config, key, default=None):
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def parquet_files(value, *, required=True):
    if value is None or value == "" or value == []:
        if required:
            raise DatasetInputError("train_files is not configured")
        return []
    if isinstance(value, (str, os.PathLike)):
        files = [value]
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        files = list(value)
    else:
        raise DatasetInputError("train_files/val_files must be a path string or list of paths")
    for path in files:
        if not isinstance(path, (str, os.PathLike)) or not str(path).lower().endswith(".parquet"):
            raise DatasetInputError(f"Only Parquet files are supported: {path!r}")
        # Let native veRL copy_to_local validate remote paths without replacing its reader.
        if "://" not in str(path) and (not os.path.isfile(path) or not os.access(path, os.R_OK)):
            raise DatasetInputError(f"Parquet file does not exist or is unreadable: {path}")
    return [str(path) for path in files]


def validate_bin_idx(config):
    prefix = option(config, "train_data_path") or option(config, "data_path")
    if not isinstance(prefix, str) or not prefix:
        raise DatasetInputError("train_data_path/data_path is not configured")
    indexes = sorted(glob.glob(prefix + "_packed_*_document.idx"))
    if not indexes:
        raise DatasetInputError(f"Cannot find bin/idx prefix: {prefix}")
    for index in indexes:
        binary = index[:-4] + ".bin"
        if not os.path.isfile(binary) or not os.access(index, os.R_OK) or not os.access(binary, os.R_OK):
            raise DatasetInputError(f"bin/idx file pair is incomplete or unreadable: {index}")
    required = ["input_ids", *(option(config, "dataset_additional_keys", []) or [])]
    for key in required:
        if prefix + f"_packed_{key}_document.idx" not in indexes:
            raise DatasetInputError(f"bin/idx is missing required field {key}: {prefix}")
    return prefix


@dataclass(frozen=True)
class DatasetResolution:
    requested_format: str
    resolved_format: str
    fallback_used: bool
    reason: str = ""


def resolve_source(loader_config, parquet_builder, bin_idx_builder=None, *, hybrid=False):
    requested = option(loader_config, "format", "auto")
    if requested not in ("auto", "parquet", "bin_idx"):
        raise DatasetInputError(f"Unknown data format {requested!r}; expected auto/parquet/bin_idx")
    if hybrid and requested == "bin_idx":
        raise DatasetInputError("hybrid mode supports only Parquet")
    errors = []
    if requested != "bin_idx":
        try:
            result = parquet_builder()
        except DatasetInputError as exc:
            errors.append(f"Parquet: {exc}")
            if requested == "parquet" or hybrid:
                raise
        else:
            decision = DatasetResolution(requested, "parquet", False)
            logger.info("dataset_resolution=%s; using train_files/val_files in preference to the legacy path", decision)
            return result, decision
    try:
        validate_bin_idx(loader_config)
        result = bin_idx_builder()
    except DatasetInputError as exc:
        errors.append(f"bin_idx: {exc}")
        raise DatasetInputError("; ".join(errors)) from exc
    decision = DatasetResolution(requested, "bin_idx", bool(errors), "; ".join(errors))
    logger.warning("dataset_resolution=%s", decision)
    return result, decision


def validate_hybrid_source(config, *, streaming=False):
    loader_config = option(option(config, "extras", {}), "data_loader", {})
    requested = option(loader_config, "format", "auto")
    if requested not in ("auto", "parquet"):
        raise DatasetInputError("hybrid mode supports only auto/parquet")
    # StreamingReader validates JSONL/Parquet shards and manifests itself.
    if not streaming:
        parquet_files(option(config.data, "train_files"))
    parquet_files(option(config.data, "val_files"), required=False)


def synchronize_data_optimized(train_config, rollout_config, work_mode="one_step_off"):
    """Synchronize training and rollout flags, including legacy rollout-only settings."""
    from omegaconf import OmegaConf, open_dict
    loader = train_config.extras.data_loader
    value = option(loader, "data_optimized", None)
    legacy = option(rollout_config, "data_optimized", False)
    if value is None:
        value = legacy
    if not isinstance(value, bool):
        raise DatasetInputError("data_optimized must be a boolean")
    if work_mode != "one_step_off" and value:
        logger.warning("work_mode=%s uses the normal data path; disabling data_optimized for training and rollout", work_mode)
        value = False
    for config in (loader, rollout_config):
        if OmegaConf.is_config(config):
            with open_dict(config):
                config.data_optimized = value
        elif isinstance(config, dict):
            config["data_optimized"] = value
        else:
            config.data_optimized = value
    if OmegaConf.is_config(loader):
        with open_dict(loader):
            loader.runtime_work_mode = work_mode
            loader.runtime_hybrid_batch_num = option(rollout_config, "hybrid_batch_num", 1)
    elif isinstance(loader, dict):
        loader["runtime_work_mode"] = work_mode
        loader["runtime_hybrid_batch_num"] = option(rollout_config, "hybrid_batch_num", 1)
    else:
        loader.runtime_work_mode = work_mode
        loader.runtime_hybrid_batch_num = option(rollout_config, "hybrid_batch_num", 1)
    return value
