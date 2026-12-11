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

"""Limit the new Parquet path to fresh runs without changing legacy resume behavior."""
from pathlib import Path

from .format_resolver import option


def validate_parquet_resume(trainer_config):
    """Reject checkpoint replay only after Parquet has actually been selected.

    HTTP dispatch/retries can reorder samples, so a consumed-row count cannot
    identify committed samples. This is not a dataset-input error and must not
    trigger auto fallback to another training dataset.
    """
    mode = option(trainer_config, "resume_mode", "disable")
    if mode == "disable":
        return
    if mode == "auto":
        directory = option(trainer_config, "default_local_dir")
        if directory is None or not (Path(directory) / "latest_checkpointed_iteration.txt").exists():
            return
    elif mode != "resume_path":
        raise ValueError(f"Unknown resume_mode: {mode!r}")
    raise NotImplementedError(
        "Separated Parquet checkpoint resume is not supported: concurrent dispatch "
        "and retries can reorder samples; use resume_mode=disable for a fresh run"
    )
