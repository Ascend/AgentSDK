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
"""Check merged trajectory serialization without loading the NPU runtime."""
import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock


def test_episode_serialization_preserves_fields_and_creates_output_directory(tmp_path):
    source = Path(__file__).resolve().parents[2] / "aura/trainer/train_adapter/verl/hybrid/agent_loop_manager.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "_write_trajectory_file"]
    assert len(functions) == 1

    class Tensor:
        def tolist(self):
            return [1, 2]

    class Episode:
        def to_dict(self):
            return {"tokens": Tensor(), "messages": ["hello", "world"]}

    namespace = dict(Any=Any, os=os, json=json, torch=SimpleNamespace(Tensor=Tensor),
                     Episode=Episode, logger=Mock())
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    output = tmp_path / "missing" / "trajectories"
    namespace["_write_trajectory_file"]({"episode": Episode(), "nested": [{"score": 0.5}]},
                                       "samples", 1, 12.0, str(output))
    saved = json.loads((output / "rollout_samples_12.json").read_text(encoding="utf-8"))
    assert saved == {"iteration": "1", "samples": {
        "episode": {"tokens": "[1, 2]", "messages": '["hello", "world"]'},
        "nested": [{"score": "0.5"}],
    }}
