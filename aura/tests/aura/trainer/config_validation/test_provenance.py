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

from pathlib import Path

import pytest

from aura.trainer.config_validation.provenance import build_hydra_train_source_maps
from aura.trainer.config_validation.sources import AURA_DEFAULT, USER_EXPLICIT, VERL_DEFAULT


def test_hydra_layers_are_rebuilt_for_each_verl_training_instance(tmp_path: Path):
    aura_dir = tmp_path / "verl_conf"
    aura_dir.mkdir()
    (aura_dir / "fully_async.yaml").write_text(
        """defaults:\n  - ppo_trainer\naura_value: aura\nuser_value: aura\n""",
        encoding="utf-8",
    )
    primary = tmp_path / "job.yaml"
    primary.write_text(
        """defaults:\n  - fully_async@verl_conf\nverl_conf:\n  user_value: user\ntrain_instances:\n  - name: train-a\n    executor_kwargs:\n      train_engine: verl\n      train_config: ${verl_conf}\n      rollout_config:\n        tokenizer_name_or_path: ${verl_conf.user_value}\n""",
        encoding="utf-8",
    )
    final_conf = {
        "train_instances": [
            {
                "name": "train-a",
                "executor_kwargs": {
                    "train_engine": "verl",
                    "train_config": {
                        "inherited_only": "verl",
                        "aura_value": "aura",
                        "user_value": "user",
                        "cli_value": 3,
                    },
                    "rollout_config": {"tokenizer_name_or_path": "user"},
                },
            },
            {
                "name": "train-b",
                "executor_kwargs": {
                    "train_engine": "mindspeed_rl",
                    "train_config": {"inherited_only": "other"},
                },
            },
        ]
    }

    source_maps = build_hydra_train_source_maps(
        final_conf,
        primary_config_path=primary,
        aura_config_dir=aura_dir,
        task_overrides=("verl_conf.cli_value=3",),
    )

    assert set(source_maps) == {"train-a"}
    source_map = source_maps["train-a"]
    assert source_map["train_config.inherited_only"] == VERL_DEFAULT
    assert source_map["train_config.aura_value"] == AURA_DEFAULT
    assert source_map["train_config.user_value"] == USER_EXPLICIT
    assert source_map["train_config.cli_value"] == USER_EXPLICIT
    assert source_map["rollout_config.tokenizer_name_or_path"] == USER_EXPLICIT


def test_primary_config_without_packaged_verl_default_has_no_source_map(tmp_path: Path):
    primary = tmp_path / "job.yaml"
    primary.write_text("defaults:\n  - _self_\n", encoding="utf-8")

    source_maps = build_hydra_train_source_maps(
        {"train_instances": []},
        primary_config_path=primary,
        aura_config_dir=tmp_path,
    )

    assert source_maps == {}


def test_external_packaged_verl_default_does_not_require_local_aura_layer(tmp_path: Path):
    aura_dir = tmp_path / "verl_conf"
    aura_dir.mkdir()
    primary = tmp_path / "job.yaml"
    primary.write_text(
        """defaults:\n  - ppo_trainer@verl_conf\nverl_conf:\n  user_value: user\ntrain_instances:\n  - name: train-a\n    executor_kwargs:\n      train_engine: verl\n      train_config: ${verl_conf}\n""",
        encoding="utf-8",
    )
    final_conf = {
        "train_instances": [
            {
                "name": "train-a",
                "executor_kwargs": {
                    "train_engine": "verl",
                    "train_config": {
                        "inherited_only": "verl",
                        "user_value": "user",
                    },
                },
            }
        ]
    }

    source_maps = build_hydra_train_source_maps(
        final_conf,
        primary_config_path=primary,
        aura_config_dir=aura_dir,
    )

    assert source_maps["train-a"]["train_config.inherited_only"] == VERL_DEFAULT
    assert source_maps["train-a"]["train_config.user_value"] == USER_EXPLICIT


def test_packaged_default_cannot_escape_aura_config_directory(tmp_path: Path):
    aura_dir = tmp_path / "verl_conf"
    aura_dir.mkdir()
    primary = tmp_path / "job.yaml"
    primary.write_text("defaults:\n  - ../outside@verl_conf\n", encoding="utf-8")
    (tmp_path / "outside.yaml").write_text("value: unsafe\n", encoding="utf-8")

    with pytest.raises(ValueError, match="inside aura_config_dir"):
        build_hydra_train_source_maps(
            {"train_instances": []},
            primary_config_path=primary,
            aura_config_dir=aura_dir,
        )
