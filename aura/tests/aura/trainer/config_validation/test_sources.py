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

import pytest
from omegaconf import OmegaConf

from aura.trainer.config_validation.sources import build_source_map, merge_source_maps


def test_source_map_uses_merge_precedence_for_explicit_leaf_paths():
    sources = build_source_map(
        verl_default={
            "trainer": {"save_freq": 0, "test_freq": 0},
            "actor": {"optim": {"lr": 1e-6}},
        },
        aura_default={
            "trainer": {"test_freq": 100},
            "actor": {"optim": {"lr": 2e-6}},
        },
        user_explicit={"trainer": {"save_freq": 0}},
    )

    assert sources == {
        "train_config.trainer.save_freq": "user_explicit",
        "train_config.trainer.test_freq": "aura_default",
        "train_config.actor.optim.lr": "aura_default",
    }


def test_source_map_tracks_list_items_and_empty_containers():
    sources = build_source_map(
        user_explicit={
            "data": {
                "train_files": ["a.parquet", "b.parquet"],
                "val_files": [],
            }
        }
    )

    assert sources == {
        "train_config.data.train_files": "user_explicit",
        "train_config.data.train_files.0": "user_explicit",
        "train_config.data.train_files.1": "user_explicit",
        "train_config.data.val_files": "user_explicit",
    }


def test_source_map_preserves_omegaconf_interpolation_as_an_explicit_leaf():
    config = OmegaConf.create(
        {
            "trainer": {"n_gpus_per_node": 8},
            "rollout": {"n_gpus_per_node": "${trainer.n_gpus_per_node}"},
        }
    )

    sources = build_source_map(aura_default=config)

    assert sources["train_config.rollout.n_gpus_per_node"] == "aura_default"


def test_source_maps_for_train_and_rollout_namespaces_can_be_merged():
    train_sources = build_source_map(
        user_explicit={"trainer": {"device": "npu"}},
        namespace="train_config",
    )
    rollout_sources = build_source_map(
        user_explicit={"n_samples_per_prompt": 8},
        namespace="rollout_config",
    )

    assert merge_source_maps(train_sources, rollout_sources) == {
        "train_config.trainer.device": "user_explicit",
        "rollout_config.n_samples_per_prompt": "user_explicit",
    }


def test_conflicting_source_maps_are_rejected():
    with pytest.raises(ValueError, match="Conflicting source labels"):
        merge_source_maps(
            {"train_config.trainer.device": "aura_default"},
            {"train_config.trainer.device": "user_explicit"},
        )


@pytest.mark.parametrize("namespace", ["", "   ", None, 1])
def test_source_map_rejects_invalid_namespaces(namespace):
    with pytest.raises(ValueError, match="namespace"):
        build_source_map(user_explicit={}, namespace=namespace)


def test_source_map_rejects_non_mapping_layers():
    with pytest.raises(TypeError, match="must be a mapping"):
        build_source_map(verl_default=["not", "a", "mapping"])
