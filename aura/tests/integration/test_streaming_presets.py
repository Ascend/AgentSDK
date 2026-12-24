# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Check the shipped streaming examples without loading a model or starting Ray."""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from aura.data_manager.streaming_config import streaming_enabled


@pytest.mark.parametrize("preset,mode", [("async", "one_step_off"), ("hybrid", "hybrid")])
def test_streaming_preset_matches_training_and_rollout(preset, mode):
    presets = Path(__file__).resolve().parents[2] / "configs" / "train"
    config = OmegaConf.load(presets / f"verl_train_{preset}_streaming_A3_t16_qwen3_4b_math_fsdp.yaml")
    entry = config.train_instances[0].executor_kwargs
    train = config.verl_conf
    loader = train.extras.data_loader
    sampling = config.agent_instances[0].executor_kwargs.infer_service_params
    assert entry.work_mode == mode
    assert streaming_enabled(loader)
    assert entry.rollout_config.global_batch_size == train.data.train_batch_size
    assert entry.rollout_config.n_samples_per_prompt == train.rollout.n
    assert train.actor_rollout_ref.rollout.temperature == sampling.temperature
    if mode == "one_step_off":
        assert loader.num_workers == 0
        assert train.total_train_steps % train.async_training.trigger_parameter_sync_step == 0
        assert train.actor_rollout_ref.rollout.enable_prefix_caching is False
        assert sampling.top_p == 1.0 and sampling.extra_body.top_k == -1
    else:
        assert train.data.dataloader_num_workers == 0
        assert train.trainer.total_training_steps == train.total_train_steps
