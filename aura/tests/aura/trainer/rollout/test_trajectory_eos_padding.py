# -*- coding: utf-8 -*-
#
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

"""CPU regressions for real EOS tokens sharing the tokenizer padding ID."""

import asyncio
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from verl.protocol import DataProto
from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla
from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

from aura.trainer.rollout.rollout_worker import RolloutWorker, generate_dummy_trajectory
from aura.trainer.train_adapter.verl.hybrid.agent_loop_manager import transform_trajectories_to_batch


def trajectory(index, prompt, response, reward=0.0, mask=None):
    return {
        "idx": index, "prompt_id": index,
        "prompt_tokens": torch.tensor(prompt), "response_tokens": torch.tensor(response),
        "response_masks": torch.tensor(mask if mask is not None else [1] * len(response)),
        "logprobs": [-0.4] * len(response), "trajectory_reward": reward,
        "chat_completions": [],
    }


@pytest.fixture(params=["one_step", "hybrid"])
def collate(request):
    def run(trajectories, pad_token_id):
        tokenizer = SimpleNamespace(pad_token_id=pad_token_id)
        if request.param == "hybrid":
            return asyncio.run(transform_trajectories_to_batch(None, tokenizer, trajectories)).batch
        worker = SimpleNamespace(
            tokenizer=tokenizer, use_stepwise_advantage=False,
            trajectory_generation_method="chain", remove_padding_and_split_to_list=None,
            run_trajectories_perf_metric=lambda _: {}, visualize_trajectory=lambda _: None,
        )
        worker_cls = getattr(getattr(RolloutWorker, "__ray_metadata__", None), "modified_class", RolloutWorker)
        batch, _ = worker_cls._transform_agent_trajectories(worker, trajectories)
        batch["response_mask"] = batch["traj_mask"]
        batch["rm_scores"] = batch["token_level_scores"]
        return batch
    return run


@pytest.mark.parametrize("pad_token_id", [99, 0])
def test_real_eos_and_eos_only_response_keep_attention_and_reward(collate, pad_token_id):
    # EOS=99 is real in both the prompt and response. The second response ends
    # immediately, so confusing EOS with padding used to erase its reward.
    batch = collate([
        trajectory(0, [11, 99], [13, 99], reward=1.0),
        trajectory(1, [21], [99], reward=0.5),
        trajectory(2, [31, 32, 33], [34, 35], reward=0.0),  # truncated, no EOS
    ], pad_token_id)
    assert batch["attention_mask"].tolist() == [
        [0, 1, 1, 1, 1], [0, 0, 1, 1, 0], [1, 1, 1, 1, 1],
    ]
    assert batch["position_ids"].tolist() == [
        [0, 0, 1, 2, 3], [0, 0, 0, 1, 0], [0, 1, 2, 3, 4],
    ]
    assert batch["response_mask"].tolist() == [[1, 1], [1, 0], [1, 1]]
    assert batch["rm_scores"].tolist() == [[0.0, 1.0], [0.5, 0.0], [0.0, 0.0]]
    assert batch["responses"].tolist() == [[13, 99], [99, pad_token_id], [34, 35]]


def test_tool_tokens_are_attended_but_remain_excluded_from_loss(collate):
    batch = collate([
        trajectory(0, [11], [12, 13, 99], mask=[1, 0, 1]),
        trajectory(1, [21, 22], [23]),
    ], 99)
    assert batch["attention_mask"].tolist() == [[0, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    assert batch["response_mask"].tolist() == [[1, 0, 1], [1, 0, 0]]


def test_existing_dummy_keeps_its_tokens_masks_and_zero_reward(collate):
    dummy = generate_dummy_trajectory(1)
    dummy["idx"] = 1
    batch = collate([trajectory(0, [11, 12], [13, 151643]), dummy], 151643)
    assert batch["responses"][1].tolist() == [0, 151643]
    assert batch["attention_mask"][1].tolist() == [0, 1, 1, 0]
    assert batch["response_mask"][1].tolist() == [1, 0]
    assert batch["rm_scores"][1].sum().item() == 0


def test_eos_policy_loss_has_gradient_through_verl_padding(collate):
    batch = collate([
        trajectory(0, [11, 12], [13, 99], reward=1.0),
        trajectory(1, [21], [99], reward=0.5),
    ], 99)
    tensors = {key: batch[key] for key in (
        "input_ids", "attention_mask", "response_mask", "position_ids", "prompts", "responses",
    )}
    packed = left_right_2_no_padding(DataProto.from_dict(tensors=tensors).to_tensordict())
    values = torch.full((packed["input_ids"].values().numel(),), -0.4, requires_grad=True)
    log_prob = no_padding_2_padding(values, packed)
    eos = (batch["responses"] == 99) & batch["response_mask"].bool()
    assert torch.allclose(log_prob[eos], torch.full((2,), -0.4))
    config = OmegaConf.create({
        "clip_ratio": 0.2, "clip_ratio_low": 0.2, "clip_ratio_high": 0.2,
        "clip_ratio_c": 3.0, "global_batch_info": {},
    })
    loss, _ = compute_policy_loss_vanilla(
        old_log_prob=log_prob.detach(), log_prob=log_prob, advantages=eos.float(),
        response_mask=batch["response_mask"], loss_agg_mode="seq-mean-token-sum", config=config,
    )
    gradient = torch.autograd.grad(loss, values)[0]
    assert gradient.count_nonzero().item() == 2
