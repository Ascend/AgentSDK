# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Keep one-token trajectories one-dimensional and preserve field values."""
import torch

from aura.data_manager.field_mapper import FieldMapper


def test_single_token_trajectory_preserves_mask_reward_and_prompt_id():
    batch = FieldMapper.convert_batch({
        "prompts": [torch.tensor([[3]])], "responses": [torch.tensor([[4]])],
        "response_mask": [torch.tensor([[1]])], "prompt_ids": [17],
        "token_level_rewards": [torch.tensor([0.5])],
    })
    assert batch["input_ids"].tolist() == [[3, 4]]
    assert batch["response_mask"].tolist() == [[1]]
    assert batch["token_level_rewards"].tolist() == [[0.5]]
    assert batch["_prompt_id"] == [17]
