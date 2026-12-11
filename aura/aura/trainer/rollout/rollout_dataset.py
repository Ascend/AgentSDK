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


from typing import List
import torch


class GroupedPrompts(dict):
    """Preserve compatible token groups and all fields in the same row order."""
    batch = None


def optimized_preprocess_input(batch):
    mini_batches = GroupedPrompts()
    prompt_ids = {}
    order = {}
    tokens = batch.get("input_ids", batch.get("prompts"))
    n = len(tokens)
    for idx, local_id in enumerate(batch.get("mini_batch_id", [0] * n)):
        mini_id = (batch["batch_group"][idx], local_id) if "batch_group" in batch else local_id
        if torch.is_tensor(local_id):
            local_id = local_id.item()
            mini_id = (batch["batch_group"][idx], local_id) if "batch_group" in batch else local_id
        prompt_id = batch.get("prompt_id", list(range(n)))[idx]
        if mini_id not in mini_batches:
            mini_batches[mini_id] = [tokens[idx]]
            prompt_ids[mini_id] = [prompt_id]
            order[mini_id] = [idx]
        else:
            mini_batches[mini_id].append(tokens[idx])
            prompt_ids[mini_id].append(prompt_id)
            order[mini_id].append(idx)
    indexes = [idx for group in order.values() for idx in group]
    mini_batches.batch = {key: [values[idx] for idx in indexes] for key, values in batch.items()}
    mini_batches.batch["prompts"] = [tokens[idx] for idx in indexes]
    return mini_batches, prompt_ids

def optimized_put_prompt_experience(
        mini_batch: List[torch.Tensor],
        prompts_ids: List[int],
        dict_to_tensor_dict=None,
        n_samples_per_prompt=1,
        dataset_additional_keys=None,
):
    if isinstance(mini_batch, GroupedPrompts):
        from aura.base.utils.pad_process import put_prompts_experience
        # Share N-trajectory expansion, padding, and metadata alignment with the normal path.
        return put_prompts_experience(mini_batch.batch, n_samples_per_prompt, dataset_additional_keys)
    if isinstance(mini_batch, dict):
        mini_batch = [item for group in mini_batch.values() for item in group]
        prompts_ids = [item for group in prompts_ids.values() for item in group]
    prompts_length = []
    for batch in mini_batch:
        prompts_length.append(torch.tensor([len(batch)]))

    indexes = [i for i in range(len(prompts_length))]

    new_prompts_ids = []
    for ids in prompts_ids:
        new_prompts_ids.append(torch.tensor(ids))

    data_dict = dict(
        {"prompt_length": prompts_length, "prompts": mini_batch},
    )
    if dict_to_tensor_dict is not None:
        return dict_to_tensor_dict(data_dict), indexes
    return data_dict, indexes

def merge_rollout_batches(batches):
    """Namespace dispatched batches to keep local mini_batch_id values from merging."""
    if not batches:
        return {}
    keys = set(batches[0])
    if any(set(batch) != keys for batch in batches):
        raise ValueError("Cannot merge batches with different fields")
    merged = {key: [] for key in keys}
    merged.setdefault("batch_group", [])
    for ordinal, batch in enumerate(batches):
        n = len(batch.get("prompts", batch.get("input_ids", [])))
        for key, values in batch.items():
            if len(values) != n:
                raise ValueError(f"Field {key} has {len(values)} rows, expected {n}")
            if key != "batch_group":
                merged[key].extend(values)
        merged["batch_group"].extend((ordinal, value) for value in batch.get("batch_group", [0] * n))
    return merged
