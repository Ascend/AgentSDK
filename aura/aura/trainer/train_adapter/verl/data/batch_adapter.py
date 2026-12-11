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

"""Preserve native metadata and apply tensor padding only to prompt tokens."""
import copy

import torch

from .format_resolver import DatasetInputError

METADATA = "__aura_metadata__"
TOKEN_IDS = "__aura_prompt_tokens__"


def validate_record(row, additional_keys, prompt_key="prompt"):
    messages = row.get("raw_prompt", row.get(prompt_key))
    if not isinstance(messages, (list, tuple)) or not messages:
        raise DatasetInputError("prompt must be a nonempty message list")
    if not all(isinstance(m, dict) and isinstance(m.get("role"), str) and isinstance(m.get("content"), str)
               for m in messages):
        raise DatasetInputError("Separated mode supports text messages with string role/content")
    if not any(m["role"] == "user" for m in messages):
        raise DatasetInputError("prompt is missing a user message")
    for key in ("reward_model", "extra_info"):
        if row.get(key) is not None and not isinstance(row[key], dict):
            raise DatasetInputError(f"{key} must be a dictionary or null")
    reward = row.get("reward_model") or {}
    answer = reward.get("ground_truth") if isinstance(reward, dict) else None
    if "labels" in row and answer is not None and row["labels"] != answer:
        raise DatasetInputError("labels conflicts with reward_model.ground_truth")
    if "labels" in additional_keys and answer is None and row.get("labels") is None:
        raise DatasetInputError("Missing labels/reward_model.ground_truth")
    for key in additional_keys:
        if key != "labels" and key not in row:
            raise DatasetInputError(f"Missing additional field {key}")


def adapt_collated_batch(batch, additional_keys):
    """Adapt native veRL collate_fn output to the legacy controller columnar batch."""
    tokens = batch[TOKEN_IDS]
    prompts = [torch.as_tensor(ids, dtype=torch.int64) for ids in tokens]
    out = {"prompts": prompts, "input_ids": prompts,
           "attention_mask": [torch.ones_like(ids) for ids in prompts]}
    n = len(prompts)
    metadata = []
    for i in range(n):
        raw = {key: values[i] for key, values in batch.items()
               if key not in (TOKEN_IDS, "dummy_tensor")}
        validate_record(raw, additional_keys)
        # Canonicalize the same fallback accepted by validate_record before
        # metadata crosses the rollout transport boundary.
        raw.setdefault("raw_prompt", raw.get("prompt"))
        reward = raw.get("reward_model") or {}
        if "labels" in additional_keys:
            raw["labels"] = reward.get("ground_truth") if reward.get("ground_truth") is not None else raw.get("labels")
        # Preserve string, dictionary, and numeric answers without guessing whether they are tokens.
        raw["_raw_keys"] = list(additional_keys)
        metadata.append(raw)
    out[METADATA] = metadata
    for key in additional_keys:
        out[key] = [m[key] for m in metadata]
    for key in ("batch_group", "mini_batch_id", "prompt_id", "sample_uid"):
        if key in batch:
            out[key] = list(batch[key])
    return out


def generation_fields(batch, additional_keys, tokenizer, parse_messages):
    """Build shared reward inputs for both paths, preserving native answers and decoding legacy tokens."""
    metadata = batch.get(METADATA)
    if metadata is not None:
        messages = []
        for row in metadata:
            validate_record(row, additional_keys or [])
            messages.append(row.get("raw_prompt", row.get("prompt")))
    else:
        messages = [parse_messages(tokenizer.decode(s), model_name=tokenizer.name_or_path.lower())
                    for s in batch["prompts"]]
    # Create one task per prompt, using the last user message for multi-turn input.
    problems = [next((m["content"] for m in reversed(conversation) if m["role"] == "user"), "")
                for conversation in messages]
    result = {"question": problems}
    for key in additional_keys or []:
        if key not in batch and not metadata:
            continue
        values = []
        for i in range(len(problems)):
            if metadata is not None and key in metadata[i].get("_raw_keys", []):
                values.append(copy.deepcopy(metadata[i][key]))
            else:
                values.append(tokenizer.decode(batch[key][i]))
        result["ground_truth" if key == "labels" else key] = values
    if metadata is not None:
        identities = batch.get("sample_uid")
        if identities is None:
            if any("sample_uid" not in row for row in metadata):
                raise DatasetInputError("Parquet metadata is missing sample_uid")
            identities = [row["sample_uid"] for row in metadata]
        result["sample_uid"] = list(identities)
        result["extra_info"] = [copy.deepcopy(m.get("extra_info", {})) for m in metadata]
        result["raw_prompt"] = copy.deepcopy(messages)
    elif "sample_uid" in batch:
        result["sample_uid"] = list(batch["sample_uid"])
    return result
