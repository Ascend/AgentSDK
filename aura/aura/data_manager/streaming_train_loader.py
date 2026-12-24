# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""PyTorch prompt adapters for streaming training and rollout consumers."""

import torch
from torch.utils.data import IterableDataset, get_worker_info

from aura.data_manager.streaming_prompt_loader import (
    CheckpointedStream,
    StreamingPromptDataset,
    build_streaming_dataloader as _build_streaming_dataloader,
)


class StreamingTrainDataset(StreamingPromptDataset, IterableDataset):
    def __iter__(self):
        if get_worker_info() is not None:
            raise ValueError("Streaming cursor has one owner; set num_workers=0")
        return super().__iter__()


def build_streaming_dataloader(config, consumed_train_samples=0, grouped=False, resume_step=None,
                               *, resume_state=None, tokenizer=None):
    return _build_streaming_dataloader(
        config, consumed_train_samples, grouped, resume_step, resume_state=resume_state,
        dataset_class=StreamingTrainDataset, tensorize=torch.as_tensor, tokenizer=tokenizer,
    )


def prepare_streaming_rollout_batch(batch, additional_keys, tensorize):
    """Preserve pre-grouped indexed/streamed samples without decoding integer IDs."""
    prompts = batch["input_ids"]
    raw = {"prompts": prompts, "prompt_length": [torch.tensor([len(prompt)]) for prompt in prompts]}
    for key in additional_keys:
        if key in batch:
            raw[key] = batch[key]
    indexes = list(range(len(prompts)))
    metadata = {
        index: {key: batch[key][index] for key in ("prompt_id", "mini_batch_id", "batch_group") if key in batch}
        for index in indexes
    }
    return tensorize(raw), indexes, metadata


def expand_streaming_metadata(batch, indexes, n_samples_per_prompt, grouped):
    """Align source IDs with existing sampling expansion without caching prompt text."""
    repeats = 1 if grouped else n_samples_per_prompt
    expanded = [meta for meta in batch["_streaming_meta"] for _ in range(repeats)]
    if len(expanded) != len(indexes):
        raise ValueError("Streaming metadata is not aligned with rollout sample expansion")
    return dict(zip(indexes, expanded))
