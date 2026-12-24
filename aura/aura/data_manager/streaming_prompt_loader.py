# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Streaming prompt/group adapters, with checkpoint positions tracked per batch."""

import copy
from collections.abc import Mapping
from collections import deque
from pathlib import Path

import numpy as np

from aura.base.utils.atomic_io import atomic_write
from aura.data_manager.streaming_config import MAX_PREFETCH_BATCHES, option, streaming_options
from aura.data_manager.streaming_reader import StreamingBatchLoader, StreamingReader


class StreamingPromptDataset:
    """Keep batch_group boundaries intact, including across physical chunks/files."""

    def __init__(self, config, grouped=False, tokenizer=None):
        super().__init__()
        self.source = StreamingReader.from_config(config)
        self.config = config
        self.grouped = grouped
        self.tokenizer = tokenizer
        self.pending = None
        self.seq_length = option(config, "seq_length", 8192)
        self.additional_keys = list(option(config, "dataset_additional_keys", []))
        self.identity = {
            "prompt_key": option(streaming_options(config), "prompt_key", "prompt"),
            "tokenizer_name_or_path": option(config, "tokenizer_name_or_path"),
            "n_samples_per_prompt": option(config, "n_samples_per_prompt", 1),
        }
        default_group_size = option(config, "global_batch_size", 1)
        if grouped:
            # Optimized input is already expanded by sampling. A complete
            # training group contains global_batch_size * n_samples rows.
            default_group_size *= option(config, "n_samples_per_prompt", 1)
        self.max_group_samples = option(streaming_options(config), "max_group_samples", default_group_size)
        if (type(self.seq_length) is not int or type(self.max_group_samples) is not int
                or self.seq_length <= 0 or self.max_group_samples <= 0):
            raise ValueError("seq_length and max_group_samples must be positive integers")

    def __len__(self):
        divisor = self.max_group_samples if self.grouped else 1
        return (len(self.source) + divisor - 1) // divisor

    def _tokens(self, value, prompt=False):
        if isinstance(value, str) or (isinstance(value, list) and value and isinstance(value[0], dict)):
            if self.tokenizer is None:
                raise ValueError("Raw text/chat streaming requires tokenizer_name_or_path")
            if isinstance(value, str):
                value = self.tokenizer.encode(value, add_special_tokens=False)
            else:
                value = self.tokenizer.apply_chat_template(
                    value, tokenize=True, add_generation_prompt=prompt, return_dict=False)
                if isinstance(value, Mapping):
                    value = value["input_ids"]
        array = np.asarray(value)
        if array.ndim != 1 or (array.size and not np.issubdtype(array.dtype, np.integer)):
            raise ValueError("Streamed token fields must be one-dimensional integer sequences")
        return array.astype(np.int64, copy=False)

    def _prepare(self, record):
        prompt_key = option(streaming_options(self.config), "prompt_key", "prompt")
        prompt = record.get("input_ids", record.get(prompt_key))
        if prompt is None:
            raise ValueError(f"Streamed record requires input_ids or {prompt_key}")
        ids = self._tokens(prompt, prompt=True)
        ids = ids[: self.seq_length]
        if not len(ids):
            raise ValueError("Empty prompts are not supported")
        result = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        for key in self.additional_keys:
            if key not in record:
                raise ValueError(f"Streamed record is missing dataset_additional_keys field: {key}")
            result[key] = self._tokens(record[key])
        for key in ("batch_group", "prompt_id", "mini_batch_id"):
            if key in record:
                if not isinstance(record[key], int):
                    raise ValueError(f"{key} must be an integer")
                result[key] = record[key]
            elif self.grouped:
                raise ValueError(f"data_optimized streaming requires {key}")
        return result

    def __iter__(self):
        records = iter(self.source)
        try:
            if not self.grouped:
                for record in records:
                    prepared = self._prepare(record)
                    ordinal = self.source.emitted - 1
                    prepared.setdefault("prompt_id", ordinal)
                    prepared.setdefault("batch_group", ordinal // option(self.config, "global_batch_size", 1))
                    prepared.setdefault("mini_batch_id", prepared["batch_group"])
                    yield prepared
                return
            while True:
                record = self.pending
                self.pending = None
                if record is None:
                    record = next(records, None)
                if record is None:
                    return
                group = [self._prepare(record)]
                group_id = group[0]["batch_group"]
                for record in records:
                    if record.get("batch_group") != group_id:
                        self.pending = record
                        break
                    if len(group) == self.max_group_samples:
                        raise ValueError("batch_group exceeds max_group_samples; refusing unbounded buffering")
                    group.append(self._prepare(record))
                yield group
        finally:
            records.close()

    def state_dict(self):
        return {
            "source": self.source.state_dict(),
            "pending": copy.deepcopy(self.pending),
            "grouped": self.grouped,
            "seq_length": self.seq_length,
            "additional_keys": self.additional_keys,
            "max_group_samples": self.max_group_samples,
            "identity": copy.deepcopy(self.identity),
        }

    def load_state_dict(self, state):
        for key in ("grouped", "seq_length", "additional_keys", "max_group_samples", "identity"):
            if state[key] != getattr(self, key):
                raise ValueError(f"Cannot resume streaming with different {key}")
        self.source.load_state_dict(state["source"])
        self.pending = copy.deepcopy(state["pending"])


class CheckpointedStream:
    """Retain bounded dispatched positions until training acknowledges them.

    Saving selects the acknowledged iteration, never the newest prefetched
    position. State is written before the matching model checkpoint is saved.
    """

    def __init__(self, loader, checkpoint_dir, resume_step=0, max_pending_batches=256, resume_state=None):
        if (type(resume_step) is not int or type(max_pending_batches) is not int
                or resume_step < 0 or max_pending_batches < 1):
            raise ValueError("Invalid streaming resume_step/max_pending_batches")
        self.loader = loader
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.step = resume_step
        self.max_pending_batches = max_pending_batches
        self.pending_states = deque()
        self.committed_step = resume_step
        if resume_step:
            if self.checkpoint_dir is None:
                raise ValueError("Streaming resume requires data_loader.checkpoint_dir")
            path = self.checkpoint_dir / f"step_{resume_step}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing streaming state for model checkpoint step {resume_step}: {path}")
            if resume_state is None:
                import torch

                resume_state = torch.load(path, map_location="cpu", weights_only=False)
            state = resume_state
            if state["step"] != resume_step:
                raise ValueError("Streaming checkpoint iteration mismatch")
            loader.load_state_dict(state["loader"])
        self.committed_state = loader.state_dict()
        self.iterator = iter(loader)

    def __iter__(self):
        return self

    def __next__(self):
        if len(self.pending_states) >= self.max_pending_batches:
            raise RuntimeError("Streaming dispatch exceeds max_pending_batches; training acknowledgements are missing")
        batch = next(self.iterator)
        self.step += 1
        self.pending_states.append((self.step, self.loader.state_dict()))
        return batch

    def commit(self, step):
        if type(step) is not int:
            raise ValueError("Training acknowledgement must be an integer iteration")
        if step == self.committed_step:
            return
        if step < self.committed_step or step > self.step:
            raise ValueError("Training acknowledgement is outside dispatched streaming batches")
        while self.pending_states and self.pending_states[0][0] <= step:
            self.committed_step, self.committed_state = self.pending_states.popleft()

    def checkpoint_state(self, step):
        if self.checkpoint_dir is None:
            raise ValueError("Set data_loader.checkpoint_dir to save resumable streaming state")
        if step != self.committed_step:
            raise ValueError("Only acknowledged streaming positions can be checkpointed")
        return {"step": step, "loader": copy.deepcopy(self.committed_state)}

    def save_checkpoint(self, step, serialized_state=None):
        state = self.checkpoint_state(step)
        if serialized_state is None:
            import torch

            write = lambda handle: torch.save(state, handle)
        else:
            if not isinstance(serialized_state, bytes):
                raise TypeError("Serialized streaming checkpoint must be bytes")
            write = lambda handle: handle.write(serialized_state)
        atomic_write(self.checkpoint_dir / f"step_{step}.pt", write)


def build_streaming_dataloader(config, consumed_train_samples=0, grouped=False, resume_step=None,
                               *, resume_state=None, dataset_class=StreamingPromptDataset,
                               tensorize=np.asarray, tokenizer=None):
    opts = streaming_options(config)
    if option(config, "num_workers", 0) != 0:
        raise ValueError("Resumable streaming requires num_workers=0; the controller distributes batches")
    if not option(config, "no_shuffle", True) and option(opts, "shuffle_buffer_size", 0) < 2:
        raise ValueError("Streaming shuffle requires shuffle_buffer_size >= 2, or set no_shuffle=true")
    if grouped and option(opts, "shuffle_buffer_size", 0):
        raise ValueError("data_optimized streaming preserves contiguous batch_group order; disable row shuffle")
    tokenizer_path = option(config, "tokenizer_name_or_path")
    if tokenizer_path and tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False)
    dataset = dataset_class(config, grouped=grouped, tokenizer=tokenizer)
    additional_keys = dataset.additional_keys

    def collate(records):
        if grouped:
            records = [sample for group in records for sample in group]
            result = {
                key: [tensorize(record[key]) for record in records] for key in ("input_ids", "attention_mask")
            }
            for key in ("prompt_id", "mini_batch_id", "batch_group"):
                result[key] = [record[key] for record in records]
        else:
            result = {"prompts": [tensorize(record["input_ids"]) for record in records]}
        for key in additional_keys:
            result[key] = [tensorize(record[key]) for record in records]
        result["_streaming_meta"] = [
            {key: record[key] for key in ("prompt_id", "mini_batch_id", "batch_group")} for record in records
        ]
        return result

    batch_size = 1 if grouped else option(config, "global_batch_size", 1)
    loader = StreamingBatchLoader(dataset, batch_size, collate)
    prefetch = option(opts, 'prefetch_batches', 0)
    if type(prefetch) is not int or not 0 <= prefetch <= MAX_PREFETCH_BATCHES:
        raise ValueError(f'prefetch_batches must be an integer between 0 and {MAX_PREFETCH_BATCHES}')
    if prefetch:
        from aura.data_manager.streaming_prefetch import PrefetchedBatches

        loader = PrefetchedBatches(loader, prefetch)
    if resume_step is None:
        prompt_batch_size = option(config, "global_batch_size", 1)
        if consumed_train_samples % prompt_batch_size:
            raise ValueError("consumed_train_samples is not aligned with a streaming batch")
        resume_step = consumed_train_samples // prompt_batch_size
    stream = CheckpointedStream(
        loader, option(opts, "checkpoint_dir"), resume_step, option(opts, "max_pending_batches", 256), resume_state=resume_state
    )
    return stream, None, None
