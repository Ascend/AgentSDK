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

"""Load native veRL data and cache template tokens during initialization."""
import copy
import hashlib
import json
import logging
import struct
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from .batch_adapter import TOKEN_IDS, adapt_collated_batch, validate_record
from .format_resolver import DatasetInputError, option, parquet_files, resolve_source, reraise_runtime_cause

logger = logging.getLogger(__name__)
CACHE_VERSION = 1


class _FilterRuntimeGuard:
    """Remember fatal tokenizer failures even if native veRL catches them."""
    def __init__(self):
        self.failure = None

    def call(self, function, *args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            try:
                reraise_runtime_cause(exc)
            except (MemoryError, RuntimeError, OSError) as failure:
                if self.failure is None:
                    self.failure = failure
            raise

    def check(self):
        if self.failure is not None:
            raise self.failure


class _GuardedFilterTokenizer:
    """Initialization-only delegation; no proxy reaches row/token caching."""
    def __init__(self, target, guard):
        self._target, self._guard = target, guard

    def __getattr__(self, name):
        target = object.__getattribute__(self, "_target")
        value = getattr(target, name)
        if name == "tokenizer" and value is not None:
            return _GuardedFilterTokenizer(value, self._guard)
        return value

    def apply_chat_template(self, *args, **kwargs):
        return self._guard.call(self._target.apply_chat_template, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self._guard.call(self._target, *args, **kwargs)


def _create_native_dataset(files, data_config, tokenizer, processor, *, is_train):
    from verl.trainer.main_ppo import create_rl_dataset
    from omegaconf import OmegaConf, open_dict

    config = data_config
    guard = _FilterRuntimeGuard()
    filtered_tokenizer, filtered_processor = tokenizer, processor
    if option(data_config, "filter_overlong_prompts", True):
        # veRL's filter catches Exception inside each worker. Keep its exact
        # filtering semantics, but retain fatal failures in this process.
        config = copy.deepcopy(data_config)
        if OmegaConf.is_config(config):
            with open_dict(config):
                config.filter_overlong_prompts_workers = None
        else:
            config["filter_overlong_prompts_workers"] = None
        filtered_tokenizer = _GuardedFilterTokenizer(tokenizer, guard)
        filtered_processor = _GuardedFilterTokenizer(processor, guard) if processor is not None else None
        logger.info("Native Parquet filtering runs in the current process (num_proc=None) to preserve runtime failures; "
                    "configured_workers=%s", option(data_config, "filter_overlong_prompts_workers"))
    try:
        dataset = create_rl_dataset(
            files, config, filtered_tokenizer, filtered_processor, is_train=is_train,
            max_samples=option(data_config, "train_max_samples" if is_train else "val_max_samples", -1),
        )
    finally:
        # A partial dataset must not hide a runtime error either.
        guard.check()
    dataset.tokenizer, dataset.processor = tokenizer, processor
    return dataset


def _tokenize_rows(rows, tokenizer, prompt_key, template_kwargs, max_length, truncation):
    kwargs = dict(template_kwargs)
    for key in ("tokenize", "return_dict", "return_tensors", "add_generation_prompt"):
        kwargs.pop(key, None)
    token_lists = tokenizer.apply_chat_template(
        rows[prompt_key], tokenize=True, add_generation_prompt=True, **kwargs
    )
    if hasattr(token_lists, "input_ids"):
        token_lists = token_lists.input_ids
    result = []
    for tokens in token_lists:
        if len(tokens) > max_length:
            if truncation == "left":
                tokens = tokens[-max_length:]
            elif truncation == "right":
                tokens = tokens[:max_length]
            elif truncation == "middle":
                left = max_length // 2
                tokens = tokens[:left] + tokens[-(max_length - left):]
            else:
                raise DatasetInputError(f"prompt length {len(tokens)} exceeds {max_length}, truncation={truncation}")
        if not tokens:
            raise DatasetInputError("prompt is empty after tokenization")
        result.append(tokens)
    return {TOKEN_IDS: result}


def _cache_fingerprint(dataset, tokenizer, config, template_kwargs):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        tokenizer_state = json.loads(backend.to_str())
        # Fast-tokenizer calls mutate these execution settings; the requested
        # truncation/length are included explicitly below, not its last call.
        tokenizer_state.pop("padding", None)
        tokenizer_state.pop("truncation", None)
    else:
        tokenizer_state = tokenizer.get_vocab()
    identity = {
        "version": CACHE_VERSION,
        "dataset": dataset.dataframe._fingerprint,
        "tokenizer": tokenizer_state,
        "special_tokens": tokenizer.special_tokens_map,
        "chat_template": tokenizer.chat_template,
        "kwargs": template_kwargs,
        "prompt_key": option(config, "prompt_key", "prompt"),
        "max_length": option(config, "max_prompt_length", 1024),
        "truncation": option(config, "truncation", "error"),
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()


def prepare_parquet_dataset(files, data_config, tokenizer, processor, additional_keys, *, is_train):
    """Reuse native veRL filtering, sampling, and chat-template settings."""
    from datasets.exceptions import DatasetGenerationError

    started = time.perf_counter()
    try:
        dataset = _create_native_dataset(files, data_config, tokenizer, processor, is_train=is_train)
    except (OSError, DatasetGenerationError) as exc:
        reraise_runtime_cause(exc)
        raise DatasetInputError(f"Cannot read Parquet: {exc}") from exc
    if len(dataset) == 0:
        raise DatasetInputError("No valid Parquet samples remain after filtering")
    if not hasattr(dataset, "dataframe"):
        raise DatasetInputError("Separated mode requires RLHFDataset or a compatible subclass with dataframe")
    kwargs = dict(option(data_config, "apply_chat_template_kwargs", {}))
    if getattr(dataset, "tool_schemas", None) is not None:
        kwargs["tools"] = dataset.tool_schemas
    fingerprint = _cache_fingerprint(dataset, tokenizer, data_config, kwargs)
    try:
        dataset.dataframe = dataset.dataframe.map(
            _tokenize_rows, batched=True, batch_size=128,
            fn_kwargs={"tokenizer": tokenizer, "prompt_key": option(data_config, "prompt_key", "prompt"),
                       "template_kwargs": kwargs, "max_length": option(data_config, "max_prompt_length", 1024),
                       "truncation": option(data_config, "truncation", "error")},
            new_fingerprint=fingerprint, load_from_cache_file=True,
            desc="Caching separated-mode prompt tokens (initialization cost)",
        )
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        # Token caching precedes row validation; malformed template inputs must
        # still allow input-error fallback without concealing runtime failures.
        reraise_runtime_cause(exc)
        raise DatasetInputError(f"Parquet chat-template tokenization failed: {exc}") from exc
    dataset.aura_fingerprint = fingerprint
    dataset.aura_additional_keys = tuple(additional_keys)
    dataset.aura_prompt_key = option(data_config, "prompt_key", "prompt")
    logger.info("Parquet prepared: samples=%d fingerprint=%s initialization_seconds=%.6f cache_files=%s",
                len(dataset), fingerprint, time.perf_counter() - started, dataset.dataframe.cache_files)
    return dataset


class PromptBatchSampler(Sampler):
    """Shuffle logical groups or prompt batches without expanding N trajectories."""
    def __init__(self, dataset, batch_size, seed=0, shuffle=True, drop_last=True):
        if batch_size < 1:
            raise DatasetInputError("global_batch_size must be a positive integer")
        self.batch_size, self.seed, self.shuffle = batch_size, seed, shuffle
        self.drop_last, self.epoch = drop_last, 0
        self.size = len(dataset)
        self.groups = None
        if "batch_group" in dataset.dataframe.column_names:
            groups, seen, previous = [], set(), object()
            for index, group in enumerate(dataset.dataframe["batch_group"]):
                if group is None or not isinstance(group, (int, str)):
                    raise DatasetInputError("batch_group must be an integer or a nonempty string")
                if group != previous:
                    if group in seen:
                        raise DatasetInputError("Rows in the same batch_group must be contiguous")
                    seen.add(group)
                    groups.append([])
                    previous = group
                groups[-1].append(index)
            if groups and len(groups[-1]) < batch_size and drop_last:
                logger.info("Dropping final incomplete logical group: prompts=%d", len(groups[-1]))
                groups.pop()
            self.groups = groups
        if len(self) == 0:
            raise DatasetInputError("No complete training batch; check global_batch_size/drop_last")

    def __len__(self):
        if self.groups is not None:
            return len(self.groups)
        return self.size // self.batch_size if self.drop_last else (self.size + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        count = len(self.groups) if self.groups is not None else self.size
        order = torch.randperm(count, generator=generator).tolist() if self.shuffle else list(range(count))
        if self.groups is not None:
            yield from (self.groups[i] for i in order)
        else:
            for start in range(0, count, self.batch_size):
                indexes = order[start:start + self.batch_size]
                if len(indexes) == self.batch_size or not self.drop_last:
                    yield indexes


class RolloutCollator:
    def __init__(self, additional_keys, fingerprint):
        self.additional_keys, self.fingerprint = additional_keys, fingerprint

    def __call__(self, rows):
        from verl.utils.dataset.rl_dataset import collate_fn
        # Index identity is attached by IndexedDataset; no process-local counter is used.
        batch = adapt_collated_batch(collate_fn(rows), self.additional_keys)
        if "batch_group" not in batch:
            group = self.fingerprint + ":" + ",".join(str(i) for i in batch["prompt_id"])
            batch["batch_group"] = [group] * len(rows)
        if "mini_batch_id" not in batch:
            batch["mini_batch_id"] = [0] * len(rows)
        return batch


class IndexedDataset:
    def __init__(self, source):
        self.source = source
        started = time.perf_counter()
        # Avoid repeating Arrow row decoding and _build_messages every epoch.
        # This cost belongs to initialization and is reported, not hidden in warmup.
        self.rows = []
        for index in range(len(source)):
            try:
                # Validate metadata before native __getitem__ consumes it,
                # then validate and cache the native row in the same pass.
                validate_record(source.dataframe[index], source.aura_additional_keys,
                                prompt_key=source.aura_prompt_key)
                row = source[index]
                validate_record(row, source.aura_additional_keys)
            except (KeyError, TypeError, IndexError) as exc:
                raise DatasetInputError(f"Invalid schema at Parquet row {index}: {exc}") from exc
            row.setdefault("prompt_id", index)
            row["sample_uid"] = f"{source.aura_fingerprint}:{index}"
            self.rows.append(row)
        logger.info("Parquet row cache: samples=%d initialization_seconds=%.6f",
                    len(self.rows), time.perf_counter() - started)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def validate_scheduled_group_sizes(group_sizes, batch_size):
    """Require complete training batches within each logical group."""
    if not group_sizes:
        raise DatasetInputError("No complete training batch; check global_batch_size/drop_last")
    if any(size % batch_size for size in group_sizes):
        raise DatasetInputError("Incomplete global_batch_size in a logical group or tail batch; check grouping or set drop_last=true")


def _scheduled_batches(loader, batch_size):
    for batch in loader:
        size = len(batch["prompts"])
        if batch_size is None or size == batch_size:
            yield batch
            continue
        if size % batch_size:
            raise DatasetInputError("Logical group cannot be split into complete global_batch_size scheduling batches")
        # Preserve the sampled group order and every local mini-batch ID. Local
        # mini batches may be smaller than GBS; they are not training steps.
        for start in range(0, size, batch_size):
            yield {key: values[start:start + batch_size] for key, values in batch.items()}


def _limited_epochs(loader, train_iters, consumed_train_samples, batch_size=None):
    if not isinstance(consumed_train_samples, int) or consumed_train_samples < 0:
        raise DatasetInputError("consumed_train_samples must be a nonnegative integer")
    consumed = 0
    iterator = iter(_scheduled_batches(loader, batch_size))
    for step in range(train_iters):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(_scheduled_batches(loader, batch_size))
            batch = next(iterator)
        count = len(batch["prompts"])
        if consumed < consumed_train_samples:
            if consumed + count > consumed_train_samples:
                raise DatasetInputError("consumed_train_samples must fall on a submitted complete logical-group boundary")
            consumed += count
            continue
        # Repeated rows in one mixed rollout (e.g. across an epoch boundary)
        # must not merge their N trajectories. The occurrence is reproducible
        # from the committed dispatch position, without mutating cached rows.
        batch = dict(batch)
        identities = batch.get("sample_uid", batch.get("prompt_id", list(range(count))))
        batch["sample_uid"] = [f"{identity}:occurrence:{step}:{i}" for i, identity in enumerate(identities)]
        yield batch
    if consumed < consumed_train_samples:
        raise DatasetInputError("consumed_train_samples exceedsthe configured training sample count")


def build_rollout_dataloaders(data_loader_config, validate_num_samples, consumed_train_samples,
                             *, data_config, tokenizer, processor=None, model_path=None, trainer_config=None):
    """Build (train_iterator, val_loader, test_loader) for separated training."""
    if option(data_loader_config, "runtime_work_mode", "one_step_off") not in ("one_step_off", "fully_async"):
        from aura.trainer.train_adapter.mindspeed_rl.utils.default_train_dataloader import default_train_dataloader
        return default_train_dataloader(data_loader_config, validate_num_samples, consumed_train_samples)
    keys = list(option(data_loader_config, "dataset_additional_keys", []) or [])

    def parquet_builder():
        nonlocal tokenizer, processor
        train_files = parquet_files(option(data_config, "train_files"))
        val_files = parquet_files(option(data_config, "val_files"), required=False)
        if tokenizer is None:
            from verl.utils import hf_tokenizer, hf_processor
            tokenizer = hf_tokenizer(model_path, trust_remote_code=option(data_config, "trust_remote_code", False))
            processor = hf_processor(model_path, trust_remote_code=option(data_config, "trust_remote_code", False))
        train = prepare_parquet_dataset(train_files, data_config, tokenizer, processor, keys, is_train=True)
        val = prepare_parquet_dataset(val_files, data_config, tokenizer, processor, keys, is_train=False) if val_files else None
        batch_size = int(option(data_loader_config, "global_batch_size", option(data_config, "train_batch_size", 1)))
        sampler = PromptBatchSampler(train, batch_size, int(option(data_loader_config, "seed", 0)),
                                     not option(data_loader_config, "no_shuffle", False),
                                     option(data_loader_config, "drop_last", True))
        if not sampler.drop_last and sampler.groups is None and len(train) % batch_size:
            raise DatasetInputError("Separated training requires complete global_batch_size batches; set drop_last=true for a short tail batch")
        if sampler.groups is not None:
            validate_scheduled_group_sizes([len(group) for group in sampler.groups], batch_size)
        loader = DataLoader(IndexedDataset(train), batch_sampler=sampler,
                            num_workers=int(option(data_loader_config, "num_workers", 0)),
                            collate_fn=RolloutCollator(keys, train.aura_fingerprint))
        val_loader = None
        if val is not None:
            val_loader = DataLoader(IndexedDataset(val), batch_size=batch_size, shuffle=False,
                                    collate_fn=RolloutCollator(keys, val.aura_fingerprint))
        return (_limited_epochs(loader, int(option(data_loader_config, "train_iters", len(loader))),
                                consumed_train_samples, batch_size), val_loader, None)

    def bin_idx_builder():
        from aura.trainer.train_adapter.mindspeed_rl.utils.default_train_dataloader import default_train_dataloader
        from aura.trainer.train_adapter.mindspeed_rl.one_step_off_policy.train_dataloader import optimize_train_dataloader
        builder = optimize_train_dataloader if option(data_loader_config, "data_optimized", False) else default_train_dataloader
        try:
            _validate_legacy_indexes(data_loader_config)
            return builder(data_loader_config, validate_num_samples, consumed_train_samples)
        except (OSError, EOFError, ValueError, KeyError, IndexError, struct.error) as exc:
            reraise_runtime_cause(exc)
            raise DatasetInputError(f"Failed to read bin/idx: {exc}") from exc

    result, resolution = resolve_source(data_loader_config, parquet_builder, bin_idx_builder)
    if resolution.resolved_format == "parquet":
        from .resume import validate_parquet_resume
        validate_parquet_resume(trainer_config)
    return result


def _validate_legacy_indexes(config):
    """Check index metadata with the official reader without scanning training data."""
    import glob
    import os
    from mindspeed_rl.datasets.indexed_dataset import IndexedDataset
    prefix = option(config, "train_data_path") or option(config, "data_path")
    expected = None
    for path in sorted(glob.glob(prefix + "_packed_*_document.idx")):
        dataset = IndexedDataset(path[:-4])
        count = len(dataset)
        if not count:
            raise DatasetInputError(f"No valid samples in bin/idx column: {path}")
        if expected is not None and count != expected:
            raise DatasetInputError(f"Inconsistent sample counts across bin/idx columns: {path} ({count} != {expected})")
        expected = count
        lengths = dataset.index.sequence_lengths
        offsets = dataset.index.sequence_pointers
        byte_lengths = lengths.astype(np.int64) * np.dtype(dataset.index.dtype).itemsize
        if np.any(lengths < 0) or np.any(offsets < 0) or np.any(offsets + byte_lengths > os.path.getsize(path[:-4] + ".bin")):
            raise DatasetInputError(f"bin/idx index length or offset exceeds file bounds: {path}")
