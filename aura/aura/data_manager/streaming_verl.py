# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Reuse verl's per-record formatting without its eager download/index path."""

import copy
import logging
from pathlib import Path

import torch
from torch.utils.data import IterableDataset

from aura.data_manager.streaming_config import option, streaming_options
from aura.data_manager.streaming_dataset import StreamingBatchLoader, StreamingDataset


class RLStreamingDataset(IterableDataset):
    """Text RL records in the same format as the pinned verl RLHFDataset.

    Filtering/tokenization happens as records are consumed. Batch/row-group
    positions and shuffle buffers are carried by the common source reader.
    """

    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1, streaming_config=None):
        super().__init__()
        from verl.utils.dataset.rl_dataset import RLHFDataset

        class StreamingFormatter(RLHFDataset):
            def _download(self, use_origin_parquet=False):
                pass

            def _read_files_and_tokenize(self):
                pass

        if processor is not None:
            raise ValueError(
                "Streaming currently supports text datasets; multimodal processors require a separate adapter"
            )
        if option(option(config, "custom_cls", {}), "path"):
            raise ValueError("Streaming cannot override a custom verl dataset class")
        opts = streaming_options(streaming_config or config)
        buffer_size = option(opts, "shuffle_buffer_size", 0)
        if config.get("shuffle", False) and buffer_size < 2:
            raise ValueError("Streaming shuffle requires shuffle_buffer_size >= 2, or data.shuffle=false")
        self.source = StreamingDataset.from_config(
            {"data_loader": opts, "seed": config.get("seed") or 0}, data_files=data_files,
        )
        if type(max_samples) is not int or max_samples < -1:
            raise ValueError("max_samples must be -1 or a nonnegative integer")
        self.formatter = StreamingFormatter(data_files, tokenizer, config, processor=None, max_samples=max_samples)
        self.max_samples = max_samples
        self.identity = {
            key: copy.deepcopy(config.get(key))
            for key in (
                "prompt_key",
                "max_prompt_length",
                "filter_overlong_prompts",
                "apply_chat_template_kwargs",
                "need_tools_kwargs",
                "return_raw_chat",
                "return_full_prompt",
                "truncation",
                "tool_config_path",
                "function_tool_path",
            )
        }
        self.identity["max_samples"] = max_samples
        self.identity["tokenizer"] = getattr(tokenizer, "name_or_path", None)
        self.identity["chat_template"] = copy.deepcopy(getattr(tokenizer, "chat_template", None))
        self.identity["tool_schemas"] = copy.deepcopy(self.formatter.tool_schemas)

    def __len__(self):
        return min(len(self.source), self.max_samples) if self.max_samples > 0 else len(self.source)

    def _keep_record(self, record):
        from verl.utils.tokenizer import normalize_token_ids

        formatter = self.formatter
        if not formatter.filter_overlong_prompts:
            return True
        try:
            kwargs = dict(formatter.apply_chat_template_kwargs)
            for key in ("tokenize", "return_dict", "return_tensors"):
                kwargs.pop(key, None)
            if formatter.tool_schemas is not None:
                kwargs["tools"] = formatter.tool_schemas
            tokens = formatter.tokenizer.apply_chat_template(
                record[formatter.prompt_key], add_generation_prompt=True, tokenize=True, **kwargs,
            )
            return len(normalize_token_ids(tokens)) <= formatter.max_prompt_length
        except Exception:
            # Match RLHFDataset's malformed-prompt filtering without logging content.
            logging.getLogger(__name__).warning("Skipping invalid streamed prompt at record %s", self.source.emitted)
            return False

    def __iter__(self):
        records = iter(self.source)
        try:
            # verl applies train_max_samples before prompt filtering; zero/-1
            # leave it unlimited. Filtering must not scan past that input prefix.
            while self.max_samples <= 0 or self.source.emitted < self.max_samples:
                record = next(records, None)
                if record is None:
                    return
                if not self._keep_record(record):
                    continue
                self.formatter.dataframe = [copy.deepcopy(record)]
                formatted = self.formatter[0]
                yield formatted
        finally:
            records.close()

    def set_epoch(self, epoch):
        if epoch != self.source.epoch:
            self.source.set_epoch(epoch)

    def state_dict(self):
        return {"source": self.source.state_dict(), "identity": copy.deepcopy(self.identity)}

    def load_state_dict(self, state):
        if state["identity"] != self.identity:
            raise ValueError("Cannot resume streaming with different verl dataset settings")
        self.source.load_state_dict(state["source"])


class StreamingTrainerMixin:
    """Replace only the training loader; keep normal validation and worker setup."""

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler):
        if not isinstance(train_dataset, RLStreamingDataset):
            return super()._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)
        from omegaconf import OmegaConf, open_dict
        from torchdata.stateful_dataloader import StatefulDataLoader
        from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

        if self.config.data.get("dataloader_num_workers", 0) != 0:
            raise ValueError("Streaming requires data.dataloader_num_workers=0 for checkpoint consistency")
        if train_sampler is not None:
            raise ValueError("Streaming datasets cannot use map-style samplers")
        self.train_dataset, self.val_dataset = train_dataset, val_dataset
        collate_fn = collate_fn or default_collate_fn
        self.train_dataloader = StreamingBatchLoader(
            train_dataset,
            self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            collate_fn,
        )
        val_batch_size = self.config.data.get("val_batch_size") or len(val_dataset)
        self.val_dataloader = StatefulDataLoader(
            val_dataset,
            batch_size=val_batch_size,
            num_workers=0,
            drop_last=False,
            collate_fn=collate_fn,
            shuffle=self.config.data.get("validation_shuffle", True),
        )
        if len(self.train_dataloader) < 1 or len(self.val_dataloader) < 1:
            raise ValueError("Training/validation batch size exceeds the dataset length estimate")
        self.total_training_steps = self.config.trainer.get("total_training_steps") or (
            len(self.train_dataloader) * self.config.trainer.total_epochs
        )
        with open_dict(self.config):
            for path in ("actor_rollout_ref.actor.optim", "critic.optim"):
                optim = OmegaConf.select(self.config, path)
                if optim is not None:
                    optim.total_training_steps = self.total_training_steps

    def _load_checkpoint(self):
        result = super()._load_checkpoint()
        if isinstance(self.train_dataloader, StreamingBatchLoader) and self.global_steps:
            # verl skips state restore at an *estimated* epoch boundary. A
            # streaming length estimate cannot establish that boundary.
            config = self.config.trainer
            folder = (
                Path(config.resume_from_path)
                if config.resume_mode == "resume_path"
                else Path(config.default_local_dir) / f"global_step_{self.global_steps}"
            )
            path = folder / "data.pt"
            if not path.is_file():
                raise FileNotFoundError(f"Missing streaming data state for model checkpoint: {path}")
            self.train_dataloader.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        return result
