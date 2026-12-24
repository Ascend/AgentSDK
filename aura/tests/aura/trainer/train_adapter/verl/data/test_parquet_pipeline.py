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

"""Integrate real CPU components without mocking veRL datasets, collation, padding, or data managers.

Run: PYTHONPATH=aura python -m unittest discover -s aura/tests/aura/trainer/train_adapter/verl/data -p test_parquet_pipeline.py -v
A full run requires the pinned project dependencies. Skip integration classes only when runtime dependencies
are missing; format-resolution tests always run.
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from aura.trainer.train_adapter.verl.data.format_resolver import (
    DatasetInputError, parquet_files, resolve_source, validate_hybrid_source, reraise_runtime_cause,
)


class FormatResolutionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temp.cleanup)
        self.prefix = str(Path(self.temp.name) / "rl")
        Path(self.prefix + "_packed_input_ids_document.idx").write_bytes(b"idx")
        Path(self.prefix + "_packed_input_ids_document.bin").write_bytes(b"bin")

    def config(self, mode="auto"):
        return {"format": mode, "train_data_path": self.prefix}

    @staticmethod
    def bad():
        raise DatasetInputError("bad parquet")

    def test_parquet_priority(self):
        result, decision = resolve_source(self.config(), lambda: "parquet", lambda: self.fail("unexpected fallback"))
        self.assertEqual(result, "parquet")
        self.assertFalse(decision.fallback_used)

    def test_controlled_fallback_and_explicit_modes(self):
        result, decision = resolve_source(self.config(), self.bad, lambda: "legacy")
        self.assertEqual(result, "legacy")
        self.assertTrue(decision.fallback_used)
        self.assertIn("bad parquet", decision.reason)
        with self.assertRaises(DatasetInputError):
            resolve_source(self.config("parquet"), self.bad, lambda: self.fail("explicit fallback"))
        result, _ = resolve_source(self.config("bin_idx"), lambda: self.fail("explicit parquet"), lambda: "legacy")
        self.assertEqual(result, "legacy")

    def test_all_invalid_reports_both_inputs(self):
        with self.assertRaisesRegex(DatasetInputError, "Parquet:.*bin_idx:"):
            resolve_source({"format": "auto"}, self.bad, lambda: None)

    def test_runtime_failure_never_falls_back(self):
        def oom():
            raise MemoryError("not an input error")
        with self.assertRaises(MemoryError):
            resolve_source(self.config(), oom, lambda: self.fail("runtime fallback"))

    def test_wrapped_runtime_failure_keeps_original_type(self):
        import errno
        for cause in (MemoryError("OOM"), RuntimeError("worker failed"), OSError(errno.ENOMEM, "OOM")):
            wrapper = ValueError("dataset reader wrapper")
            wrapper.__cause__ = cause
            with self.assertRaises(type(cause)):
                reraise_runtime_cause(wrapper)
        reraise_runtime_cause(ValueError("schema error"))

    def test_hybrid_is_parquet_only(self):
        with self.assertRaises(DatasetInputError):
            resolve_source(self.config("bin_idx"), lambda: None, hybrid=True)
        with self.assertRaises(DatasetInputError):
            resolve_source(self.config(), self.bad, lambda: self.fail("hybrid fallback"), hybrid=True)
        cfg = SimpleNamespace(extras={"data_loader": {"format": "bin_idx"}}, data={})
        with self.assertRaises(DatasetInputError):
            validate_hybrid_source(cfg)

    def test_streaming_hybrid_only_delegates_training_files_to_streaming_reader(self):
        cfg = SimpleNamespace(data={"train_files": ["s3://bucket/train.jsonl"]})
        with self.assertRaises(DatasetInputError):
            validate_hybrid_source(cfg)
        validate_hybrid_source(cfg, streaming=True)
        cfg.data["val_files"] = ["s3://bucket/validation.jsonl"]
        with self.assertRaises(DatasetInputError):
            validate_hybrid_source(cfg, streaming=True)

    def test_optional_validation_files_and_wrong_extension(self):
        self.assertEqual(parquet_files(None, required=False), [])
        with self.assertRaises(DatasetInputError):
            parquet_files("data.json")
        for invalid in (123, {"a": "path"}, b"path"):
            with self.assertRaises(DatasetInputError):
                parquet_files(invalid)


def available(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@unittest.skipUnless(all(available(m) for m in ("torch", "tensordict", "omegaconf", "verl", "pyarrow")),
                     "requires the fixed AgentSDK/veRL runtime")
class NativePipelineTests(unittest.TestCase):
    def setUp(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from omegaconf import OmegaConf
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        backend = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "user": 2, "assistant": 3,
                                      "Q": 4, "0": 5, "1": 6, "2": 7, "3": 8, "4": 9}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        self.tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]")
        self.tokenizer.chat_template = "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
        self.rows = [{"prompt": [{"role": "user", "content": f"Q {i}"}],
                      "reward_model": {"style": "rule", "ground_truth": str(i)},
                      "data_source": "math", "extra_info": {"index": i, "tag": f"row-{i}"}}
                     for i in range(4)]
        self.path = self.root / "train.parquet"
        pq.write_table(pa.Table.from_pylist(self.rows), self.path)
        self.data = OmegaConf.create({"train_files": str(self.path), "val_files": None,
                                     "train_batch_size": 2, "max_prompt_length": 64,
                                     "filter_overlong_prompts": False, "return_raw_chat": True,
                                     "prompt_key": "prompt", "cache_dir": str(self.root / "cache"),
                                     "truncation": "error", "apply_chat_template_kwargs": {}})
        self.loader = OmegaConf.create({"format": "parquet", "global_batch_size": 2, "train_iters": 2,
                                       "num_workers": 0, "seed": 3, "no_shuffle": True, "drop_last": True,
                                       "dataset_additional_keys": ["labels"], "data_optimized": False,
                                       "seq_length": 64, "split": "100,0,0", "test_data_path": None,
                                       "data_path": None, "train_data_path": str(self.root / "rl"),
                                       "is_pairwise_dataset": False})

    def build(self, consumed=0):
        from aura.trainer.train_adapter.verl.data.parquet_dataloader import build_rollout_dataloaders
        return build_rollout_dataloaders(self.loader, 0, consumed, data_config=self.data,
                                        tokenizer=self.tokenizer, processor=None)

    def write_bin_idx(self):
        import torch
        import third_party.rl
        from mindspeed_rl.datasets.indexed_dataset import IndexedDatasetBuilder
        for field in ("input_ids", "attention_mask", "labels"):
            prefix = self.loader.train_data_path + f"_packed_{field}_document"
            writer = IndexedDatasetBuilder(prefix + ".bin")
            for row in self.rows:
                prompt = self.tokenizer.apply_chat_template(row["prompt"], tokenize=True,
                                                            add_generation_prompt=True, return_dict=False)
                values = prompt if field == "input_ids" else ([1] * len(prompt) if field == "attention_mask"
                         else self.tokenizer.encode(row["reward_model"]["ground_truth"], add_special_tokens=False))
                writer.add_item(torch.as_tensor(values, dtype=torch.int64))
                writer.end_document()
            writer.finalize(prefix + ".idx")

    def ready(self, batch, optimized):
        from aura.base.utils.pad_process import put_prompts_experience, padding_dict_to_tensor_dict
        from aura.trainer.rollout.rollout_dataset import optimized_preprocess_input, optimized_put_prompt_experience
        if optimized:
            groups, ids = optimized_preprocess_input(batch)
            return optimized_put_prompt_experience(groups, ids, padding_dict_to_tensor_dict,
                                                    n_samples_per_prompt=3, dataset_additional_keys=["labels"])
        return put_prompts_experience(batch, 3, ["labels"])

    def fields(self, packed, indexes):
        from aura.base.utils.pad_process import remove_padding_tensor_dict_to_dict
        from aura.data_manager.infer_data import InferDataManager
        from aura.trainer.train_adapter.verl.data.batch_adapter import generation_fields
        manager = InferDataManager()
        manager.put_experience(packed, indexes)
        # Use the exact columns requested by RolloutWorker; the infer queue
        # must preserve the whole batch, including non-tensor metadata.
        stored, actual_indexes = manager.get_data("actor_rollout", ["prompts", "prompt_length", "labels"], 256)
        restored = remove_padding_tensor_dict_to_dict(stored)
        fields = generation_fields(restored, ["labels"], self.tokenizer,
                                   lambda text, **kwargs: [{"role": "user", "content": text}])
        self.assertEqual(indexes, actual_indexes)
        return restored, fields

    def test_native_labels_metadata_and_n_exactly_once_both_paths(self):
        from aura.trainer.rollout.rollout_dataset import merge_rollout_batches
        iterator, val, test = self.build()
        self.assertIsNone(val)
        batch = merge_rollout_batches(list(iterator))
        for optimized in (False, True):
            packed, indexes = self.ready(batch, optimized)
            restored, fields = self.fields(packed, indexes)
            self.assertEqual(len(indexes), 12)
            self.assertEqual(fields["ground_truth"], [str(i) for i in range(4) for _ in range(3)])
            self.assertEqual(fields["question"], [f"Q {i}" for i in range(4) for _ in range(3)])
            self.assertEqual([r["index"] for r in fields["extra_info"]], [i for i in range(4) for _ in range(3)])
            self.assertEqual(len(set(fields["sample_uid"])), 4)
            self.assertEqual(len(restored["prompts"]), 12)

    def test_resume_and_shuffle_reproduce_committed_boundary(self):
        self.loader.no_shuffle = False
        original = list(self.build()[0])
        resumed = list(self.build(consumed=2)[0])
        self.assertEqual(resumed[0]["sample_uid"], original[1]["sample_uid"])
        with self.assertRaises(DatasetInputError):
            list(self.build(consumed=1)[0])

    def test_real_worker_preserves_native_metadata_from_infer_queue(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from unittest.mock import patch
        from aura.base.utils.pad_process import remove_padding_tensor_dict_to_dict
        from aura.data_manager.infer_data import InferDataManager
        from aura.trainer.rollout.rollout_dataset import merge_rollout_batches
        from aura.trainer.rollout.rollout_worker import RolloutWorker

        # Execute the real actor implementation locally, without starting Ray
        # or binding its method to the ActorClass factory.
        worker_class = RolloutWorker.__ray_metadata__.modified_class

        # Identical text in distinct source rows must retain independent IDs.
        self.rows[1]['prompt'] = self.rows[0]['prompt']
        pq.write_table(pa.Table.from_pylist(self.rows), self.path)
        batch = merge_rollout_batches(list(self.build()[0]))
        for optimized in (False, True):
            packed, indexes = self.ready(batch, optimized)
            manager = InferDataManager()
            manager.put_experience(packed, indexes)
            worker = SimpleNamespace(
                data_manager=manager, dataset_additional_keys=['labels'],
                actor_rollout_dispatch_size=256, tokenizer=self.tokenizer, llm_tokenizer=None,
                remove_padding_tensor_dict_to_dict=remove_padding_tensor_dict_to_dict,
                prompt_ids={}, prompt_count={}, n_samples_per_prompt=3,
            )
            with patch.object(self.tokenizer, 'decode', side_effect=AssertionError('native metadata must not be decoded')):
                tasks, actual_indexes, _ = worker_class.get_data_for_generation(worker)
            self.assertEqual(actual_indexes, indexes)
            self.assertEqual([t['ground_truth'] for t in tasks], [str(i) for i in range(4) for _ in range(3)])
            self.assertEqual([t['question'] for t in tasks], ['Q 0'] * 6 + ['Q 2'] * 3 + ['Q 3'] * 3)
            self.assertEqual([t['prompt_id'] for t in tasks], [i for i in range(4) for _ in range(3)])
            self.assertEqual([t['extra_info']['index'] for t in tasks], [i for i in range(4) for _ in range(3)])
            self.assertEqual(len({t['sample_uid'] for t in tasks}), 4)
            self.assertEqual([t['raw_prompt'] for t in tasks], [row['prompt'] for row in self.rows for _ in range(3)])

    def test_empty_answers_survive_native_and_legacy_padding(self):
        import torch
        import pyarrow as pa
        import pyarrow.parquet as pq
        from aura.base.utils.pad_process import truncate_rows
        for row in self.rows:
            row["reward_model"]["ground_truth"] = ""
        pq.write_table(pa.Table.from_pylist(self.rows), self.path)
        native = next(self.build()[0])
        legacy = {"prompts": native["prompts"],
                  "labels": [torch.empty(0, dtype=torch.int64) for _ in native["prompts"]]}
        for batch in (native, legacy):
            for optimized in (False, True):
                _, fields = self.fields(*self.ready(batch, optimized))
                self.assertEqual(fields["ground_truth"], [""] * 6)
        for left_pad in (False, True):
            rows = truncate_rows(torch.zeros(2, 0, dtype=torch.int64), torch.zeros(2, dtype=torch.int64), left_pad)
            self.assertEqual([row.numel() for row in rows], [0, 0])
            self.assertTrue(all(row.dtype == torch.int64 for row in rows))

    def test_bad_validation_is_not_silently_ignored(self):
        self.data.val_files = str(self.root / "missing.parquet")
        with self.assertRaises(DatasetInputError):
            self.build()

    def test_conflicting_labels_rejected(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        for row in self.rows:
            row["labels"] = "wrong"
        pq.write_table(pa.Table.from_pylist(self.rows), self.path)
        with self.assertRaisesRegex(DatasetInputError, "labels conflicts with reward_model[.]ground_truth"):
            self.build()

    def test_invalid_raw_metadata_falls_back_before_native_getitem(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.write_bin_idx()
        invalid_rows = [dict(row, extra_info="invalid metadata") for row in self.rows]
        pq.write_table(pa.Table.from_pylist(invalid_rows), self.path)
        with self.assertRaisesRegex(DatasetInputError, "extra_info"):
            self.build()
        self.loader.format = "auto"
        for optimized in (False, True):
            self.loader.data_optimized = optimized
            batches = list(self.build()[0])
            self.assertEqual(len(batches), 2)
            answers = []
            for batch in batches:
                _, fields = self.fields(*self.ready(batch, optimized))
                answers.extend(fields["ground_truth"])
            self.assertEqual(answers, [str(i) for i in range(4) for _ in range(3)])

    def test_native_filter_runtime_failures_never_fall_back(self):
        import errno
        from aura.trainer.train_adapter.verl.data.parquet_dataloader import build_rollout_dataloaders
        self.write_bin_idx()
        self.loader.format = "auto"
        self.data.filter_overlong_prompts = True
        self.data.filter_overlong_prompts_workers = 3

        class FailingTextTokenizer:
            def __init__(self, real, failure, stage):
                self.real, self.failure, self.stage = real, failure, stage

            def apply_chat_template(self, messages, **kwargs):
                if self.stage == "template" and messages[0]["content"] == "Q 1":
                    raise self.failure
                return self.real.apply_chat_template(messages, **kwargs)

            def __call__(self, text, **kwargs):
                if self.stage == "tokenize" and "Q 1" in text:
                    raise self.failure
                return self.real(text, **kwargs)

        class TextProcessor:
            def __init__(self, tokenizer):
                self.tokenizer = tokenizer

            def apply_chat_template(self, messages, **kwargs):
                return self.tokenizer.apply_chat_template(messages, **kwargs)

        for failure, use_processor, stage in (
            (MemoryError("filter allocation failed"), False, "template"),
            (RuntimeError("filter worker failed"), True, "template"),
            (OSError(errno.ENOMEM, "filter allocation failed"), True, "tokenize"),
        ):
            with self.subTest(failure=type(failure).__name__, processor=use_processor):
                failing = FailingTextTokenizer(self.tokenizer, failure, stage)
                processor = TextProcessor(failing) if use_processor else None
                # Real RLHFDataset catches this one bad row and retains the
                # other three. The guard must still rethrow the same failure.
                with self.assertRaises(type(failure)) as raised:
                    build_rollout_dataloaders(self.loader, 0, 0, data_config=self.data,
                                             tokenizer=failing, processor=processor)
                self.assertIs(raised.exception, failure)
                self.assertEqual(self.data.filter_overlong_prompts_workers, 3)

    def test_native_filter_restores_objects_and_keeps_valid_filtering(self):
        from aura.trainer.train_adapter.verl.data.parquet_dataloader import prepare_parquet_dataset
        self.data.filter_overlong_prompts = True
        self.data.filter_overlong_prompts_workers = 3
        prepared = prepare_parquet_dataset([str(self.path)], self.data, self.tokenizer, None,
                                           ["labels"], is_train=True)
        self.assertIs(prepared.tokenizer, self.tokenizer)
        self.assertIsNone(prepared.processor)
        self.assertIsNone(prepared.num_workers)
        self.assertIsNone(prepared.config.filter_overlong_prompts_workers)
        self.assertEqual(self.data.filter_overlong_prompts_workers, 3)
        repeated = prepare_parquet_dataset([str(self.path)], self.data, self.tokenizer, None,
                                          ["labels"], is_train=True)
        self.assertEqual(prepared.aura_fingerprint, repeated.aura_fingerprint)
        self.assertEqual(len(prepared), len(self.rows))
        self.data.max_prompt_length = 1
        with self.assertRaisesRegex(DatasetInputError, "No valid Parquet samples"):
            self.build()

    def test_transparent_cache_and_template_change(self):
        first = next(self.build()[0])
        tokenize = self.tokenizer.apply_chat_template
        self.tokenizer.apply_chat_template = lambda *a, **k: self.fail("tokenization repeated despite warm cache")
        second = next(self.build()[0])
        self.assertEqual(first["sample_uid"], second["sample_uid"])
        self.tokenizer.apply_chat_template = tokenize
        self.tokenizer.chat_template += " user"
        changed = next(self.build()[0])
        self.assertNotEqual(first["sample_uid"], changed["sample_uid"])
        self.assertNotEqual(len(first["prompts"][0]), len(changed["prompts"][0]))

    def test_short_tail_has_real_sample_count(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.rows.append({"prompt": [{"role": "user", "content": "Q 4"}],
                          "reward_model": {"style": "rule", "ground_truth": "4"},
                          "data_source": "math", "extra_info": {"index": 4, "tag": "row-4"}})
        pq.write_table(pa.Table.from_pylist(self.rows), self.path)
        self.loader.drop_last = False
        self.loader.train_iters = 3
        with self.assertRaisesRegex(DatasetInputError, "short tail batch"):
            self.build()
        from torch.utils.data import DataLoader
        from aura.trainer.train_adapter.verl.data.parquet_dataloader import (
            prepare_parquet_dataset, PromptBatchSampler, IndexedDataset, RolloutCollator,
        )
        dataset = prepare_parquet_dataset([str(self.path)], self.data, self.tokenizer, None, ["labels"], is_train=True)
        batches = list(DataLoader(IndexedDataset(dataset),
                                 batch_sampler=PromptBatchSampler(dataset, 2, shuffle=False, drop_last=False),
                                 collate_fn=RolloutCollator(["labels"], dataset.aura_fingerprint)))
        self.assertEqual([len(b["prompts"]) for b in batches], [2, 2, 1])
        for optimized in (False, True):
            packed, ids = self.ready(batches[-1], optimized)
            _, fields = self.fields(packed, ids)
            self.assertEqual(ids, [0, 1, 2])
            self.assertEqual(fields["ground_truth"], ["4"] * 3)

    def test_parquet_resume_guard_does_not_change_legacy_loading(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from aura.trainer.train_adapter.verl.data.parquet_dataloader import build_rollout_dataloaders
        from aura.trainer.train_adapter.verl.data.resume import validate_parquet_resume

        checkpoint = self.root / "global_step_1"
        checkpoint.mkdir()
        trainer = {"resume_mode": "resume_path", "resume_from_path": str(checkpoint)}
        loaded = (iter(()), None, None)
        # Check the resolved format, including auto falling back to bin/idx,
        # rather than guessing the format from the requested setting.
        for requested in ("bin_idx", "auto"):
            with patch("aura.trainer.train_adapter.verl.data.parquet_dataloader.resolve_source",
                       return_value=(loaded, SimpleNamespace(resolved_format="bin_idx"))):
                result = build_rollout_dataloaders(
                    {"format": requested}, 0, 0, data_config={}, tokenizer=None,
                    trainer_config=trainer)
                self.assertIs(result, loaded)
        with patch("aura.trainer.train_adapter.verl.data.parquet_dataloader.resolve_source",
                   return_value=(loaded, SimpleNamespace(resolved_format="parquet"))):
            with self.assertRaisesRegex(NotImplementedError, "checkpoint resume"):
                build_rollout_dataloaders(
                    {"format": "auto"}, 0, 0, data_config={}, tokenizer=None,
                    trainer_config=trainer)
        validate_parquet_resume({"resume_mode": "disable"})
        auto = {"resume_mode": "auto", "default_local_dir": str(self.root)}
        validate_parquet_resume(auto)
        (self.root / "latest_checkpointed_iteration.txt").write_text("1", encoding="utf-8")
        with self.assertRaises(NotImplementedError):
            validate_parquet_resume(auto)
        with self.assertRaises(ValueError):
            validate_parquet_resume({"resume_mode": "invalid"})

    def test_metadata_padding_is_scoped_to_prompt_transport(self):
        import torch
        from tensordict import TensorDict
        from aura.base.utils.pad_process import put_prompts_experience, remove_padding_tensor_dict_to_dict
        from aura.data_manager.data_transform import padding_dict_to_tensor_dict_fast

        legacy = padding_dict_to_tensor_dict_fast({"prompts": [torch.tensor([1, 2]), torch.tensor([3])]})
        self.assertIsInstance(legacy, TensorDict)
        with self.assertRaises(TypeError):
            padding_dict_to_tensor_dict_fast({"labels": ["not token IDs"]})
        batch = {"input_ids": [torch.tensor([1, 2]), torch.tensor([3])],
                 "labels": ["answer", ""], "__aura_metadata__": [{"index": 0}, {"index": 1}]}
        packed, indexes = put_prompts_experience(batch, 2, ["labels"])
        restored = remove_padding_tensor_dict_to_dict(packed)
        self.assertEqual(indexes, [0, 1, 2, 3])
        self.assertEqual(restored["labels"], ["answer", "answer", "", ""])
        self.assertEqual(restored["__aura_metadata__"], [{"index": 0}, {"index": 0}, {"index": 1}, {"index": 1}])
        # Legacy optimized scheduling also carries a string occurrence ID,
        # without native Parquet metadata. It must not enter TensorDict.
        scheduled = {"prompts": batch["input_ids"], "sample_uid": ["first", "second"]}
        packed, _ = put_prompts_experience(scheduled, 2)
        restored = remove_padding_tensor_dict_to_dict(packed)
        self.assertEqual(restored["sample_uid"], ["first", "first", "second", "second"])

    def test_existing_group_boundaries_and_duplicate_local_ids(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from aura.trainer.rollout.rollout_dataset import merge_rollout_batches, optimized_preprocess_input
        for i, row in enumerate(self.rows):
            row.update(batch_group=i // 2, mini_batch_id=0, prompt_id=i)
        pq.write_table(pa.Table.from_pylist(self.rows), self.path)
        batches = list(self.build()[0])
        groups, _ = optimized_preprocess_input(merge_rollout_batches(batches))
        self.assertEqual(len(groups), 2)
        self.rows[2]["batch_group"] = 0
        pq.write_table(pa.Table.from_pylist(self.rows), self.path)
        with self.assertRaises(DatasetInputError):
            self.build()

    def test_bin_idx_loader_real_files_both_paths(self):
        self.write_bin_idx()
        self.loader.format = "bin_idx"
        for optimized in (False, True):
            self.loader.data_optimized = optimized
            batches = list(self.build()[0])
            self.assertEqual(len(batches), 2)
            answers = []
            for batch in batches:
                _, fields = self.fields(*self.ready(batch, optimized))
                answers.extend(fields["ground_truth"])
            self.assertEqual(answers, [str(i) for i in range(4) for _ in range(3)])
        self.loader.format = "auto"
        self.data.train_files = str(self.root / "missing.parquet")
        self.assertEqual(len(list(self.build()[0])), 2)

    def test_large_logical_groups_keep_mini_ids_and_resume_subbatches(self):
        import json
        import pyarrow as pa
        import pyarrow.parquet as pq
        self.write_bin_idx()
        from aura.trainer.train_adapter.mindspeed_rl.one_step_off_policy.train_dataset import TrainDataset
        self.loader.train_iters = 4
        for mini_ids in ([0, 0, 1, 1], [0, 1, 2, 3], [0, 0, 0, 1]):
            meta = {"batch_group": [7] * 4, "mini_batch_id": mini_ids, "prompt_id": list(range(4))}
            Path(self.loader.train_data_path + "_packed_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            dataset = TrainDataset(data_prefix=self.loader.train_data_path, is_packed_data=True,
                                   tokenizer=None, seq_length=64, extra_param=self.loader)
            self.assertEqual(len(dataset), 1)
            self.assertEqual(len(dataset[0]), 4)  # Existing whole-group API is retained.
            self.assertEqual([row["mini_batch_id"] for row in dataset[0]], mini_ids)
            for i, row in enumerate(self.rows):
                row.update({key: values[i] for key, values in meta.items()})
            pq.write_table(pa.Table.from_pylist(self.rows), self.path)
            # Packed data retains its original whole-group iteration and
            # consumed // GBS group offset, independently of Parquet scheduling.
            self.loader.format, self.loader.data_optimized = "bin_idx", True
            legacy = list(self.build()[0])
            self.assertEqual([len(batch["prompts"]) for batch in legacy], [4])
            self.assertEqual(list(legacy[0]["mini_batch_id"]), mini_ids)
            self.assertEqual(list(self.build(consumed=2)[0]), [])
            for source, optimized in (("parquet", False), ("parquet", True)):
                self.loader.format, self.loader.data_optimized = source, optimized
                batches = list(self.build()[0])
                self.assertEqual([len(batch["prompts"]) for batch in batches], [2] * 4)
                self.assertEqual([list(batch["mini_batch_id"]) for batch in batches],
                                 [mini_ids[:2], mini_ids[2:]] * 2)
                self.assertEqual(list(batches[0]["batch_group"]), [7, 7])
                self.assertEqual(list(self.build(consumed=2)[0])[0]["sample_uid"], batches[1]["sample_uid"])
                self.assertNotEqual(batches[0]["sample_uid"], batches[2]["sample_uid"])
                for batch in batches:
                    _, fields = self.fields(*self.ready(batch, optimized))
                    self.assertEqual(len(fields["ground_truth"]), 6)
                    self.assertEqual(len(set(fields["sample_uid"])), 2)


if __name__ == "__main__":
    unittest.main()
