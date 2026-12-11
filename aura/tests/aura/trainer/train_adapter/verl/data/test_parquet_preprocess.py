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

"""Run with unittest; AURA_TEST_VERL=1 also requires real veRL round-trip tests."""

import builtins
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[6] / "cli"))
import parquet_preprocess
import preprocess_data


def native_record(index=0):
    return {
        "prompt": [{"role": "user", "content": f"题目 {index}：1+1？"}],
        "reward_model": {"style": "rule", "ground_truth": "2"},
        "data_source": "math",
        "extra_info": {"index": index, "split": "train"},
        "level": 2,
    }


class ParquetPreprocessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "result"

    def json_input(self, records, name="source.jsonl"):
        path = self.root / name
        with path.open("w", encoding="utf-8") as stream:
            if path.suffix == ".jsonl":
                for record in records:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            else:
                json.dump(records, stream, ensure_ascii=False)
        return path

    def run_conversion(self, path, **kwargs):
        config = {"input": str(path), "output_prefix": str(self.output), "output_format": "parquet", **kwargs}
        return preprocess_data.preprocess(config)

    def read_rows(self, files):
        return pa.concat_tables([pq.read_table(path) for path in files]).to_pylist()

    def test_native_parquet_preserves_schema_metadata_and_values(self):
        table = pa.Table.from_pylist([native_record()]).replace_schema_metadata({b"provenance": b"native"})
        table = table.set_column(table.schema.get_field_index("level"), "level", table["level"].cast(pa.int32()))
        source = self.root / "native.parquet"
        pq.write_table(table, source)
        expected = pq.read_table(source)
        files = self.run_conversion(source, map_keys={"prompt": "question", "response": "labels"})
        self.assertTrue(expected.equals(pq.read_table(files[0]), check_metadata=True))
        self.assertNotIn("labels", pq.read_schema(files[0]).names)

    def test_qa_mapping_retains_additional_and_late_columns(self):
        records = [
            {"question": "中文与\\LaTeX\n1+1?", "labels": "2", "custom": {"a": 1}},
            {"question": "空答案保留", "labels": "", "custom": {"b": 2}, "late": [1, 2]},
        ]
        rows = self.read_rows(self.run_conversion(self.json_input(records), map_keys={"prompt": "question", "response": "labels", "query": ""}))
        self.assertEqual(rows[0]["prompt"], [{"role": "user", "content": records[0]["question"]}])
        self.assertEqual(rows[1]["reward_model"], {"style": "rule", "ground_truth": ""})
        self.assertEqual(rows[1]["labels"], "")
        self.assertEqual(rows[1]["late"], [1, 2])
        self.assertIsNone(rows[0]["late"])
        self.assertEqual(rows[1]["custom"]["b"], 2)
        self.assertEqual([row["extra_info"]["index"] for row in rows], [0, 1])

    def test_messages_mapping_preserves_roles_and_metadata(self):
        messages = [{"role": "system", "content": "solve"}, {"role": "user", "content": "Q", "name": "student"}]
        source = self.json_input([{"messages": messages, "answer": "A", "extra_info": {"id": "x"}}], "source.json")
        row = self.read_rows(self.run_conversion(source, map_keys={"prompt": "messages", "response": "answer"}))[0]
        self.assertEqual(row["prompt"][0]["role"], "system")
        self.assertEqual(row["prompt"][1]["name"], "student")
        self.assertEqual(row["messages"], row["prompt"])
        self.assertEqual(row["extra_info"], {"id": "x"})

    def test_shards_share_schema_and_retain_order_manifest(self):
        source = self.json_input([native_record(i) for i in range(7)])
        files = self.run_conversion(source, n_subs=3)
        self.assertEqual([len(pq.read_table(file)) for file in files], [2, 2, 3])
        self.assertEqual([row["extra_info"]["index"] for row in self.read_rows(files)], list(range(7)))
        self.assertTrue(all(pq.read_schema(file).equals(pq.read_schema(files[0])) for file in files))
        manifest = json.loads((self.output / "_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["rows"], 7)
        for entry, file in zip(manifest["files"], files):
            content = Path(file).read_bytes()
            self.assertEqual(entry["size"], len(content))
            self.assertEqual(entry["sha256"], hashlib.sha256(content).hexdigest())

    def test_multiple_inputs_keep_list_order_and_optional_columns(self):
        first = self.json_input([native_record(1)], "b.jsonl")
        last_record = native_record(0)
        last_record["late"] = "keep"
        second = self.json_input([last_record], "a.jsonl")
        files = preprocess_data.preprocess({"output_format": "parquet", "input": [str(first), str(second)], "output_prefix": str(self.output)})
        rows = self.read_rows(files)
        self.assertEqual([row["extra_info"]["index"] for row in rows], [1, 0])
        self.assertIsNone(rows[0]["late"])
        self.assertEqual(rows[1]["late"], "keep")

    def test_glob_is_sorted(self):
        self.json_input([native_record(1)], "b.jsonl")
        self.json_input([native_record(0)], "a.jsonl")
        rows = self.read_rows(self.run_conversion(self.root / "*.jsonl"))
        self.assertEqual([row["extra_info"]["index"] for row in rows], [0, 1])

    def test_huggingface_parquet_reader_accepts_all_shards(self):
        from datasets import load_dataset

        source = self.json_input([{"question": "Q", "answer": "A", "tag": i} for i in range(3)])
        files = self.run_conversion(source, map_keys={"prompt": "question", "response": "answer"}, n_subs=2)
        dataset = load_dataset("parquet", data_files=files, split="train", cache_dir=str(self.root / "hf-cache"))
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset[2]["prompt"], [{"role": "user", "content": "Q"}])
        self.assertEqual(dataset[2]["reward_model"]["ground_truth"], "A")
        self.assertEqual(dataset[2]["tag"], 2)

    def test_invalid_record_and_conflicting_answer_do_not_publish(self):
        invalid = [
            {**native_record(), "labels": "WRONG"},
            {**native_record(), "prompt": []},
            {**native_record(), "reward_model": {"ground_truth": "2"}},
            {**native_record(), "extra_info": "bad"},
            {"question": "Q", "answer": 2},
        ]
        for record in invalid:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    self.run_conversion(self.json_input([record]), map_keys={"prompt": "question", "response": "answer"})
                self.assertFalse(self.output.exists())
                self.assertEqual(list(self.root.glob(".result.parquet*")), [])

    def test_invalid_configuration_does_not_publish(self):
        source = self.json_input([native_record()])
        for kwargs in ({"n_subs": 0}, {"n_subs": True}, {"n_subs": 2}, {"map_keys": {"query": "context"}}, {"merge_group_keys": []}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.run_conversion(source, **kwargs)
        self.assertFalse(self.output.exists())

    def test_empty_and_duplicate_inputs_rejected(self):
        empty = self.json_input([])
        with self.assertRaises(ValueError):
            self.run_conversion(empty)
        source = self.json_input([native_record()])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            preprocess_data.preprocess({"output_format": "parquet", "input": [str(source), str(source)], "output_prefix": str(self.output)})

    def test_existing_output_is_untouched(self):
        self.output.mkdir()
        marker = self.output / "owner.txt"
        marker.write_text("untouched")
        with self.assertRaises(FileExistsError):
            self.run_conversion(self.json_input([native_record()]))
        self.assertEqual(marker.read_text(), "untouched")
        self.assertEqual(list(self.output.iterdir()), [marker])

    def test_existing_writer_lock_is_untouched(self):
        lock = self.root / ".result.parquet.lock"
        lock.write_text("other writer")
        with self.assertRaises(FileExistsError):
            self.run_conversion(self.json_input([native_record()]))
        self.assertEqual(lock.read_text(), "other writer")

    def test_second_shard_failure_leaves_no_published_output(self):
        original = pq.write_table
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated write interruption")
            return original(*args, **kwargs)

        with patch.object(pq, "write_table", side_effect=fail_second), self.assertRaises(OSError):
            self.run_conversion(self.json_input([native_record(i) for i in range(3)]), n_subs=2)
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob(".result.parquet*")), [])

    def test_corrupt_round_trip_is_not_published(self):
        with patch.object(pq, "read_table", return_value=pa.table({"wrong": [1]})), self.assertRaisesRegex(ValueError, "round-trip"):
            self.run_conversion(self.json_input([native_record()]))
        self.assertFalse(self.output.exists())

    def test_parquet_dispatch_does_not_import_tokenizer_or_mindspeed(self):
        real_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name.startswith(("third_party", "mindspeed_rl")):
                raise AssertionError(f"Parquet imported bin/idx dependency: {name}")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import):
            files = self.run_conversion(self.json_input([native_record()]))
        self.assertEqual(len(files), 1)

    def test_invalid_format_rejected_before_optional_imports(self):
        with self.assertRaisesRegex(ValueError, "output_format"):
            preprocess_data.preprocess({"output_format": "auto"})

    @unittest.skipUnless(os.environ.get("AURA_TEST_VERL") == "1", "set AURA_TEST_VERL=1 in the veRL environment")
    def test_real_verl_dataset_and_collate_round_trip(self):
        from omegaconf import OmegaConf
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast
        from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn

        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")), unk_token="[UNK]")
        tokenizer.chat_template = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] + '\\n' }}{% endfor %}"
        files = self.run_conversion(self.json_input([native_record(0), native_record(1)]), n_subs=2)
        config = OmegaConf.create({"cache_dir": str(self.root / "cache"), "filter_overlong_prompts": True, "filter_overlong_prompts_workers": 1, "max_prompt_length": 4096, "return_raw_chat": True})
        dataset = RLHFDataset(files, tokenizer, config)
        self.assertEqual(len(dataset), 2)
        batch = collate_fn([dataset[0], dataset[1]])
        self.assertEqual([value["ground_truth"] for value in batch["reward_model"]], ["2", "2"])
        self.assertEqual(batch["raw_prompt"][0][0]["content"], native_record()["prompt"][0]["content"])
        self.assertEqual([value["index"] for value in batch["extra_info"]], [0, 1])
        self.assertEqual(list(batch["level"]), [2, 2])
        self.assertNotIn("labels", batch)


class BinIdxDispatchTests(unittest.TestCase):
    """Dependency-boundary tests; actual bin/idx serialization is tested on NPU runtime."""

    def setUp(self):
        prefix = "third_party.rl.mindspeed_rl.mindspeed_rl."
        self.args = SimpleNamespace(merge_group_keys=None, n_subs=1, input="source", tokenizer_name_or_path="tokenizer", prompt_type="qwen", prompt_type_path="templates")
        self.handler = MagicMock()
        self.validate = MagicMock()
        self.tokenizer = MagicMock(return_value="TOKENIZER")
        self.merge = MagicMock()
        self.build = MagicMock(return_value="DATASET")
        self.get_handler = MagicMock(return_value=self.handler)
        self.config_factory = MagicMock(return_value=self.args)
        definitions = {
            "config_cls.data_handler_config": {"DataHandlerConfig": self.config_factory},
            "config_cls.validate_config": {"validate_data_handler_config": self.validate},
            "datasets.indexed_dataset": {"IndexedDatasetBuilder": MagicMock()},
            "datasets.preprocess_data": {"merge_datasets": self.merge, "build_splitter": MagicMock(return_value="SPLITTER"), "cut_range_to_subs": MagicMock(), "handle_subset": MagicMock()},
            "utils.tokenizer": {"get_tokenizer": self.tokenizer},
            "datasets.data_handler": {"build_dataset": self.build, "get_dataset_handler": self.get_handler},
            "utils.loggers": {"Loggers": MagicMock()},
        }
        modules = {}
        for suffix, attrs in definitions.items():
            name = prefix + suffix
            module = ModuleType(name)
            module.__dict__.update(attrs)
            modules[name] = module
        self.patcher = patch.dict(sys.modules, modules)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_default_binidx_keeps_existing_handler_and_tokenizer_contract(self):
        preprocess_data.preprocess({})
        self.validate.assert_called_once_with(self.args)
        self.tokenizer.assert_called_once_with("tokenizer", prompt_type="qwen", prompt_type_path="templates")
        self.get_handler.assert_called_once_with(self.args, "DATASET", "TOKENIZER", "SPLITTER")
        self.handler.serialize_to_disk.assert_called_once_with()

    def test_explicit_binidx_uses_same_handler(self):
        preprocess_data.preprocess({"output_format": "bin_idx", "input": "source"})
        self.config_factory.assert_called_once_with({"input": "source"})
        self.handler.serialize_to_disk.assert_called_once_with()

    def test_binidx_merge_still_returns_before_tokenization(self):
        self.args.merge_group_keys = ["input_ids", "labels"]
        preprocess_data.preprocess({})
        self.merge.assert_called_once_with(self.args)
        self.tokenizer.assert_not_called()
        self.build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
