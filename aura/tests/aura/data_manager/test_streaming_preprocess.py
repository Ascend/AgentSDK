# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from aura.data_manager.streaming_dataset import StreamingDataset


@pytest.mark.parametrize("output_format", ["parquet", "jsonl"])
def test_preprocessing_writes_independent_chunks_and_a_portable_manifest(tmp_path, output_format):
    module_path = Path(__file__).resolve().parents[3] / "cli" / "preprocess_streaming.py"
    spec = importlib.util.spec_from_file_location("preprocess_streaming", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    input_path = tmp_path / "input.jsonl"
    rows = [{"input_ids": [i, i + 1], "labels": [i + 10], "prompt_id": i} for i in range(7)]
    input_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = SimpleNamespace(
        data_loader={"streaming": True, "data_files": [str(input_path)], "chunk_size": 3},
        seq_length=2,
        global_batch_size=1,
        dataset_additional_keys=["labels"],
        tokenizer_name_or_path=None,
        seed=0,
    )
    manifest = module.preprocess_chunks(config, tmp_path / "chunks", output_format)
    metadata = json.loads(manifest.read_text(encoding="utf-8"))
    assert [chunk["rows"] for chunk in metadata["chunks"]] == [3, 3, 1]
    dataset = StreamingDataset.from_config({"streaming": True, "manifest": str(manifest)})
    assert len(dataset) == 9  # estimate, with no scan of serialized rows
    restored = list(dataset)
    for original, decoded in zip(rows, restored):
        assert {key: decoded[key] for key in original} == original
    assert len(restored) == 7
    assert not list((tmp_path / "chunks").glob("*.idx"))


def test_preprocessing_cli_accepts_a_public_dataset_column(tmp_path):
    repository = Path(__file__).resolve().parents[4]
    source = tmp_path / "public.jsonl"
    source.write_text(json.dumps({"tokens": [4, 5, 6]}) + "\n", encoding="utf-8")
    output = tmp_path / "prepared"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repository / "aura")
    completed = subprocess.run(
        [sys.executable, str(repository / "aura/cli/preprocess_streaming.py"),
         "--input", str(source), "--output", str(output), "--prompt-key", "tokens",
         "--seq-length", "2", "--chunk-size", "1"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    records = list(StreamingDataset.from_config({"streaming": True, "manifest": str(output / "manifest.json")}))
    assert len(records) == 1
    assert records[0]["input_ids"] == [4, 5]
