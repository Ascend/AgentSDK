# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Tokenize/write independent chunks without merging a global bin/idx index."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from aura.data_manager.streaming_train_loader import StreamingTrainDataset


def preprocess_chunks(config, output_dir, output_format="parquet"):
    if output_format not in ("parquet", "jsonl"):
        raise ValueError("output_format must be parquet or jsonl")
    if output_format == "parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = None
    if config.tokenizer_name_or_path:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name_or_path, trust_remote_code=False)
    dataset = StreamingTrainDataset(config, tokenizer=tokenizer)
    chunks = []
    rows = []

    def write_chunk():
        path = output / f"chunk-{len(chunks):06d}.{output_format}"
        if output_format == "parquet":
            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=config.data_loader["chunk_size"])
        else:
            with path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        chunks.append({"path": path.name, "rows": len(rows)})
        rows.clear()

    for record in dataset:
        rows.append({key: value.tolist() if hasattr(value, "tolist") else value for key, value in record.items()})
        if len(rows) == config.data_loader["chunk_size"]:
            write_chunk()
    if rows:
        write_chunk()
    manifest = output / "manifest.json"
    manifest.write_text(json.dumps({"version": 1, "chunk_size": config.data_loader["chunk_size"], "chunks": chunks}, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", required=True, help="Ordered local/remote JSONL or Parquet paths")
    parser.add_argument("--output", required=True, help="New local output directory")
    parser.add_argument("--format", choices=["parquet", "jsonl"], default="parquet")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--seq-length", type=int, default=8192)
    parser.add_argument("--tokenizer-name-or-path")
    parser.add_argument("--prompt-key", default="prompt", help="Source text/chat/token column, such as text")
    parser.add_argument("--additional-keys", nargs="*", default=[])
    args = parser.parse_args()
    config = SimpleNamespace(
        data_loader={"streaming": True, "data_files": args.input, "chunk_size": args.chunk_size,
                     "prompt_key": args.prompt_key},
        tokenizer_name_or_path=args.tokenizer_name_or_path,
        seq_length=args.seq_length,
        global_batch_size=1,
        dataset_additional_keys=args.additional_keys,
        seed=0,
    )
    print(preprocess_chunks(config, args.output, args.format))


if __name__ == "__main__":
    main()
