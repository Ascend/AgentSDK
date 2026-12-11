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

"""Tokenizer-free, local JSON/JSONL/Parquet to native veRL Parquet conversion."""

import copy
import glob
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import tempfile


logger = logging.getLogger(__name__)
SUPPORTED_SUFFIXES = {".json", ".jsonl", ".parquet"}


def _input_files(value):
    if isinstance(value, (str, os.PathLike)):
        value = [value]
    if value is None:
        raise ValueError("input must specify local JSON, JSONL or Parquet files")
    files = []
    seen = set()
    for entry in value:
        path = Path(entry).expanduser()
        if path.is_dir():
            matches = sorted(p for p in path.iterdir() if p.suffix.lower() in SUPPORTED_SUFFIXES)
        else:
            matches = [Path(p) for p in sorted(glob.glob(str(path)))]
        if not matches:
            raise ValueError(f"input matched no supported files: {entry}")
        for match in matches:
            if not match.is_file() or match.suffix.lower() not in SUPPORTED_SUFFIXES:
                raise ValueError(f"unsupported input file: {match}")
            resolved = match.resolve()
            if resolved in seen:
                raise ValueError(f"duplicate input file: {match}")
            files.append(resolved)
            seen.add(resolved)
    if not files:
        raise ValueError("input must contain at least one file")
    return files


def _validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("prompt must be a nonempty list of chat messages")
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("role"), str) or not message["role"]:
            raise ValueError("each prompt message must contain a nonempty role")
        content = message.get("content")
        if not isinstance(content, (str, list)):
            if content is not None or not isinstance(message.get("tool_calls"), list):
                raise ValueError("message content must be text or content blocks (or tool_calls with null content)")


def _normalize_record(record, index, mapping, data_source):
    if not isinstance(record, dict):
        raise ValueError("each input record must be an object")
    result = copy.deepcopy(record)
    prompt_key = mapping.get("prompt", "prompt")
    answer_key = mapping.get("response", "answer")
    # Native fields take precedence over mappings inherited from a bin/idx config.
    prompt = result.get("prompt", result.get(prompt_key))
    if isinstance(prompt, str):
        if not prompt.strip():
            raise ValueError("question must not be empty")
        prompt = [{"role": "user", "content": prompt}]
    _validate_messages(prompt)
    result["prompt"] = prompt

    if "reward_model" not in result:
        answer = result.get(answer_key)
        if not isinstance(answer, str):
            raise ValueError(f"answer field {answer_key!r} must be a string")
        result["reward_model"] = {"style": "rule", "ground_truth": answer}
    reward = result["reward_model"]
    if not isinstance(reward, dict) or not isinstance(reward.get("ground_truth"), str):
        raise ValueError("reward_model.ground_truth must be a string")
    if not isinstance(reward.get("style"), str) or not reward["style"]:
        raise ValueError("reward_model.style must be a nonempty string")
    if "labels" in result and result["labels"] != reward["ground_truth"]:
        raise ValueError("labels conflicts with reward_model.ground_truth")

    if "extra_info" not in result:
        result["extra_info"] = {"index": index}
    if not isinstance(result["extra_info"], dict):
        raise ValueError("extra_info must be an object")
    if "data_source" not in result:
        result["data_source"] = data_source
    if not isinstance(result["data_source"], str) or not result["data_source"]:
        raise ValueError("data_source must be a nonempty string")
    return result


def _read_table(path, mapping, data_source, offset, pa, pq):
    if path.suffix.lower() == ".parquet":
        source = pq.read_table(path)
        records = source.to_pylist()
    else:
        source = None
        with path.open(encoding="utf-8") as stream:
            if path.suffix.lower() == ".jsonl":
                records = [json.loads(line) for line in stream if line.strip()]
            else:
                records = json.load(stream)
        if not isinstance(records, list):
            raise ValueError(f"{path}: JSON input must be a list of records")
    if not records:
        raise ValueError(f"{path}: input contains no records")
    normalized = []
    for row_number, record in enumerate(records):
        try:
            normalized.append(_normalize_record(record, offset + row_number, mapping, data_source))
        except ValueError as error:
            raise ValueError(f"{path}: row {row_number + 1}: {error}") from error
    if source is not None and normalized == records:
        return source  # Preserve native Arrow types, metadata and column ordering.
    # from_pylist infers top-level columns from its first record; use a union so
    # additional columns that first occur in a later record are not discarded.
    columns = dict.fromkeys(key for record in normalized for key in record)
    return pa.table({key: [record.get(key) for record in normalized] for key in columns})


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preprocess_parquet(config):
    """Publish a complete, new output directory and return its shard paths.

    ``output_prefix`` is a directory for Parquet, not a bin/idx filename prefix.
    Inputs retain their list order; globs/directories are sorted. Each invocation
    handles one logical split. No tokenization, random split or row filtering is
    performed. ``n_subs`` controls the number of nonempty contiguous shards.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if config.get("merge_group_keys") is not None:
        raise ValueError("merge_group_keys is only supported for bin_idx")
    mapping = dict(config.get("map_keys") or {})
    unsupported = {key for key, value in mapping.items() if value and key not in {"prompt", "response"}}
    if unsupported:
        raise ValueError(f"Parquet map_keys supports prompt and response only: {sorted(unsupported)}")
    for key, value in mapping.items():
        if value and not isinstance(value, str):
            raise ValueError(f"map_keys.{key} must be a column name")
    n_subs = config.get("n_subs", 1)
    if isinstance(n_subs, bool) or not isinstance(n_subs, int) or n_subs < 1:
        raise ValueError("n_subs must be a positive integer")
    output_value = config.get("output_prefix")
    if not isinstance(output_value, (str, os.PathLike)) or not str(output_value):
        raise ValueError("output_prefix must be a new output directory")
    output = Path(output_value).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing to overwrite output: {output}")
    files = _input_files(config.get("input"))
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name}.parquet.lock"
    lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    stage = None
    try:
        os.close(lock_fd)
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"refusing to overwrite output: {output}")
        tables = []
        rows = 0
        for path in files:
            table = _read_table(path, mapping, config.get("data_source", "custom"), rows, pa, pq)
            tables.append(table)
            rows += len(table)
        # Missing optional columns become null; incompatible column types fail.
        table = pa.concat_tables(tables, promote_options="default")
        if n_subs > rows:
            raise ValueError(f"n_subs ({n_subs}) exceeds number of records ({rows})")
        stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.parquet-", dir=output.parent))
        entries = []
        for index in range(n_subs):
            start = rows * index // n_subs
            end = rows * (index + 1) // n_subs
            shard = table.slice(start, end - start)
            name = f"part-{index:05d}-of-{n_subs:05d}.parquet"
            path = stage / name
            # Retain the Arrow list child field name (item/element) as well.
            pq.write_table(shard, path, use_compliant_nested_type=False)
            # Verify values and types after serialization, before publication.
            reread = pq.read_table(path)
            if not shard.equals(reread, check_metadata=True):
                raise ValueError(f"Parquet round-trip validation failed: {name}")
            with path.open("rb+") as stream:
                os.fsync(stream.fileno())
            entries.append({"path": name, "rows": len(shard), "size": path.stat().st_size, "sha256": _sha256(path)})
        manifest = {"format": "parquet", "rows": rows, "inputs": [str(p) for p in files], "files": entries}
        with (stage / "_manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"refusing to overwrite output: {output}")
        os.rename(stage, output)
        stage = None
        logger.info("Published %d records in %d Parquet shards: %s", rows, n_subs, output)
        return [str(output / entry["path"]) for entry in entries]
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        lock.unlink()
