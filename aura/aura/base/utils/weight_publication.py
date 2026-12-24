# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Validate immutable inference exports before making a version visible."""

import json
import os
import re
from pathlib import Path


def validate_weight_directory(directory, *, expected_files=None, expected_ranks=None):
    """Check file ranges without materializing model tensors in the coordinator.

    HF indexes and numbered shard names declare the expected shard set. Assembled
    rank exports must include every rank for each worker suffix. Unindexed HF
    exports can only be checked against the producer's supplied file set.
    """
    from safetensors import safe_open

    root = Path(directory)
    files = sorted(root.glob("*.safetensors"))
    if not files or any(not p.is_file() or p.is_symlink() for p in files):
        raise ValueError("Weight export must contain regular safetensors files")
    names = {p.name for p in files}
    if expected_files is not None and names != {Path(p).name for p in expected_files}:
        raise ValueError("Weight export file set differs from the producer manifest")
    numbered = {}
    ranks = {}
    keys_by_file = {}
    for path in files:
        match = re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.safetensors", path.name)
        if match:
            prefix, index, total = match.groups()
            numbered.setdefault((prefix, int(total)), set()).add(int(index))
        if expected_ranks is not None:
            match = re.fullmatch(r"rank_(\d+)(.*?)\.safetensors", path.name)
            if not match:
                raise ValueError(f"Unexpected assembled weight filename: {path.name}")
            ranks.setdefault(match[2], set()).add(int(match[1]))
        # safe_open checks the header, dtype/shape offsets and full file length.
        # get_slice inspects metadata only and does not allocate a model copy.
        with safe_open(path, framework="numpy") as handle:
            keys = set(handle.keys())
            if not keys:
                raise ValueError(f"Empty tensor export: {path.name}")
            for key in keys:
                handle.get_slice(key).get_shape()
            keys_by_file[path.name] = keys
        with path.open("rb") as handle:
            os.fsync(handle.fileno())
    for (_, total), indexes in numbered.items():
        if total < 1 or indexes != set(range(1, total + 1)):
            raise ValueError("Incomplete numbered weight shards")
    for indexes in ranks.values():
        if indexes != set(range(expected_ranks)):
            raise ValueError("Incomplete assembled TP/EP rank set")
    for index in root.glob("*.safetensors.index.json"):
        weight_map = json.loads(index.read_text())["weight_map"]
        if not weight_map or set(weight_map.values()) != names:
            raise ValueError("Weight files do not match the HF index")
        for key, name in weight_map.items():
            if key not in keys_by_file[name]:
                raise ValueError("HF index references a missing tensor")
    return names
