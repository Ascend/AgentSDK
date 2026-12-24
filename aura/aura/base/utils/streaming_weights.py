# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Reconstruct inference weights directly into their safetensors file."""

import json
import math
import mmap
import os
import struct
import sys

from aura.base.utils.atomic_io import atomic_write
from aura.base.utils.checkpoint_io import release_directory_cache, release_fd_cache


class _ShardReadCache:
    """Advise completed DCP reads in page-aligned ranges."""

    WINDOW_BYTES = 128 * 1024**2

    def __init__(self):
        self.file = None
        self.start = self.end = 0

    def release(self):
        if self.file is not None and not self.file.closed:
            # A later request may need the last partial page of this range.
            start = (self.start + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
            end = self.end // mmap.PAGESIZE * mmap.PAGESIZE
            if end > start:
                release_fd_cache(self.file.fileno(), start, end - start)
        self.file = None

    def advance(self, file, offset, length):
        # FileSystemReader processes one file at a time. Its file order is an
        # optimization hint only: disjoint or backward reads start a new range.
        if self.file is not file or offset != self.end:
            self.release()
            self.file = file
            self.start = offset
        self.end = offset + length
        if self.end - self.start >= self.WINDOW_BYTES:
            self.release()


def save_unsharded_safetensors(state_dict, output_file, chunk_bytes=16 * 1024**2, *, floating_dtype=None):
    """Export local dense weights without staging an entire model on the CPU.

    Distributed weights still require DCP assembly. Only a one-rank DTensor
    whose local and global shapes agree can be written by this function.
    A caller with a known inference dtype can cast floating tensors per chunk.
    Returns False for layouts requiring the normal DCP path, before writing.
    """
    import torch
    from torch.distributed.tensor import DTensor
    from aura.base.utils.checkpoint_io import BoundedWriter

    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("Export chunk size must be a positive byte count")
    if floating_dtype is not None and (
        not isinstance(floating_dtype, torch.dtype) or not floating_dtype.is_floating_point
    ):
        raise ValueError("Inference export dtype must be a floating-point torch dtype")
    tensors = {}
    for name, value in state_dict.items():
        if isinstance(value, DTensor):
            if value.device_mesh.size() != 1:
                return False
            local = value.to_local()
            if local.shape != value.shape:
                return False
            value = local
        if (not isinstance(value, torch.Tensor) or value.is_meta
                or value.layout != torch.strided or not value.is_contiguous()):
            return False
        tensors[name] = value.detach()
    dtypes = {
        name: floating_dtype if floating_dtype is not None and value.is_floating_point() else value.dtype
        for name, value in tensors.items()
    }
    prefix, header = _safetensors_header([(name, dtypes[name], value.shape) for name, value in tensors.items()], torch)

    def write(handle):
        writer = BoundedWriter(handle, 64 * 1024**2)
        writer.write(prefix)
        for name in header:
            flat = tensors[name].view(-1)
            count = max(1, chunk_bytes // max(flat.element_size(), dtypes[name].itemsize))
            for start in range(0, flat.numel(), count):
                # Blocking device-to-host copy: the source is not released or
                # published until every chunk is fully written and synced.
                block = flat[start:start + count].to(device="cpu", dtype=dtypes[name]).view(torch.uint8).numpy()
                writer.write(memoryview(block))
        writer.flush()
    atomic_write(output_file, write)
    return True


def _safetensors_header(metadata, torch):
    if sys.byteorder != "little":
        raise ValueError("Safetensors export requires a little-endian host")
    dtype_names = {
        torch.bool: "BOOL", torch.uint8: "U8", torch.int8: "I8",
        torch.int16: "I16", torch.int32: "I32", torch.int64: "I64",
        torch.float16: "F16", torch.bfloat16: "BF16",
        torch.float32: "F32", torch.float64: "F64",
    }
    for name, code in (("uint16", "U16"), ("uint32", "U32"), ("uint64", "U64"),
                       ("float8_e4m3fn", "F8_E4M3"), ("float8_e5m2", "F8_E5M2")):
        if hasattr(torch, name):
            dtype_names[getattr(torch, name)] = code
    entries = []
    for name, dtype, shape in metadata:
        if not isinstance(name, str) or name == "__metadata__":
            raise ValueError(f"Invalid inference export key: {name}")
        if dtype not in dtype_names:
            raise ValueError(f"Unsupported inference export dtype: {dtype}")
        entries.append((name, shape, torch.empty((), dtype=dtype).element_size(), dtype_names[dtype]))
    entries.sort(key=lambda entry: (-entry[2], entry[0]))
    header, offset = {}, 0
    for name, shape, size, code in entries:
        end = offset + math.prod(shape) * size
        header[name] = {"dtype": code, "shape": list(shape), "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    return struct.pack("<Q", len(encoded)) + encoded, header


def dcp_to_safetensors(sharded_path, output_file):
    """Load DCP into a shared file mapping instead of a full anonymous CPU copy.

    The normal DCP reader still performs all shard assembly. Its destination
    tensors alias the output file, so no second full model is needed to serialize
    them. Drop clean source pages as their chunks are consumed on Linux.
    Publish only after the load, mapping flush and file fsync have succeeded.
    This is an inference export, not a replacement for training checkpoints.
    """
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import DefaultLoadPlanner
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    cache = _ShardReadCache()

    class CheckpointReader(dcp.FileSystemReader):
        # Keep PyTorch's storage reader and transforms. Record the file and byte
        # range so the planner can release the source after copying a tensor.
        pending = None

        def _slice_file(self, file, sinfo):
            result = super()._slice_file(file, sinfo)
            self.pending = (file, sinfo.offset, sinfo.length)
            return result

    class MappedLoadPlanner(DefaultLoadPlanner):
        def commit_tensor(self, read_item, tensor):
            super().commit_tensor(read_item, tensor)
            if reader.pending is not None:
                cache.advance(*reader.pending)
                reader.pending = None

    can_advise = (sys.platform == "linux" and hasattr(os, "posix_fadvise")
                  and hasattr(dcp.FileSystemReader, "_slice_file"))
    reader = CheckpointReader(sharded_path) if can_advise else dcp.FileSystemReader(sharded_path)
    metadata = reader.read_metadata()
    items = []
    for name, item in metadata.state_dict_metadata.items():
        if not isinstance(item, TensorStorageMetadata) or name == "__metadata__":
            raise ValueError(f"Inference export requires tensor entries: {name}")
        items.append((name, item.properties.dtype, item.size))
    prefix, header = _safetensors_header(items, torch)
    offset = max((entry["data_offsets"][1] for entry in header.values()), default=0)

    def write(handle):
        handle.write(prefix)
        handle.truncate(len(prefix) + offset)
        handle.flush()
        descriptor = os.open(handle.name, os.O_RDWR)
        try:
            with mmap.mmap(descriptor, 0, access=mmap.ACCESS_WRITE) as mapping:
                tensors = {}
                try:
                    for name in header:
                        item = metadata.state_dict_metadata[name]
                        count = math.prod(item.size)
                        tensors[name] = (torch.frombuffer(
                            mapping, dtype=item.properties.dtype, count=count,
                            offset=len(prefix) + header[name]["data_offsets"][0],
                        ).reshape(item.size) if count else torch.empty(item.size, dtype=item.properties.dtype))
                    dcp.load(state_dict=tensors, storage_reader=reader,
                             planner=MappedLoadPlanner() if can_advise else None)
                    mapping.flush()
                finally:
                    tensors.clear()
        finally:
            os.close(descriptor)

    try:
        atomic_write(output_file, write)
    finally:
        if can_advise:
            release_directory_cache(sharded_path, ".distcp")
