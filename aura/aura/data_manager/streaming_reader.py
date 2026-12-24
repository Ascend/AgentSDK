# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Bounded, resumable JSONL/Parquet readers shared by the training backends."""

import copy
import hashlib
import json
import random

from aura.data_manager.streaming_config import option, streaming_options


def _tuples(value):
    return tuple(_tuples(item) for item in value) if isinstance(value, list) else value


class StreamingReader:
    """Read immutable, ordered files without building a full sample index.

    The cursor points at the next unread record. Parquet recovery skips completed
    files/row groups and decodes at most the current row group. JSONL recovery
    seeks directly to the saved byte offset. Only one process owns the cursor;
    the existing controller distributes its batches across training ranks.
    """

    def __init__(
        self,
        data_files,
        chunk_size=1024,
        num_chunks=None,
        storage_options=None,
        shuffle_buffer_size=0,
        seed=0,
        revision="",
    ):
        super().__init__()
        self.data_files = [data_files] if isinstance(data_files, str) else list(data_files or [])
        if not self.data_files or any(not isinstance(path, str) for path in self.data_files):
            raise ValueError("streaming data_files must be a nonempty ordered list of paths")
        limits = [chunk_size, shuffle_buffer_size] + ([num_chunks] if num_chunks is not None else [])
        if (any(type(value) is not int for value in limits) or chunk_size <= 0
                or (num_chunks is not None and num_chunks <= 0) or shuffle_buffer_size < 0):
            raise ValueError("chunk_size/num_chunks must be positive; shuffle_buffer_size must be nonnegative")
        for path in self.data_files:
            if not path.split("?", 1)[0].endswith((".parquet", ".jsonl")):
                raise ValueError(f"Streaming supports .parquet and .jsonl files: {path}")
        self.chunk_size = chunk_size
        self.estimated_rows = (num_chunks or len(self.data_files)) * chunk_size
        self.storage_options = dict(storage_options or {})
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed or 0
        # Do not serialize credentials in storage_options into checkpoints.
        identity = [self.data_files, chunk_size, shuffle_buffer_size, self.seed, revision]
        self.source_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.epoch = 0
        self._active = False
        self._reset()

    @classmethod
    def from_config(cls, config, data_files=None):
        opts = streaming_options(config)
        paths = option(opts, "data_files") or option(config, "train_data_path") or option(config, "data_path") or data_files
        num_chunks = option(opts, "num_chunks")
        chunk_size = option(opts, "chunk_size")
        manifest = option(opts, "manifest")
        if manifest:
            import fsspec

            with fsspec.open(manifest, "rt", **dict(option(opts, "storage_options", {}) or {})) as handle:
                metadata = json.load(handle)
            if (metadata.get("version") != 1 or not isinstance(metadata.get("chunks"), list)
                    or not metadata["chunks"]
                    or any(not isinstance(entry, dict) or not isinstance(entry.get("path"), str)
                           for entry in metadata["chunks"])):
                raise ValueError("Invalid or empty streaming manifest")
            if chunk_size is None:
                chunk_size = metadata.get("chunk_size", 1024)
            base = manifest.rsplit("/", 1)[0] if "/" in manifest else "."
            paths = [
                entry["path"] if "://" in entry["path"] or entry["path"].startswith("/") else base + "/" + entry["path"]
                for entry in metadata["chunks"]
            ]
            num_chunks = len(paths)
        return cls(
            paths,
            chunk_size=1024 if chunk_size is None else chunk_size,
            num_chunks=num_chunks,
            storage_options=option(opts, "storage_options"),
            shuffle_buffer_size=option(opts, "shuffle_buffer_size", 0),
            seed=option(config, "seed", 0),
            revision=option(opts, "revision", ""),
        )

    def _reset(self):
        self.cursor = {"file": 0, "row_group": 0, "row": 0, "byte": 0}
        self.emitted = 0
        self.buffer = []
        self.file_identity = None
        self.rng = random.Random(self.seed + self.epoch)

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        if self._active:
            raise RuntimeError("Cannot change the epoch while a streaming iterator is active")
        if epoch != self.epoch:
            self.epoch = epoch
            self._reset()

    def __len__(self):
        # A scheduling estimate only: never opens or scans input files.
        return self.estimated_rows

    def state_dict(self):
        return copy.deepcopy(
            {
                "version": 1,
                "source_id": self.source_id,
                "cursor": self.cursor,
                "epoch": self.epoch,
                "emitted": self.emitted,
                "buffer": self.buffer,
                "rng": self.rng.getstate() if self.shuffle_buffer_size else None,
                "file_identity": self.file_identity,
            }
        )

    def load_state_dict(self, state):
        if self._active:
            raise RuntimeError("Close the streaming iterator before restoring its state")
        if state.get("version") != 1 or state.get("source_id") != self.source_id:
            raise ValueError("Streaming checkpoint does not match the source, revision, or reader configuration")
        cursor = state["cursor"]
        if (
            set(cursor) != {"file", "row_group", "row", "byte"}
            or any(type(v) is not int or v < 0 for v in cursor.values())
            or cursor["file"] > len(self.data_files)
            or (cursor["file"] == len(self.data_files) and any(cursor[k] for k in ("row_group", "row", "byte")))
        ):
            raise ValueError("Invalid streaming cursor")
        if any(type(state[key]) is not int or state[key] < 0 for key in ("epoch", "emitted")):
            raise ValueError("Invalid streaming epoch/emitted count")
        if (not isinstance(state["buffer"], list) or any(not isinstance(row, dict) for row in state["buffer"])
                or len(state["buffer"]) > self.shuffle_buffer_size):
            raise ValueError("Streaming checkpoint exceeds shuffle buffer limit")
        # Validate RNG before mutating the live reader, so failed restoration is atomic.
        if bool(self.shuffle_buffer_size) != (state["rng"] is not None):
            raise ValueError("Invalid streaming shuffle RNG state")
        rng = random.Random(self.seed + state["epoch"])
        if state["rng"] is not None:
            rng.setstate(_tuples(state["rng"]))
        self.cursor = copy.deepcopy(cursor)
        self.epoch, self.emitted = state["epoch"], state["emitted"]
        self.buffer = copy.deepcopy(state["buffer"])
        self.file_identity = copy.deepcopy(state["file_identity"])
        self.rng = rng

    def _read_jsonl(self, handle):
        offset = self.cursor["byte"]
        size = handle.seek(0, 2)
        if offset > size:
            raise ValueError("Streaming cursor exceeds JSONL file size")
        if self.cursor["row_group"] or self.cursor["row"]:
            raise ValueError("JSONL cursor cannot contain Parquet row positions")
        if 0 < offset < size:
            handle.seek(offset - 1)
            if handle.read(1) != b"\n":
                raise ValueError("Streaming JSONL cursor is not on a record boundary")
        handle.seek(offset)
        while line := handle.readline():
            self.cursor["byte"] = handle.tell()
            if line.strip():
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("Each JSONL record must be an object")
                yield record

    def _read_parquet(self, handle):
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(handle)
        if (self.cursor["byte"] or self.cursor["row_group"] > parquet.num_row_groups
                or (self.cursor["row_group"] == parquet.num_row_groups and self.cursor["row"])):
            raise ValueError("Streaming cursor exceeds Parquet row group count")
        for group in range(self.cursor["row_group"], parquet.num_row_groups):
            skip = self.cursor["row"] if group == self.cursor["row_group"] else 0
            if skip > parquet.metadata.row_group(group).num_rows:
                raise ValueError("Streaming cursor exceeds Parquet row group length")
            offset = 0
            for batch in parquet.iter_batches(batch_size=self.chunk_size, row_groups=[group]):
                if offset + batch.num_rows <= skip:
                    offset += batch.num_rows
                    continue
                start = max(0, skip - offset)
                for index, record in enumerate(batch.slice(start).to_pylist(), start=start):
                    self.cursor.update(row_group=group, row=offset + index + 1)
                    yield record
                offset += batch.num_rows
            self.cursor.update(row_group=group + 1, row=0)

    def _records(self):
        import fsspec

        while self.cursor["file"] < len(self.data_files):
            path = self.data_files[self.cursor["file"]]
            # fsspec uses ranged reads for object storage; no copy_to_local/cache.
            opened = fsspec.open(path, "rb", **self.storage_options)
            info = opened.fs.info(opened.path)
            identity = {key: str(info[key]) for key in ("size", "mtime", "etag", "ETag", "version_id") if key in info}
            current = {"file": self.cursor["file"], "info": identity}
            if self.file_identity and self.file_identity["file"] == current["file"] and self.file_identity != current:
                raise ValueError("Streaming source file changed since the checkpoint; use immutable files/revisions")
            self.file_identity = current
            with opened as handle:
                reader = self._read_parquet if path.split("?", 1)[0].endswith(".parquet") else self._read_jsonl
                yield from reader(handle)
            self.cursor.update(file=self.cursor["file"] + 1, row_group=0, row=0, byte=0)

    def __iter__(self):
        if self._active:
            raise RuntimeError("Only one iterator may consume a streaming dataset")
        self._active = True
        try:
            records = self._records()
            if not self.shuffle_buffer_size:
                for record in records:
                    self.emitted += 1
                    yield record
                return
            for record in records:
                if len(self.buffer) < self.shuffle_buffer_size:
                    self.buffer.append(record)
                    continue
                index = self.rng.randrange(len(self.buffer))
                record, self.buffer[index] = self.buffer[index], record
                self.emitted += 1
                yield record
            while self.buffer:
                record = self.buffer.pop(self.rng.randrange(len(self.buffer)))
                self.emitted += 1
                yield record
        finally:
            self._active = False


class StreamingBatchLoader:
    """Synchronous batching with checkpoint state at the delivered batch boundary."""

    def __init__(self, dataset, batch_size, collate_fn, drop_last=True):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.dataset = dataset
        self.sampler = None  # verl inspects this optional curriculum-sampler hook.
        self.batch_size = batch_size
        self.collate_fn = collate_fn
        self.drop_last = drop_last

    def __len__(self):
        return (len(self.dataset) + (0 if self.drop_last else self.batch_size - 1)) // self.batch_size

    def __iter__(self):
        batch = []
        for record in self.dataset:
            batch.append(record)
            if len(batch) == self.batch_size:
                yield self.collate_fn(batch)
                batch = []
        if batch and not self.drop_last:
            yield self.collate_fn(batch)

    def state_dict(self):
        return {"dataset": self.dataset.state_dict(), "batch_size": self.batch_size, "drop_last": self.drop_last}

    def load_state_dict(self, state):
        if state["batch_size"] != self.batch_size or state["drop_last"] != self.drop_last:
            raise ValueError("Cannot resume streaming with a different batch configuration")
        self.dataset.load_state_dict(state["dataset"])
