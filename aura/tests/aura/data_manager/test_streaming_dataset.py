# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
import copy
import json

import fsspec
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aura.data_manager.streaming_dataset import StreamingBatchLoader, StreamingDataset


def write_records(path, records, file_format):
    if file_format == "jsonl":
        path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    else:
        pq.write_table(pa.Table.from_pylist(records), path, row_group_size=5)
    return str(path)


@pytest.fixture(params=["jsonl", "parquet"])
def source(request, tmp_path):
    records = [{"id": index, "input_ids": [index, index + 1], "prompt_id": index // 2} for index in range(23)]
    paths = [
        write_records(tmp_path / f"part-{i}.{request.param}", chunk, request.param)
        for i, chunk in enumerate([records[:11], records[11:]])
    ]
    return paths, records


def test_constructor_and_length_do_not_open_data(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Construction/length must not touch data files")

    monkeypatch.setattr(fsspec, "open", forbidden)
    dataset = StreamingDataset(["obs://bucket/first.parquet"], chunk_size=128, num_chunks=100)
    assert len(dataset) == 12800


@pytest.mark.parametrize("shuffle_buffer_size", [0, 1, 7, 40])
def test_every_sample_appears_once_with_bounded_shuffle(source, shuffle_buffer_size):
    paths, records = source
    dataset = StreamingDataset(paths, chunk_size=3, shuffle_buffer_size=shuffle_buffer_size, seed=42)
    observed = []
    for record in dataset:
        observed.append(record)
        assert len(dataset.buffer) <= shuffle_buffer_size
    assert sorted(observed, key=lambda item: item["id"]) == records


@pytest.mark.parametrize("position", [0, 1, 4, 5, 10, 11, 17, 23])
@pytest.mark.parametrize("shuffle_buffer_size", [0, 7])
def test_resume_matches_uninterrupted_order_including_buffer(source, position, shuffle_buffer_size):
    paths, _ = source
    kwargs = dict(chunk_size=3, shuffle_buffer_size=shuffle_buffer_size, seed=73)
    expected = list(StreamingDataset(paths, **kwargs))
    dataset = StreamingDataset(paths, **kwargs)
    iterator = iter(dataset)
    prefix = [next(iterator) for _ in range(position)]
    # Checkpoints must round-trip through JSON and must not share mutable buffers.
    state = json.loads(json.dumps(dataset.state_dict()))
    snapshot = copy.deepcopy(state)
    resumed = StreamingDataset(paths, **kwargs)
    resumed.load_state_dict(state)
    assert prefix + list(resumed) == expected
    assert state == snapshot
    iterator.close()


def test_resume_does_not_open_completed_files(source, monkeypatch):
    paths, records = source
    dataset = StreamingDataset(paths, chunk_size=3)
    iterator = iter(dataset)
    for _ in range(12):
        next(iterator)
    state = dataset.state_dict()
    iterator.close()
    real_open = fsspec.open
    opened = []

    def traced_open(path, *args, **kwargs):
        opened.append(path)
        assert path != paths[0]
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(fsspec, "open", traced_open)
    resumed = StreamingDataset(paths, chunk_size=3)
    resumed.load_state_dict(state)
    assert list(resumed) == records[12:]
    assert opened == [paths[1]]


def test_memory_filesystem_remote_uri(tmp_path):
    uri = "memory://streaming-test/records.jsonl"
    fs = fsspec.filesystem("memory")
    fs.pipe(uri, b'{"id": 1}\n{"id": 2}\n')
    assert list(StreamingDataset(uri)) == [{"id": 1}, {"id": 2}]
    assert list(tmp_path.iterdir()) == []


def test_revision_mismatch_rejected_without_opening_data(source):
    paths, _ = source
    state = StreamingDataset(paths, revision="v1").state_dict()
    with pytest.raises(ValueError, match="does not match"):
        StreamingDataset(paths, revision="v2").load_state_dict(state)


def test_invalid_cursor_rejected(source):
    paths, _ = source
    dataset = StreamingDataset(paths)
    state = dataset.state_dict()
    state["cursor"]["file"] = -1
    with pytest.raises(ValueError, match="Invalid streaming cursor"):
        dataset.load_state_dict(state)


def test_only_one_iterator_can_own_cursor(source):
    paths, _ = source
    dataset = StreamingDataset(paths)
    iterator = iter(dataset)
    next(iterator)
    with pytest.raises(RuntimeError, match="Only one iterator"):
        next(iter(dataset))
    with pytest.raises(RuntimeError, match="Close the streaming iterator"):
        dataset.load_state_dict(dataset.state_dict())
    iterator.close()
    dataset.load_state_dict(dataset.state_dict())


def test_epoch_reset_is_explicit_and_reproducible(source):
    paths, _ = source
    dataset = StreamingDataset(paths, shuffle_buffer_size=7)
    epoch_zero = list(dataset)
    assert list(dataset) == []
    dataset.set_epoch(1)
    epoch_one = list(dataset)
    assert epoch_zero != epoch_one
    dataset.set_epoch(0)
    assert list(dataset) == epoch_zero


def test_loader_restores_at_delivered_batch_not_newest_prefetch(source):
    paths, records = source
    loader = StreamingBatchLoader(StreamingDataset(paths, chunk_size=3), 4, list)
    iterator = iter(loader)
    trained = next(iterator)
    committed_state = loader.state_dict()
    prefetched = next(iterator)
    assert prefetched == records[4:8]
    resumed = StreamingBatchLoader(StreamingDataset(paths, chunk_size=3), 4, list)
    resumed.load_state_dict(committed_state)
    batches = list(resumed)
    assert trained + [row for batch in batches for row in batch] == records[:20]
    iterator.close()


def test_batch_configuration_change_is_rejected(source):
    paths, _ = source
    state = StreamingBatchLoader(StreamingDataset(paths), 4, list).state_dict()
    with pytest.raises(ValueError, match="different batch configuration"):
        StreamingBatchLoader(StreamingDataset(paths), 8, list).load_state_dict(state)


@pytest.mark.parametrize("kwargs", [{"chunk_size": 0}, {"num_chunks": 0}, {"shuffle_buffer_size": -1}])
def test_invalid_limits(kwargs):
    with pytest.raises(ValueError):
        StreamingDataset("unused.parquet", **kwargs)


def test_empty_jsonl_lines_and_partial_final_batch(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('\n{"id": 1}\n\n{"id": 2}\n{"id": 3}', encoding="utf-8")
    loader = StreamingBatchLoader(StreamingDataset(str(path)), 2, list, drop_last=False)
    assert list(loader) == [[{"id": 1}, {"id": 2}], [{"id": 3}]]


def test_jsonl_rejects_nonobject_records(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text('[1, 2]\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must be an object"):
        list(StreamingDataset(str(path)))


def test_modified_source_file_is_rejected_on_restore(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")
    dataset = StreamingDataset(str(path))
    iterator = iter(dataset)
    next(iterator)
    state = dataset.state_dict()
    iterator.close()
    path.write_text('{"id": 100}\n{"id": 200}\n', encoding="utf-8")
    resumed = StreamingDataset(str(path))
    resumed.load_state_dict(state)
    with pytest.raises(ValueError, match="source file changed"):
        list(resumed)


def test_worker_process_cannot_duplicate_the_single_owner_cursor(source, monkeypatch):
    paths, _ = source
    monkeypatch.setattr("aura.data_manager.streaming_dataset.get_worker_info", lambda: object())
    with pytest.raises(ValueError, match="one owner"):
        next(iter(StreamingDataset(paths)))


@pytest.mark.parametrize("files", [None, [], [123], "bad.bin"])
def test_invalid_sources_fail_at_construction(files):
    with pytest.raises(ValueError):
        StreamingDataset(files)


@pytest.mark.parametrize("field,value", [("epoch", -1), ("emitted", -1), ("emitted", True)])
def test_invalid_checkpoint_counters_fail_atomically(source, field, value):
    paths, _ = source
    dataset = StreamingDataset(paths)
    original = dataset.state_dict()
    state = copy.deepcopy(original)
    state[field] = value
    with pytest.raises(ValueError, match="epoch/emitted"):
        dataset.load_state_dict(state)
    assert dataset.state_dict() == original


@pytest.mark.parametrize("offset", [1, 999999])
def test_jsonl_corrupt_byte_offset_is_not_silently_skipped(tmp_path, offset):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")
    dataset = StreamingDataset(str(path))
    state = dataset.state_dict()
    state["cursor"]["byte"] = offset
    dataset.load_state_dict(state)
    with pytest.raises(ValueError, match="cursor"):
        list(dataset)


def test_invalid_rng_restore_leaves_reader_unchanged(source):
    paths, _ = source
    dataset = StreamingDataset(paths)
    before = dataset.state_dict()
    invalid = copy.deepcopy(before)
    invalid["cursor"]["file"] = 1
    invalid["rng"] = [99, [], None]
    with pytest.raises(ValueError):
        dataset.load_state_dict(invalid)
    assert dataset.state_dict() == before


def test_terminal_cursor_cannot_hide_unread_row_positions(source):
    paths, _ = source
    dataset = StreamingDataset(paths)
    state = dataset.state_dict()
    state["cursor"].update(file=len(paths), row=1)
    with pytest.raises(ValueError, match="cursor"):
        dataset.load_state_dict(state)


@pytest.mark.parametrize("metadata", [{"version": 2, "chunks": [{"path": "x.jsonl"}]},
                                     {"version": 1, "chunks": []},
                                     {"version": 1, "chunks": [{}]}])
def test_invalid_manifest_fails_before_opening_data(tmp_path, metadata):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        StreamingDataset.from_config({"manifest": str(path)})
