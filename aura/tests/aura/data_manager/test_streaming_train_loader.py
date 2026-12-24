# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from aura.data_manager.streaming_train_loader import (
    StreamingTrainDataset,
    build_streaming_dataloader,
    expand_streaming_metadata,
    prepare_streaming_rollout_batch,
)


@pytest.fixture(params=["jsonl", "parquet"])
def config(request, tmp_path):
    records = [
        {
            "input_ids": [i, i + 1, i + 2],
            "labels": [i + 20],
            "batch_group": i // 4,
            "mini_batch_id": i // 2,
            "prompt_id": i // 2,
        }
        for i in range(16)
    ]
    paths = []
    # Both a physical file boundary and an Arrow batch boundary split a logical group.
    for part, rows in enumerate([records[:7], records[7:]]):
        path = tmp_path / f"part-{part}.{request.param}"
        if request.param == "jsonl":
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        else:
            pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3)
        paths.append(str(path))
    return SimpleNamespace(
        data_loader={
            "streaming": True,
            "data_files": paths,
            "chunk_size": 2,
            "num_chunks": 8,
            "checkpoint_dir": str(tmp_path / "checkpoints"),
        },
        global_batch_size=4,
        num_workers=0,
        no_shuffle=True,
        seq_length=2,
        dataset_additional_keys=["labels"],
        seed=42,
    )


def ids(batch, grouped):
    return [int(tokens[0]) for tokens in batch["input_ids" if grouped else "prompts"]]


@pytest.mark.parametrize("grouped", [False, True])
def test_loader_preserves_batch_boundaries_and_fields(config, grouped):
    stream, val, test = build_streaming_dataloader(config, grouped=grouped)
    batches = list(stream)
    assert val is test is None
    assert [ids(batch, grouped) for batch in batches] == [list(range(i, i + 4)) for i in range(0, 16, 4)]
    assert [int(value[0]) for value in batches[1]["labels"]] == [24, 25, 26, 27]
    assert all(len(tokens) == 2 for tokens in batches[0]["input_ids" if grouped else "prompts"])
    assert batches[1]["_streaming_meta"] == [
        {"prompt_id": i // 2, "mini_batch_id": i // 2, "batch_group": 1} for i in range(4, 8)
    ]
    if grouped:
        assert batches[1]["prompt_id"] == [2, 2, 3, 3]
        assert batches[1]["mini_batch_id"] == [2, 2, 3, 3]
        assert batches[1]["batch_group"] == [1, 1, 1, 1]


@pytest.mark.parametrize("grouped", [False, True])
def test_checkpoint_uses_trained_position_when_dispatch_is_ahead(config, grouped):
    stream, _, _ = build_streaming_dataloader(config, grouped=grouped)
    first = next(stream)
    second = next(stream)
    next(stream)  # Dispatched, but not acknowledged by training.
    stream.commit(1)
    stream.save_checkpoint(1)
    resumed, _, _ = build_streaming_dataloader(config, grouped=grouped, resume_step=1)
    assert ids(next(resumed), grouped) == ids(second, grouped)
    assert ids(first, grouped) == [0, 1, 2, 3]
    assert [ids(batch, grouped) for batch in resumed] == [list(range(8, 12)), list(range(12, 16))]
    assert len(stream.pending_states) == 2
    stream.iterator.close()


def test_missing_matching_checkpoint_fails_instead_of_replaying(config):
    with pytest.raises(FileNotFoundError, match="model checkpoint step 2"):
        build_streaming_dataloader(config, resume_step=2)


def test_untrained_offset_cannot_be_saved(config):
    stream, _, _ = build_streaming_dataloader(config)
    next(stream)
    with pytest.raises(ValueError, match="Only acknowledged"):
        stream.save_checkpoint(1)
    stream.commit(1)
    stream.save_checkpoint(1)
    with pytest.raises(ValueError, match="outside dispatched"):
        stream.commit(2)
    stream.iterator.close()


def test_pending_state_memory_is_bounded(config):
    config.data_loader["max_pending_batches"] = 1
    stream, _, _ = build_streaming_dataloader(config)
    next(stream)
    with pytest.raises(RuntimeError, match="acknowledgements are missing"):
        next(stream)
    stream.commit(1)
    assert ids(next(stream), False) == [4, 5, 6, 7]
    stream.iterator.close()


@pytest.mark.parametrize('grouped', [False, True])
def test_prefetch_checkpoint_is_delivered_position_even_when_producer_is_ahead(config, grouped):
    import time

    config.data_loader['prefetch_batches'] = 1
    stream, _, _ = build_streaming_dataloader(config, grouped=grouped)
    assert stream.loader.thread is not None
    first = next(stream)
    deadline = time.monotonic() + 3
    while stream.loader.queue.qsize() < 1 and time.monotonic() < deadline:
        time.sleep(.01)
    assert stream.loader.queue.qsize() == 1
    assert stream.loader.loader.dataset.source.emitted > 4
    assert ids(first, grouped) == [0, 1, 2, 3]
    stream.commit(1)
    stream.save_checkpoint(1)
    stream.iterator.close()
    assert not stream.loader.thread.is_alive()
    assert not stream.loader.loader.dataset.source._active
    resumed, _, _ = build_streaming_dataloader(config, grouped=grouped, resume_step=1)
    assert ids(next(resumed), grouped) == [4, 5, 6, 7]
    resumed.iterator.close()


@pytest.mark.parametrize('value', [True, -1, 9, '1'])
def test_invalid_prefetch_capacity_is_rejected(config, value):
    config.data_loader['prefetch_batches'] = value
    with pytest.raises(ValueError, match='prefetch_batches'):
        build_streaming_dataloader(config)


def test_prefetch_producer_error_reaches_consumer_and_closes_source(config, monkeypatch):
    config.data_loader['prefetch_batches'] = 1
    monkeypatch.setattr(StreamingTrainDataset, '_prepare',
                        lambda self, row: (_ for _ in ()).throw(ValueError('invalid record')))
    stream, _, _ = build_streaming_dataloader(config)
    with pytest.raises(ValueError, match='invalid record'):
        next(stream)
    assert not stream.loader.thread.is_alive()
    assert not stream.loader.loader.dataset.source._active


def test_prefetch_construction_is_lazy_and_iteration_starts_reader():
    from unittest.mock import MagicMock
    from aura.data_manager.streaming_prefetch import PrefetchedBatches

    loader = MagicMock()
    loader.state_dict.return_value = {'position': 0}
    loader.__iter__.side_effect = ValueError('reader startup failed')
    prefetched = PrefetchedBatches(loader, 1)
    len(prefetched)
    assert prefetched.state_dict() == {'position': 0}
    assert prefetched.thread is None
    loader.__iter__.assert_not_called()
    assert iter(prefetched) is prefetched
    with pytest.raises(ValueError, match='reader startup failed'):
        next(prefetched)
    assert not prefetched.thread.is_alive()


def test_oversized_group_fails_without_unbounded_buffer(config):
    config.data_loader["max_group_samples"] = 2
    with pytest.raises(ValueError, match="exceeds max_group_samples"):
        next(iter(StreamingTrainDataset(config, grouped=True)))


@pytest.mark.parametrize("n_samples", [2, 8])
def test_default_group_limit_includes_presampled_rows(config, tmp_path, n_samples):
    config.global_batch_size = 2
    config.n_samples_per_prompt = n_samples
    group_size = config.global_batch_size * n_samples
    rows = [{"input_ids": [i], "labels": [i + 1], "batch_group": i // group_size,
             "prompt_id": i // n_samples, "mini_batch_id": i // group_size}
            for i in range(2 * group_size)]
    path = tmp_path / "expanded.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    config.data_loader["data_files"] = [str(path)]
    stream, _, _ = build_streaming_dataloader(config, grouped=True)
    batches = list(stream)
    assert [len(batch["input_ids"]) for batch in batches] == [group_size, group_size]
    assert batches[0]["prompt_id"] == [i // n_samples for i in range(group_size)]
    assert ids(batches[1], True) == list(range(group_size, 2 * group_size))


@pytest.mark.parametrize("limit", [1.5, True, "2"])
def test_noninteger_group_limits_cannot_disable_the_buffer_bound(config, limit):
    config.data_loader["max_group_samples"] = limit
    with pytest.raises(ValueError, match="positive integers"):
        StreamingTrainDataset(config, grouped=True)


def test_length_uses_estimate_without_opening_sources(config, monkeypatch):
    dataset = StreamingTrainDataset(config, grouped=True)
    import fsspec

    monkeypatch.setattr(fsspec, "open", lambda *a, **kw: pytest.fail("Unexpected data scan"))
    assert len(dataset) == 4


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("num_workers", 2, "num_workers=0"),
        ("no_shuffle", False, "shuffle_buffer_size"),
    ],
)
def test_unsupported_loader_settings_fail_explicitly(config, key, value, message):
    setattr(config, key, value)
    with pytest.raises(ValueError, match=message):
        build_streaming_dataloader(config)


def test_grouped_row_shuffle_is_rejected(config):
    config.data_loader["shuffle_buffer_size"] = 4
    with pytest.raises(ValueError, match="contiguous batch_group"):
        build_streaming_dataloader(config, grouped=True)


def test_grouped_rollout_keeps_metadata_and_additional_fields(config):
    stream, _, _ = build_streaming_dataloader(config, grouped=True)
    batch = next(stream)
    converted, indexes, metadata = prepare_streaming_rollout_batch(batch, ["labels"], lambda value: value)
    assert indexes == [0, 1, 2, 3]
    assert [len(tokens) for tokens in converted["prompts"]] == [2, 2, 2, 2]
    assert [int(tokens[0]) for tokens in converted["labels"]] == [20, 21, 22, 23]
    assert metadata == {i: {"prompt_id": i // 2, "mini_batch_id": i // 2, "batch_group": 0} for i in range(4)}
    stream.iterator.close()


def test_raw_text_is_tokenized_on_demand_and_labels_are_retained(config):
    dataset = StreamingTrainDataset(config, tokenizer=SimpleNamespace(encode=lambda text, **kwargs: [7, 8, 9]))
    result = dataset._prepare({"prompt": "question", "labels": "answer"})
    assert result["input_ids"].tolist() == [7, 8]
    assert result["labels"].tolist() == [7, 8, 9]


@pytest.mark.parametrize(
    "record,message",
    [
        ({"labels": [1]}, "requires input_ids"),
        ({"input_ids": [], "labels": [1]}, "Empty prompts"),
        ({"input_ids": [1.5], "labels": [1]}, "integer sequences"),
        ({"input_ids": [1]}, "additional_keys"),
        ({"input_ids": [1], "labels": [2], "prompt_id": "wrong"}, "prompt_id must be an integer"),
    ],
)
def test_invalid_records_fail_with_context(config, record, message):
    with pytest.raises(ValueError, match=message):
        StreamingTrainDataset(config)._prepare(record)


@pytest.mark.parametrize("grouped", [False, True])
def test_source_metadata_matches_rollout_sampling(config, grouped):
    stream, _, _ = build_streaming_dataloader(config, grouped=grouped)
    batch = next(stream)
    count = 4 if grouped else 8
    metadata = expand_streaming_metadata(batch, list(range(count)), 2, grouped)
    assert [metadata[i]["prompt_id"] for i in range(count)] == ([0, 0, 1, 1] if grouped else [0, 0, 0, 0, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="not aligned"):
        expand_streaming_metadata(batch, [0], 2, grouped)
    stream.iterator.close()


@pytest.mark.parametrize("field,value", [("tokenizer_name_or_path", "different-model"), ("n_samples_per_prompt", 8)])
def test_resume_rejects_changed_tokenizer_or_sampling_semantics(config, field, value):
    dataset = StreamingTrainDataset(config)
    state = dataset.state_dict()
    setattr(config, field, value)
    changed = StreamingTrainDataset(config)
    with pytest.raises(ValueError, match="identity"):
        changed.load_state_dict(state)


def test_empty_additional_token_field_is_preserved(config):
    dataset = StreamingTrainDataset(config)
    assert dataset._prepare({"input_ids": [7], "labels": []})["labels"].tolist() == []


@pytest.mark.parametrize('mapping_result', [False, True])
def test_chat_tokens_accept_lists_and_batch_encoding(config, mapping_result):
    calls = []

    def template(messages, **kwargs):
        calls.append((messages, kwargs))
        return {"input_ids": [7, 8, 9]} if mapping_result else [7, 8, 9]

    dataset = StreamingTrainDataset(config, tokenizer=SimpleNamespace(apply_chat_template=template))
    result = dataset._prepare({"prompt": [{"role": "user", "content": "question"}], "labels": [10]})
    assert result["input_ids"].tolist() == [7, 8]
    assert result["labels"].tolist() == [10]
    assert calls[0][1] == {"tokenize": True, "add_generation_prompt": True, "return_dict": False}
