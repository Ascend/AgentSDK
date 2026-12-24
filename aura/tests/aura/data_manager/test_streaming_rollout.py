# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
import pytest

from aura.data_manager.streaming_rollout import OrderedRolloutBatches


def metadata(batch_count=3):
    return {i: {"prompt_id": i // 2, "batch_group": i // 4, "mini_batch_id": i // 2,
                "_delivery": {"stream": "test", "sequence": 11 + i // 4}}
            for i in range(batch_count * 4)}


def test_reversed_completion_releases_only_completed_source_prefix():
    collector = OrderedRolloutBatches(metadata())
    batches = []
    for index in reversed(range(12)):
        ready = collector.add(str(index), {"idx": index, "prompt_id": index // 2})
        if index:
            assert ready == []
        batches.extend(ready)
        assert len(collector.results) <= 12  # Only this rollout window is retained.
    assert [batch["delivery"]["sequence"] for batch in batches] == [11, 12, 13]
    assert [list(batch["results"]) for batch in batches] == [list(range(start, start + 4)) for start in (0, 4, 8)]
    collector.finish()
    with pytest.raises(ValueError, match="duplicate"):
        collector.add("0", {})


def test_incomplete_prompt_group_is_padded_with_original_source_indexes():
    collector = OrderedRolloutBatches(metadata(1))
    batches = []
    for index in range(4):
        batches.extend(collector.add(index, None if index == 1 else {"idx": index, "prompt_id": index // 2, "valid": True}))
    result = collector.trajectories(batches[0], lambda prompt_id: {"prompt_id": prompt_id, "valid": False})
    assert [row["idx"] for row in result] == [0, 1, 2, 3]
    assert [row["valid"] for row in result] == [False, False, True, True]
    collector.finish()


def test_missing_task_cannot_advance_committed_source_prefix():
    collector = OrderedRolloutBatches(metadata(1))
    collector.add(3, {"idx": 3, "prompt_id": 1})
    with pytest.raises(RuntimeError, match="before every source task"):
        collector.finish()
    with pytest.raises(ValueError, match="Unknown"):
        collector.add("unknown", {})


@pytest.mark.parametrize("change", [{"stream": "other", "sequence": 12}, {"stream": "test", "sequence": 13}])
def test_source_gaps_and_mixed_streams_are_rejected(change):
    values = metadata(2)
    for i in range(4, 8):
        values[i]["_delivery"] = change
    with pytest.raises(ValueError, match="contiguous"):
        OrderedRolloutBatches(values)


@pytest.mark.parametrize("result", [{"idx": 1, "prompt_id": 0}, {"idx": 0, "prompt_id": 99}])
def test_wrong_result_cannot_be_attached_to_a_source_task(result):
    collector = OrderedRolloutBatches(metadata(1))
    with pytest.raises(ValueError, match="does not match"):
        collector.add(0, result)
    assert "0" in collector.owners
    assert not collector.results
