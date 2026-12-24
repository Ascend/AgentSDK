# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
import asyncio
import io
from unittest.mock import MagicMock

import pytest
import torch
from fastapi import UploadFile

from aura.controllers.train_controller.train_queue import TrainQueue
from aura.controllers.train_controller.train_server import TrainServer


def upload(value, sequence=None):
    handle = io.BytesIO()
    output = {"input_ids": [torch.tensor([value])]}
    if sequence is not None:
        output["_streaming_delivery"] = {"stream": "test-source", "sequence": sequence}
    torch.save(output, handle)
    handle.seek(0)
    return UploadFile(file=handle, filename="batch.pt")


@pytest.mark.asyncio
async def test_slow_trainer_blocks_before_deserializing_next_upload(monkeypatch):
    monkeypatch.setattr(TrainServer.__init__.__globals__["ray"], "get_actor", lambda *a, **k: MagicMock())
    server = TrainServer(1, 4, 2, streaming=True)
    metrics = {key: 0.0 for key in ("rollout_cost", "resharding_to_infer", "toolcall_reward_mean",
               "toolcall_reward_min", "toolcall_reward_max", "res_reward_mean", "res_reward_min", "res_reward_max")}
    first, second = upload(1), upload(2)
    await server.receive_minibatch(file=first, **metrics)
    assert server.queue_instance.size() == server.queue_instance.get_max_len() == 1
    producer = asyncio.create_task(server.receive_minibatch(file=second, **metrics))
    await asyncio.sleep(0.02)
    assert not producer.done()
    assert second.file.tell() == 0  # Still spooled; no resident decoded tensor batch.
    response = await server.pop_minibatch()
    assert int(torch.load(io.BytesIO(response.body), weights_only=False)["input_ids"][0][0]) == 1
    await asyncio.wait_for(producer, timeout=2)
    assert second.file.closed
    assert server.queue_instance.size() == 1
    response = await server.pop_minibatch()
    assert int(torch.load(io.BytesIO(response.body), weights_only=False)["input_ids"][0][0]) == 2
    assert server.queue_instance.size() == 0


def test_bounded_training_queue_refuses_overflow_without_losing_metrics():
    queue = TrainQueue(1, 4, 8, bounded=True)
    assert not queue.add_minibatch("first", {"id": 1})
    with pytest.raises(OverflowError):
        queue.add_minibatch("second", {"id": 2})
    assert queue.pop_batch() == ("first", {"id": 1})
    assert queue.size() == len(queue.metric_queue) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("sequence", [True, 0, "1"])
async def test_invalid_result_id_cannot_change_queue(monkeypatch, sequence):
    monkeypatch.setattr(TrainServer.__init__.__globals__["ray"], "get_actor", lambda *a, **k: MagicMock())
    server = TrainServer(2, 4, 2, streaming=True)
    metrics = {key: 0.0 for key in ("rollout_cost", "resharding_to_infer", "toolcall_reward_mean",
               "toolcall_reward_min", "toolcall_reward_max", "res_reward_mean", "res_reward_min", "res_reward_max")}
    with pytest.raises(ValueError, match="Invalid streaming result delivery ID"):
        await server.receive_minibatch(file=upload(7, sequence=sequence), **metrics)
    assert server.queue_instance.size() == 0
    assert server.last_delivery is None


@pytest.mark.asyncio
async def test_result_timeout_retry_after_consumption_is_not_trained_twice(monkeypatch):
    monkeypatch.setattr(TrainServer.__init__.__globals__["ray"], "get_actor", lambda *a, **k: MagicMock())
    server = TrainServer(2, 4, 2, streaming=True)
    metrics = {key: 0.0 for key in ("rollout_cost", "resharding_to_infer", "toolcall_reward_mean",
               "toolcall_reward_min", "toolcall_reward_max", "res_reward_mean", "res_reward_min", "res_reward_max")}
    await server.receive_minibatch(file=upload(7, sequence=11), **metrics)
    await server.receive_minibatch(file=upload(7, sequence=11), **metrics)
    assert server.queue_instance.size() == 1
    output = torch.load(io.BytesIO((await server.pop_minibatch()).body), weights_only=False)
    assert "_streaming_delivery" not in output
    await server.receive_minibatch(file=upload(7, sequence=11), **metrics)
    assert server.queue_instance.size() == 0
    with pytest.raises(ValueError, match="gap"):
        await server.receive_minibatch(file=upload(9, sequence=13), **metrics)
    await server.receive_minibatch(file=upload(8, sequence=12), **metrics)
    assert server.queue_instance.size() == 1


@pytest.mark.asyncio
async def test_refill_error_after_acceptance_cannot_reenqueue_a_retried_result(monkeypatch):
    monkeypatch.setattr(TrainServer.__init__.__globals__["ray"], "get_actor", lambda *a, **k: MagicMock())
    server = TrainServer(2, 4, 2, streaming=True)
    metrics = {key: 0.0 for key in ("rollout_cost", "resharding_to_infer", "toolcall_reward_mean",
               "toolcall_reward_min", "toolcall_reward_max", "res_reward_mean", "res_reward_min", "res_reward_max")}
    server.dispatch_actor.send_batch_groups.remote.side_effect = OSError("dispatch connection lost")
    with pytest.raises(OSError, match="connection lost"):
        await server.receive_minibatch(file=upload(7, sequence=11), **metrics)
    # The result was accepted before the refill notification failed.
    assert server.queue_instance.size() == 1
    await server.receive_minibatch(file=upload(7, sequence=11), **metrics)
    assert server.queue_instance.size() == 1
