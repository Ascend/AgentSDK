# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
import json
from types import SimpleNamespace

import pytest

from aura.controllers.train_controller import dispatch_actor as module
from aura.data_manager.streaming_train_loader import build_streaming_dataloader


@pytest.mark.asyncio
async def test_streaming_dispatch_retries_in_order_and_restores_model_iteration(tmp_path, monkeypatch):
    path = tmp_path / "data.jsonl"
    path.write_text("".join(json.dumps({"input_ids": [i, i + 1]}) + "\n" for i in range(12)), encoding="utf-8")
    config = SimpleNamespace(
        data_loader={"streaming": True, "data_files": [str(path)], "checkpoint_dir": str(tmp_path / "state")},
        global_batch_size=4,
        num_workers=0,
        no_shuffle=True,
        seed=0,
        dataset_additional_keys=[],
    )

    def initialize(config, validation, consumed, **kwargs):
        return build_streaming_dataloader(config, consumed, **kwargs)

    actor_cls = module.DispatchActor.__ray_metadata__.modified_class
    args = dict(
        n_samples_per_prompt=2,
        validate_num_samples=0,
        global_batch_size=4,
        train_iters=3,
        data_loader=config,
        initialize_train_dataloader=initialize,
        consumed_train_samples=0,
        data_optimized=False,
        rollout_server_addr="localhost:9999",
    )
    actor = actor_cls(**args)
    actor.session = SimpleNamespace(closed=False)
    observed = []

    async def failed_send(batch, url, **kwargs):
        observed.append(int(batch["prompts"][0][0]))
        return {"status": 503}

    monkeypatch.setattr(module, "async_send_batch", failed_send)
    assert await actor.send_batch_groups(2) == 0
    assert observed == [0]  # Never send later batches past a failed earlier batch.
    assert len(actor.failed_groups) == 2

    async def successful_send(batch, url, **kwargs):
        observed.append(int(batch["prompts"][0][0]))
        return {"status": 200}

    monkeypatch.setattr(module, "async_send_batch", successful_send)
    assert await actor.send_batch_groups(2) == 2
    assert observed == [0, 0, 4]
    actor.commit_streaming_state(1)
    actor.save_streaming_checkpoint(1)
    actor.train_data_iters.iterator.close()
    # Model iteration is authoritative even when the legacy sample counter differs.
    resumed = actor_cls(**args, resume_iteration=1)
    assert [int(tokens[0]) for tokens in next(resumed.train_data_iters)["prompts"]] == [4, 5, 6, 7]
    resumed.train_data_iters.iterator.close()


def make_dispatch(tmp_path, monkeypatch, rows=20, train_iters=3, capacity=256):
    path = tmp_path / "input.jsonl"
    path.write_text("".join(json.dumps({"input_ids": [i]}) + "\n" for i in range(rows)), encoding="utf-8")
    config = SimpleNamespace(
        data_loader={"streaming": True, "data_files": [str(path)],
                     "checkpoint_dir": str(tmp_path / "checkpoints"), "max_pending_batches": capacity},
        global_batch_size=2, num_workers=0, no_shuffle=True, dataset_additional_keys=[],
    )
    cls = module.DispatchActor.__ray_metadata__.modified_class
    actor = cls(2, 0, 2, train_iters, config,
                lambda config, validation, consumed, **kw: build_streaming_dataloader(config, consumed, **kw),
                0, False, "localhost:9999")
    actor.session = SimpleNamespace(closed=False)
    delivered = []

    async def send(batch, *args, **kwargs):
        delivered.append(batch)
        return {"status": 200}

    monkeypatch.setattr(module, "async_send_batch", send)
    return actor, delivered


@pytest.mark.asyncio
async def test_source_exception_is_terminal_and_visible_to_waiting_trainer(tmp_path, monkeypatch):
    actor, delivered = make_dispatch(tmp_path, monkeypatch)

    def invalid_source():
        raise ValueError('untrusted source detail must not be copied into the RPC error')
        yield  # Keep this a generator so the failure occurs on next().

    actor.train_data_iters.iterator = invalid_source()
    with pytest.raises(ValueError, match='untrusted source detail'):
        await actor.send_batch_groups(1)
    assert delivered == []
    assert actor.train_data_iters.step == 0
    assert actor.data_iter_finished()
    assert 'ValueError' in actor.get_streaming_error()
    assert 'untrusted source detail' not in actor.get_streaming_error()
    with pytest.raises(RuntimeError, match='Streaming source failed'):
        actor._get_from_data_iters()


@pytest.mark.asyncio
async def test_streaming_dispatch_stops_at_requested_train_iterations(tmp_path, monkeypatch):
    actor, delivered = make_dispatch(tmp_path, monkeypatch)
    assert await actor.send_batch_groups(20) == 3
    assert actor.train_data_iters.step == 3
    assert [batch["_streaming_delivery"]["sequence"] for batch in delivered] == [1, 2, 3]
    assert len({batch["_streaming_delivery"]["stream"] for batch in delivered}) == 1
    assert await actor.send_batch_groups(2) == 0
    assert actor.get_streaming_error() is None
    actor.train_data_iters.iterator.close()


@pytest.mark.asyncio
async def test_pending_capacity_returns_backpressure_without_losing_cursor(tmp_path, monkeypatch):
    actor, delivered = make_dispatch(tmp_path, monkeypatch, capacity=1)
    assert await actor.send_batch_groups(8) == 1
    assert await actor.send_batch_groups(8) == 0
    actor.commit_streaming_state(1)
    assert await actor.send_batch_groups(8) == 1
    assert [int(batch["prompts"][0][0]) for batch in delivered] == [0, 2]
    actor.train_data_iters.iterator.close()


@pytest.mark.asyncio
async def test_short_input_reports_requested_training_cannot_finish(tmp_path, monkeypatch):
    actor, delivered = make_dispatch(tmp_path, monkeypatch, rows=3)
    assert await actor.send_batch_groups(8) == 1
    assert "exhausted after 1 batches" in actor.get_streaming_error()
    assert len(delivered) == 1


@pytest.mark.asyncio
async def test_unexpected_transport_error_retains_every_unacknowledged_batch(tmp_path, monkeypatch):
    actor, delivered = make_dispatch(tmp_path, monkeypatch)

    async def broken(*args, **kwargs):
        raise OSError("disconnected")

    monkeypatch.setattr(module, "async_send_batch", broken)
    with pytest.raises(OSError, match="disconnected"):
        await actor.send_batch_groups(3)
    assert len(actor.failed_groups) == 3
    assert "transport failed" in actor.get_streaming_error()

    async def restored(batch, *args, **kwargs):
        delivered.append(batch)
        return {"status": 200}

    monkeypatch.setattr(module, "async_send_batch", restored)
    assert await actor.send_batch_groups(8) == 3
    assert actor.get_streaming_error() is None
    assert [batch["_streaming_delivery"]["sequence"] for batch in delivered] == [1, 2, 3]
    actor.train_data_iters.iterator.close()


@pytest.mark.asyncio
async def test_training_commit_refills_credit_when_early_queue_refill_was_blocked(tmp_path, monkeypatch):
    import asyncio
    from aura.controllers.train_controller.train_controller import TrainController

    actor, delivered = make_dispatch(tmp_path, monkeypatch, capacity=1)
    assert await actor.send_batch_groups(2) == 1
    assert await actor.send_batch_groups(2) == 0  # Queue was popped before training acknowledged it.
    tasks = []

    def send(n_groups):
        task = asyncio.create_task(actor.send_batch_groups(n_groups))
        tasks.append(task)
        return task

    controller = TrainController.__new__(TrainController)
    controller.data_loader = {"streaming": True}
    controller.timing_training_unit = []
    controller.dispatch_actor = SimpleNamespace(
        commit_streaming_state=SimpleNamespace(remote=actor.commit_streaming_state),
        send_batch_groups=SimpleNamespace(remote=send),
        set_current_training_iter=SimpleNamespace(remote=lambda iteration: None),
    )
    monkeypatch.setattr("aura.controllers.train_controller.train_controller.ray.get", lambda result: result)
    controller.finish_training_iteration(1)
    await asyncio.gather(*tasks)
    assert [int(batch["prompts"][0][0]) for batch in delivered] == [0, 2]
    assert len(actor.train_data_iters.pending_states) == 1
    actor.train_data_iters.iterator.close()
