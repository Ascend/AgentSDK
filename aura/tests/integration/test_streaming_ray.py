# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""CPU Ray integration: AURA_RUN_RAY_TESTS=1 pytest tests/integration/test_streaming_ray.py."""

import os

import pytest
import ray

from aura.controllers.rollout_controller.rollout_queue import RolloutQueueActor

pytestmark = pytest.mark.skipif(os.environ.get("AURA_RUN_RAY_TESTS") != "1", reason="Opt-in real Ray cluster")


@pytest.fixture(scope="module")
def cluster():
    ray.init(num_cpus=2, include_dashboard=False, object_store_memory=100 * 1024 * 1024)
    yield
    ray.shutdown()


def test_remote_consumer_can_run_while_producer_is_blocked(cluster):
    actor = RolloutQueueActor.options(max_concurrency=16).remote(max_queue_size=1)
    try:
        ray.get(actor.add_queue.remote({"id": 1}), timeout=20)
        blocked = actor.add_queue.remote({"id": 2})
        assert ray.wait([blocked], timeout=0.2)[0] == []
        assert ray.get(actor.queue_size.remote(), timeout=5) == 1
        assert ray.get(actor.pop_queue.remote(), timeout=5) == {"id": 1}
        ray.get(blocked, timeout=5)
        assert ray.get(actor.pop_queue.remote(), timeout=5) == {"id": 2}
    finally:
        ray.kill(actor)


def test_remote_shutdown_wakes_blocked_push(cluster):
    actor = RolloutQueueActor.options(max_concurrency=16).remote(max_queue_size=1)
    try:
        ray.get(actor.add_queue.remote("first"), timeout=20)
        blocked = actor.add_queue.remote("second")
        assert ray.wait([blocked], timeout=0.2)[0] == []
        ray.get(actor.shutdown.remote(), timeout=5)
        with pytest.raises(ray.exceptions.RayTaskError, match="shut down"):
            ray.get(blocked, timeout=5)
    finally:
        ray.kill(actor)


def test_many_blocked_producers_cannot_starve_consumers_or_control(cluster):
    # Regression: previously every actor execution slot could await not_full,
    # making the pop/shutdown needed to unblock them impossible to execute.
    actor = RolloutQueueActor.options(max_concurrency=2).remote(max_queue_size=1)
    try:
        ray.get(actor.add_queue.remote(-1), timeout=20)
        pushes = [actor.add_queue.remote(i) for i in range(32)]
        assert ray.wait(pushes, timeout=0.2)[0] == []
        assert ray.get(actor.queue_size.remote(), timeout=5) == 1
        observed = []
        for _ in range(33):
            # Producers run in their own concurrency group, including when the
            # default group's concurrency is smaller than the waiting RPC count.
            while ray.get(actor.queue_size.remote(), timeout=5) == 0:
                pass
            observed.append(ray.get(actor.pop_queue.remote(), timeout=5))
        ray.get(pushes, timeout=5)
        assert sorted(observed) == list(range(-1, 32))
    finally:
        ray.kill(actor)


def test_remote_delivery_acknowledgement_retry_is_not_reenqueued(cluster):
    actor = RolloutQueueActor.options(max_concurrency=2).remote(max_queue_size=1)
    try:
        token = {"stream": "test", "sequence": 8}
        assert ray.get(actor.add_queue.remote("accepted", token), timeout=20)
        assert not ray.get(actor.add_queue.remote("retry", token), timeout=5)
        assert ray.get(actor.pop_queue.remote(), timeout=5) == "accepted"
        assert not ray.get(actor.add_queue.remote("late retry", token), timeout=5)
        assert ray.get(actor.queue_size.remote(), timeout=5) == 0
    finally:
        ray.kill(actor)


@pytest.mark.asyncio
async def test_http_accept_then_ack_retry_keeps_exactly_one_source_batch(cluster):
    import io

    import httpx
    import torch
    from fastapi import FastAPI

    from aura.controllers.rollout_controller.rollout_server import RolloutServer

    actor = RolloutQueueActor.options(max_concurrency=2).remote(max_queue_size=1)
    app = FastAPI()
    app.include_router(RolloutServer(actor, None).router)
    buf = io.BytesIO()
    torch.save({"prompts": [torch.tensor([7])],
                "_streaming_delivery": {"stream": "http-test", "sequence": 10}}, buf)
    body = buf.getvalue()
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            for _ in range(2):  # Discard the first response as if the connection timed out after acceptance.
                response = await client.post("/rollout/send_batch", files={"file": ("batch.pt", body)})
                assert response.status_code == 200
            assert ray.get(actor.queue_size.remote(), timeout=5) == 1
            batch = ray.get(actor.pop_queue.remote(), timeout=5)
            assert "_streaming_delivery" not in batch
            assert batch["prompts"][0].tolist() == [7]
            response = await client.post("/rollout/send_batch", files={"file": ("batch.pt", body)})
            assert response.status_code == 200
            assert ray.get(actor.queue_size.remote(), timeout=5) == 0
    finally:
        ray.kill(actor)
