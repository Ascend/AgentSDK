# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""HTTP admission must not decode every concurrent upload behind a full queue."""
import asyncio
import io
from types import SimpleNamespace

import pytest
import torch
from fastapi import HTTPException, UploadFile

from aura.controllers.rollout_controller.rollout_server import RolloutServer


def upload(index):
    buf = io.BytesIO()
    torch.save({'prompts': [torch.tensor([index])]}, buf)
    buf.seek(0)
    return UploadFile(file=buf, filename='batch.pt')


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [None, True, 0, -1, "2"])
async def test_restore_rejects_invalid_versions_before_loading(version):
    from unittest.mock import AsyncMock

    load = AsyncMock()
    server = RolloutServer(None, None, SimpleNamespace(restore_weights=SimpleNamespace(remote=load)))
    request = SimpleNamespace(json=AsyncMock(return_value={"parameter_version": version}))
    with pytest.raises(HTTPException) as error:
        await server.restore_weights(request)
    assert error.value.status_code == 400
    load.assert_not_awaited()


@pytest.mark.asyncio
async def test_restore_requires_a_matching_inference_receipt_and_blocked_rollout():
    from unittest.mock import AsyncMock

    load = AsyncMock(return_value=3)
    server = RolloutServer(None, None, SimpleNamespace(restore_weights=SimpleNamespace(remote=load)))
    request = SimpleNamespace(json=AsyncMock(return_value={"parameter_version": 2}))
    with pytest.raises(RuntimeError, match="confirm the restored parameter version"):
        await server.restore_weights(request)
    server.running = True
    load.reset_mock()
    with pytest.raises(HTTPException) as error:
        await server.restore_weights(request)
    assert error.value.status_code == 409
    load.assert_not_awaited()


@pytest.mark.asyncio
async def test_blocked_queue_does_not_decode_concurrent_uploads_and_cancel_closes_file():
    started = asyncio.Event()
    capacity = asyncio.Event()
    accepted = []

    async def enqueue(batch):
        started.set()
        await capacity.wait()
        accepted.append(batch['prompts'][0].item())

    server = RolloutServer(SimpleNamespace(add_queue=SimpleNamespace(remote=enqueue)), None)
    files = [upload(i) for i in range(9)]
    first = asyncio.create_task(server.receive_batch(files[0]))
    await asyncio.wait_for(started.wait(), timeout=2)
    pending = [asyncio.create_task(server.receive_batch(file)) for file in files[1:]]
    await asyncio.sleep(0)
    assert not accepted
    assert all(file.file.tell() == 0 for file in files[1:])
    pending[-1].cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending[-1]
    assert files[-1].file.closed
    capacity.set()
    await asyncio.wait_for(asyncio.gather(first, *pending[:-1]), timeout=2)
    assert accepted == list(range(8))
    assert all(file.file.closed for file in files)


@pytest.mark.asyncio
async def test_bad_upload_closes_and_does_not_block_next_request():
    accepted = []

    async def enqueue(batch):
        accepted.append(batch['prompts'][0].item())

    server = RolloutServer(SimpleNamespace(add_queue=SimpleNamespace(remote=enqueue)), None)
    bad = UploadFile(file=io.BytesIO(b'not a torch file'), filename='bad.pt')
    with pytest.raises(HTTPException) as failure:
        await server.receive_batch(bad)
    assert failure.value.status_code == 400
    assert bad.file.closed
    good = upload(3)
    await asyncio.wait_for(server.receive_batch(good), timeout=2)
    assert accepted == [3]
    assert good.file.closed


@pytest.mark.asyncio
async def test_cancelled_enqueue_releases_admission_and_upload():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def enqueue(batch):
        started.set()
        await cancelled.wait()

    server = RolloutServer(SimpleNamespace(add_queue=SimpleNamespace(remote=enqueue)), None)
    first = upload(1)
    task = asyncio.create_task(server.receive_batch(first))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert first.file.closed
    cancelled.set()
    second = upload(2)
    await asyncio.wait_for(server.receive_batch(second), timeout=2)
    assert second.file.closed
