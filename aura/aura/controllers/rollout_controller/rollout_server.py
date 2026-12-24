#!/usr/bin/env python3
# coding=utf-8
# -------------------------------------------------------------------------
# This file is part of the AgentSDK project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# AgentSDK is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------
import asyncio
import io
import time

import torch
from fastapi import Request, UploadFile, File, HTTPException, APIRouter

from aura.base.log.loggers import Loggers
from aura.controllers.utils.http_status import HTTP_ERROR_400
from aura.controllers.utils.array_batch import MAGIC, decode_array_batch

logger = Loggers(__name__).get_logger()


class RolloutServer:
    def __init__(self, rollout_queue, rollout_weight_manager, rollout_worker=None):
        self.running = False
        self.rollout_queue = rollout_queue
        self.rollout_weight_manager = rollout_weight_manager
        self.rollout_worker = rollout_worker
        self.is_shutdown = False
        self.already_quit = False
        self._closing = False
        self._weight_updates = set()
        self.recovery_receipt = None
        # Keep a single decoded upload awaiting queue admission. Without this,
        # concurrent requests can retain unbounded tensor batches outside an
        # otherwise bounded RolloutQueueActor.
        self.receive_lock = asyncio.Lock()

        self.logger = Loggers(__name__).get_logger()

        self.router = APIRouter(prefix="/rollout", tags=["Rollout Control"])
        self.router.post("/unlock")(self.unlock)
        self.router.post("/lock")(self.lock)
        self.router.post("/send_batch")(self.receive_batch)
        self.router.post("/notify_weights_update")(self.handle_weights_update)
        self.router.post("/restore_weights")(self.restore_weights)
        self.router.post("/shutdown")(self.shutdown)
        self.router.post("/is_quit")(self.is_quit)
        self.router.post('/replay/recovery_status')(self.replay_recovery_status)

    async def replay_recovery_status(self):
        return {'receipt': self.recovery_receipt}

    async def unlock(self):
        self.running = True
        await self.rollout_queue.set_running.remote()
        return {"Status": "Running"}

    async def lock(self):
        self.running = False
        await self.rollout_queue.set_block.remote()
        return {"Status": "Blocked"}

    async def receive_batch(self, file: UploadFile = File(...)):
        try:
            async with self.receive_lock:
                self.logger.info("receive batch from trainer...")
                start_time = time.time()
                with io.BytesIO(await file.read()) as buf:
                    try:
                        if buf.getbuffer()[:len(MAGIC)] == MAGIC:
                            batch = decode_array_batch(buf.getvalue())
                        else:
                            batch = torch.load(buf, map_location="cpu", weights_only=False)
                    except Exception as e:
                        self.logger.error(f"batch decode error: {e}")
                        raise HTTPException(status_code=HTTP_ERROR_400, detail=f"Invalid batch file: {e}")

                delivery_id = batch.pop("_streaming_delivery", None) if isinstance(batch, dict) else None
                if delivery_id is None:
                    await self.rollout_queue.add_queue.remote(batch)
                else:
                    await self.rollout_queue.add_queue.remote(batch, delivery_id=delivery_id)
                self.logger.info(f"receive batch end, cost: {time.time() - start_time:.2f} s")
                return {"Status": "ok"}
        finally:
            # Also release the spooled file when parsing fails or a client is
            # cancelled while waiting for either the lock or the queue.
            await file.close()

    async def handle_weights_update(self, request: Request):
        data = await request.body()
        path = data.decode("utf-8")
        if self._closing:
            raise HTTPException(status_code=503, detail="Rollout is finishing weight exports")

        completed = {task for task in self._weight_updates if task.done()}
        for task in completed:
            task.result()
        self._weight_updates.difference_update(completed)

        self.logger.info(f"start update weights from {path}")
        task = asyncio.ensure_future(self.rollout_weight_manager.sync_weights_update.remote(path))
        self._weight_updates.add(task)
        # A successful HTTP response now means publication completed. Keep the
        # task alive if the HTTP caller disconnects so shutdown can still drain it.
        await asyncio.shield(task)
        self._weight_updates.discard(task)
        return {"received": path}

    async def restore_weights(self, request: Request):
        if self._closing or self.running:
            raise HTTPException(status_code=409, detail="Restore weights before starting rollout")
        if self.rollout_worker is None:
            raise HTTPException(status_code=503, detail="Rollout worker is unavailable")
        body = await request.json()
        version = body.get("parameter_version") if isinstance(body, dict) else None
        if type(version) is not int or version < 1:
            raise HTTPException(status_code=400, detail="parameter_version must be a positive integer")
        restored = await self.rollout_worker.restore_weights.remote(version)
        if type(restored) is not int or restored != version:
            raise RuntimeError("Inference did not confirm the restored parameter version")
        return {"parameter_version": restored}

    async def shutdown(self):
        self._closing = True
        # Accepted exports must publish before finish_rollout kills their actor.
        # A disconnected shutdown caller must not cancel those background jobs.
        await asyncio.gather(*(asyncio.shield(task) for task in self._weight_updates))
        self._weight_updates.clear()
        await self.rollout_queue.shutdown.remote()
        self.is_shutdown = True
        logger.info("Rollout Server shutdown")
        return {"Status": "ok"}

    async def is_quit(self):
        return {"Status": "true" if self.already_quit else "false"}
