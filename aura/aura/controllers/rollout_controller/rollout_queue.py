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
import threading
from collections import deque
from threading import Lock

import ray

from aura.base.log.loggers import Loggers
from aura.data_manager.streaming_config import validate_delivery_id


@ray.remote(concurrency_groups={"producer": 1})
class RolloutQueueActor:
    def __init__(self, max_queue_size=0):
        if not isinstance(max_queue_size, int) or max_queue_size < 0:
            raise ValueError("max_queue_size must be a nonnegative integer")
        self.logger = Loggers(__name__).get_logger()
        self.batch_queue = deque()
        self.queue_lock = Lock()
        self.max_queue_size = max_queue_size
        # Producers have a reserved concurrency group. Even when push RPCs fill
        # every producer slot, consumers/control RPCs can still run.
        self.producer_loop = None
        self.space_available = None
        self.delivery_stream = None
        self.delivery_sequence = None

        self.abort_queue = deque()
        self.abort_lock = Lock()

        self.running = False
        self._active_generations = 0
        self._recovery_paused = False
        self.weight_updating_status = {}
        self.shutdown_event = threading.Event()

    def add_abort_queue(self, request):
        with self.abort_lock:
            self.abort_queue.append(request)
        self.logger.info(f"add request to abort queue, queue size: {len(self.abort_queue)}")

    def pop_abort_queue(self):
        with self.abort_lock:
            request = self.abort_queue.popleft()
            self.logger.info(f"pop request from abort queue, queue size: {len(self.abort_queue)}")
            return request

    def _wake_producer(self):
        if self.producer_loop is not None:
            self.producer_loop.call_soon_threadsafe(self.space_available.set)

    @ray.method(concurrency_group="producer")
    async def add_queue(self, batch, delivery_id=None):
        if self.producer_loop is None:
            self.producer_loop = asyncio.get_running_loop()
            self.space_available = asyncio.Event()
        if delivery_id is not None:
            validate_delivery_id(delivery_id)
        while True:
            with self.queue_lock:
                if self.shutdown_event.is_set():
                    raise RuntimeError("Rollout queue is shut down")
                if self._recovery_paused:
                    raise RuntimeError("Late prompt arrived after recovery generation barrier")
                if delivery_id is not None and self.delivery_stream is not None:
                    if delivery_id["stream"] != self.delivery_stream:
                        raise ValueError("Rollout queue belongs to a different streaming source")
                    if delivery_id["sequence"] <= self.delivery_sequence:
                        return False  # Timed-out HTTP acknowledgement, already accepted.
                    if delivery_id["sequence"] != self.delivery_sequence + 1:
                        raise ValueError("Streaming delivery sequence contains a gap")
                if not self.max_queue_size or len(self.batch_queue) < self.max_queue_size:
                    self.batch_queue.append(batch)
                    if delivery_id is not None:
                        self.delivery_stream = delivery_id["stream"]
                        self.delivery_sequence = delivery_id["sequence"]
                    return True
                # Clear under the queue lock; pop/shutdown cannot lose a wakeup.
                self.space_available.clear()
            await self.space_available.wait()

    async def pop_queue(self):
        with self.queue_lock:
            batch = self.batch_queue.popleft()
        self._wake_producer()
        return batch

    def begin_generation(self):
        with self.queue_lock:
            if self._recovery_paused:
                return False
            self._active_generations += 1
            return True

    def end_generation(self):
        with self.queue_lock:
            if self._active_generations != 1:
                raise RuntimeError('Unbalanced generation completion')
            self._active_generations = 0

    def quiesce_replay(self):
        with self.queue_lock:
            if self.batch_queue or self._active_generations:
                return False
            self._recovery_paused = True
            return True

    def resume_replay(self):
        with self.queue_lock:
            if not self._recovery_paused or self.batch_queue or self._active_generations:
                raise RuntimeError('Rollout barrier is not quiescent')
            self._recovery_paused = False

    def queue_size(self):
        with self.queue_lock:
            return len(self.batch_queue)

    def set_block(self):
        self.running = False

    def set_running(self):
        self.running = True

    def is_running(self):
        return self.running

    async def shutdown(self):
        with self.queue_lock:
            self.shutdown_event.set()
        self._wake_producer()

    def is_shutdown(self):
        return self.shutdown_event.is_set()

    def init_done(self):
        pass


def get_rollout_queue_actor():
    return ray.get_actor("rollout_queue", namespace="controller_raygroup")
