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
from __future__ import annotations

import asyncio
import copy
from collections import deque
from dataclasses import dataclass
from threading import Lock
from typing import TYPE_CHECKING, List, Dict

import aiohttp
import ray

if TYPE_CHECKING:
    import torch

from aura.base.log.loggers import Loggers
from aura.data_manager.streaming_config import set_option, streaming_enabled
from aura.controllers.utils.async_http import async_send_batch
from aura.controllers.utils.http_status import HTTP_OK_200
from aura.controllers.utils.sync_http import sync_send
from aura.controllers.utils.utils import DEFAULT_URL_METHOD
from aura.controllers.utils.utils import post_with_url, DEFAULT_RETRY_COUNT, DEFAULT_BACKOFF_FACTOR, MIN_BACKOFF_FACTOR


@dataclass
class _ExportTracker:
    iter_idx: int
    start_ts: float  # wall-clock
    expected: int  # how many shards
    seen: int = 0  # shards written so far


@ray.remote
class DispatchActor:
    def __init__(
        self,
        n_samples_per_prompt,
        validate_num_samples,
        global_batch_size,
        train_iters,
        data_loader,
        initialize_train_dataloader,
        consumed_train_samples,
        data_optimized,
        rollout_server_addr,
        resume_iteration=None,
        resume_state=None,
        tokenizer=None,
    ):
        self.logger = Loggers(__name__).get_logger()
        self.failed_groups = deque()

        self.rollout_unit_ready = False
        self.session = None
        self.send_lock = Lock()
        self.max_group_retries = DEFAULT_RETRY_COUNT

        self.current_training_iter = 1

        self.n_samples_per_prompt = n_samples_per_prompt
        # self.actor_config = actor_config
        self.global_batch_size = global_batch_size
        self.total_prompts_for_rollout_unit = 0
        self.total_prompts_for_training = self.global_batch_size * train_iters

        self.streaming = streaming_enabled(data_loader)
        if self.streaming:
            # Sampling belongs to rl_config, not MegatronConfig. Include the
            # actual runtime value in the reader's persisted semantic identity.
            reader_config = copy.copy(data_loader)
            set_option(reader_config, "n_samples_per_prompt", n_samples_per_prompt)
            self.train_data_iters, _, _ = initialize_train_dataloader(
                reader_config, validate_num_samples, consumed_train_samples, resume_step=resume_iteration,
                **({"resume_state": resume_state} if resume_state is not None else {}),
                **({"tokenizer": tokenizer} if tokenizer is not None else {}),
            )
            self.streaming_send_lock = asyncio.Lock()
        else:
            self.train_data_iters, _, _ = initialize_train_dataloader(
                data_loader, validate_num_samples, consumed_train_samples
            )
        self.data_optimized = data_optimized
        self.rollout_server_addr = rollout_server_addr

        self.data_iter_end = False
        self.streaming_error = None
        self.streaming_input_error = None
        self.train_iters = train_iters
        self._recovery_paused = False
        self._active_sends = 0
        self._prompt_cursor = None
        self._cursor_factory = lambda: initialize_train_dataloader(data_loader, validate_num_samples, consumed_train_samples)[0]
        self._cursor_config = (data_loader, validate_num_samples, consumed_train_samples)

    def enable_replay_cursor(self):
        if self._prompt_cursor is not None:
            return
        from aura.memory.replay.source import PromptCursor
        from aura.memory.replay.codec import digest
        from omegaconf import OmegaConf
        data, validate, consumed = self._cursor_config
        identity_config = OmegaConf.to_container(data, resolve=True) if OmegaConf.is_config(data) else vars(data)
        self._prompt_cursor = PromptCursor(self._cursor_factory,
            digest({'data': identity_config, 'validate': validate, 'initial_consumed': consumed}), self.train_data_iters)

    async def pause_replay_source(self):
        if self._prompt_cursor is None:
            raise RuntimeError('Explicit recovery cursor not enabled')
        self._recovery_paused = True
        while self._active_sends:
            await asyncio.sleep(0.01)
        if self.failed_groups:
            raise RuntimeError('Ambiguous failed generation requests cannot be checkpointed')
        return self._prompt_cursor.state()

    def restore_replay_cursor(self, state):
        if not self._recovery_paused or self._active_sends or self.failed_groups:
            raise RuntimeError('Prompt restore requires a paused empty dispatch')
        self._prompt_cursor.restore(state)
        self.train_data_iters = self._prompt_cursor.iterator
        self.data_iter_end = self._prompt_cursor.exhausted
        return self._prompt_cursor.state()

    def resume_replay_source(self):
        if not self._recovery_paused:
            raise RuntimeError('Dispatch was not paused')
        self._recovery_paused = False

    def data_iter_finished(self):
        return self.data_iter_end

    async def _unlock_rollout_unit_remote(
        self, retry: int = DEFAULT_RETRY_COUNT, backoff: float = DEFAULT_BACKOFF_FACTOR
    ):
        self.logger.info(">>> enable rollout unit remote")
        url = f"{DEFAULT_URL_METHOD}://{self.rollout_server_addr}/rollout/unlock"
        # post_with_url is sync; run in thread so we don't block the event loop
        return await asyncio.to_thread(post_with_url, url, retry, backoff)

    # Start the rollout unit to receive the request
    async def unlock_rollout_unit(
        self,
    ):
        return await self._unlock_rollout_unit_remote()

    async def _lock_rollout_unit_remote(
        self, retry: int = DEFAULT_RETRY_COUNT, backoff: float = DEFAULT_BACKOFF_FACTOR
    ):
        self.logger.info(">>> blocking rollout Unit remote")
        url = f"{DEFAULT_URL_METHOD}://{self.rollout_server_addr}/rollout/lock"
        return await asyncio.to_thread(post_with_url, url, retry, backoff)

    # Lock the rollout unit and do not accept requests
    async def lock_rollout_unit(self):
        return await self._lock_rollout_unit_remote()

    async def _shutdown_rollout_unit_remote(
        self, retry: int = DEFAULT_RETRY_COUNT, backoff: float = DEFAULT_BACKOFF_FACTOR
    ):
        self.logger.info(">>> shutdown rollout Unit remote")
        url = f"{DEFAULT_URL_METHOD}://{self.rollout_server_addr}/rollout/shutdown"
        return await asyncio.to_thread(post_with_url, url, retry, backoff)

    # stop rollout unit
    async def shutdown_rollout_unit(self):
        return await self._shutdown_rollout_unit_remote()

    async def _create_session(self):
        if self.session is None or self.session.closed:
            self.session = aiohttp.ClientSession()

    def _get_from_failed_groups(self):
        if self.streaming:
            return self.failed_groups.popleft()
        return self.failed_groups.pop()

    def _get_from_data_iters(self):
        if self.streaming and self.streaming_input_error:
            raise RuntimeError(self.streaming_input_error)
        batch = None
        try:
            batch = next(self._prompt_cursor if self._prompt_cursor is not None else self.train_data_iters)
            if self.streaming:
                batch["_streaming_delivery"] = {
                    "stream": self.train_data_iters.loader.dataset.source.source_id,
                    "sequence": self.train_data_iters.step,
                }
                for metadata in batch["_streaming_meta"]:
                    metadata["_delivery"] = batch["_streaming_delivery"]
        except StopIteration:
            self.logger.warning(">>> rollout data iter end")
            self.data_iter_end = True
            if self.streaming and self.train_data_iters.step < self.train_iters:
                self.streaming_input_error = (
                    f"Streaming input exhausted after {self.train_data_iters.step} batches; "
                    f"train_iters={self.train_iters} requires more complete batches"
                )
        except Exception as error:
            if self.streaming:
                self.data_iter_end = True
                # Preserve a terminal error for the trainer's existing polling
                # path; do not turn a failed remote refill into an endless wait.
                # Keep arbitrary source contents/credentials out of this RPC.
                self.streaming_input_error = (
                    f"Streaming source failed ({type(error).__name__}) while reading the next batch; "
                    "see the original dispatcher exception"
                )
            raise
        return batch

    def _get_batch_groups_remote(self, n_groups):
        groups: List[Dict[str, torch.Tensor]] = []
        for _ in range(n_groups):
            failed_num = len(self.failed_groups)
            if self.streaming and not failed_num:
                if self.train_data_iters.step >= self.train_iters:
                    self.data_iter_end = True
                    break
                if len(self.train_data_iters.pending_states) >= self.train_data_iters.max_pending_batches:
                    break  # Credit is replenished by commit, without advancing the cursor.
            batch = self._get_from_failed_groups() if failed_num > 0 else self._get_from_data_iters()
            if batch is None:
                break
            groups.append(batch)
        return groups

    async def _do_batch_groups_send_remote(self, groups):
        url = f"{DEFAULT_URL_METHOD}://{self.rollout_server_addr}/rollout/send_batch"
        if self.streaming:
            results = []
            for group in groups:
                result = await async_send_batch(group, url, session=self.session)
                results.append(result)
                if int((result or {}).get("status") or 0) != HTTP_OK_200:
                    results.extend([None] * (len(groups) - len(results)))
                    break
            return results
        tasks = [async_send_batch(g, url, session=self.session) for g in groups]
        return await asyncio.gather(*tasks, return_exceptions=False)

    def _stat_succeed(self, groups, results):
        success = []
        for g, res in zip(groups, results):
            # Send successfully - placed in the success queue
            status = int((res or {}).get("status") or 0)
            if status == HTTP_OK_200:
                success.append(g)
                continue
            # Failed items are placed back into the queue.
            self.failed_groups.append(g)
        return len(success)

    async def _send_batch_groups_remote(self, n_groups):
        groups = self._get_batch_groups_remote(n_groups)
        self.logger.info(f"|perf-stat|train| get batch groups: {len(groups)}")
        if len(groups) <= 0:
            return 0

        await self._create_session()
        try:
            results = await self._do_batch_groups_send_remote(groups)
        except Exception:
            self.failed_groups.extend(groups)
            if self.streaming:
                self.streaming_error = "Streaming rollout transport failed; unsent batches retained for retry"
            raise
        succeed = self._stat_succeed(groups, results)
        if self.streaming:
            if succeed != len(groups):
                self.streaming_error = "Streaming rollout delivery failed after HTTP retries; batches retained for retry"
            else:
                self.streaming_error = None
        self.logger.info(f"|perf-stat|train| send batch succeed: {succeed}, failed: {len(self.failed_groups)}")
        return succeed

    async def send_batch_groups(self, n_groups):
        if self._recovery_paused:
            raise RuntimeError('Generation is paused for a paired checkpoint')
        self._active_sends += 1
        try:
            if self.streaming:
                # Serialize cursor advancement and delivery, including HTTP retries.
                async with self.streaming_send_lock:
                    return await self._send_batch_groups_remote(n_groups)
            return await self._send_batch_groups_remote(n_groups)
        finally:
            self._active_sends -= 1

    def get_streaming_error(self):
        return self.streaming_input_error or self.streaming_error

    def commit_streaming_state(self, iteration):
        if self.streaming:
            self.train_data_iters.commit(iteration)

    def get_streaming_checkpoint_state(self, iteration):
        if self.streaming:
            return self.train_data_iters.checkpoint_state(iteration)

    def save_streaming_checkpoint(self, iteration, serialized_state=None):
        if self.streaming:
            self.train_data_iters.save_checkpoint(iteration, serialized_state=serialized_state)

    def check_stop_batch(self) -> bool:
        return self.total_prompts_for_rollout_unit >= self.total_prompts_for_training

    async def shutdown(self):
        await self.shutdown_rollout_unit()

    async def rollout_already_quit(self):
        self.logger.info(">>> judge rollout unit is already quit")
        url = f"{DEFAULT_URL_METHOD}://{self.rollout_server_addr}/rollout/is_quit"
        return await asyncio.to_thread(post_with_url, url, DEFAULT_RETRY_COUNT, DEFAULT_BACKOFF_FACTOR)

    def set_rollout_unit_ready(self):
        self.rollout_unit_ready = True

    def check_rollout_unit_ready(self):
        return self.rollout_unit_ready

    def init_done(self):
        pass

    def set_current_training_iter(self, iteration: int):
        self.current_training_iter = iteration

    async def _notify_weights_update_remote(self, weight_save_dir: str):
        self.logger.info(f"all shards for {weight_save_dir} are written, notifying rollout unit remote")
        tasks = []
        url = f"{DEFAULT_URL_METHOD}://{self.rollout_server_addr}/rollout/notify_weights_update"
        tasks.append(asyncio.to_thread(sync_send, weight_save_dir, url, DEFAULT_RETRY_COUNT, MIN_BACKOFF_FACTOR))
        results = await asyncio.gather(*tasks)
        if any(result is None for result in results):
            raise RuntimeError("Rollout weight notification failed after HTTP retries")

    async def notify_weights_update(self, weight_save_dir: str):
        await self._notify_weights_update_remote(weight_save_dir)
