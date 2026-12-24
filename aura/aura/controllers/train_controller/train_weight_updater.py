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

import time
from dataclasses import dataclass

import ray

from aura.base.log.loggers import Loggers
from aura.controllers.utils.utils import MAX_TIMEOUT


@dataclass
class _ExportTracker:
    iteration: int
    start_ts: float  # wall-clock
    expected: int  # how many shards
    seen: int = 0  # shards written so far


@ray.remote
class WeightUpdateActor:
    def __init__(self, dispatch_actor, actor_worker=None):
        self.logger = Loggers(__name__).get_logger()

        self.dispatch_actor = dispatch_actor
        self.actor_worker = actor_worker
        if self.actor_worker is None:
            self.actor_handlers = []
        elif hasattr(self.actor_worker, 'actor_handlers'):
            self.actor_handlers = self.actor_worker.actor_handlers
        else:
            self.actor_handlers = self.actor_worker._workers

        self.current_training_iter: int | None = 1
        self._exports: dict[str, _ExportTracker] = {}
        self.weight_export_events: list[dict] = []
        self.export_durations: list[float] = []
        self.finish_delays: list[int] = []

        self.update_finished = False
        self._notification_refs = []
        # A second save can overwrite shards while rollout is aggregating them.
        self._published_dirs: set[str] = set()

    def begin_weights_update(self, weight_save_dir: str, iteration: int, expected_shards: int) -> bool:
        """Register shard callbacks and report whether the caller should save."""
        if type(expected_shards) is not int or expected_shards < 1:
            raise ValueError("expected_shards must be a positive integer")
        if weight_save_dir in self._exports:
            raise ValueError("Weight export is already in progress")
        if weight_save_dir in self._published_dirs:
            self.logger.warning(
                f">>> weights for iteration {iteration} already saved at {weight_save_dir}, "
                "skip re-saving to avoid overwriting published shards"
            )
            self.update_finished = True
            return False
        if self._notification_refs:
            completed, pending = ray.wait(
                self._notification_refs, num_returns=len(self._notification_refs), timeout=0
            )
            ray.get(completed)
            self._notification_refs = pending
        self.current_training_iter = iteration
        self.update_finished = False
        self._exports[weight_save_dir] = _ExportTracker(
            iteration=iteration, start_ts=time.time(), expected=expected_shards
        )
        self.logger.info(f">>> updating weights with weights dir: {weight_save_dir} iteration: {iteration}")
        self.logger.info(f"actor handlers: {expected_shards}")
        return True

    def _update_weights_async(self, weight_save_dir: str, iteration: int):
        """Legacy worker interface; verl submits from its framework-loaded caller."""
        if not self.begin_weights_update(weight_save_dir, iteration, len(self.actor_handlers)):
            return
        if hasattr(self.actor_worker, 'actor_handlers'):
            refs = [h.prepare_infer_params_to_cpu.remote(weight_save_dir) for h in self.actor_worker.actor_handlers]
            for ref in refs:
                ray.get(ref)
        else:
            self.actor_worker.prepare_infer_params_to_cpu(weight_save_dir)
        self.logger.info(
            f">>> finished updating weights, expected weight count: {self._exports[weight_save_dir].expected}"
        )

    def weight_saved(self, weight_save_dir: str):
        tracker = self._exports.get(weight_save_dir)
        if tracker is None:
            return
        tracker.seen += 1
        if tracker.seen >= tracker.expected:
            self.update_finished = True
            self._finalise_export(weight_save_dir, tracker.start_ts, tracker.iteration)

    def _update_metrics(self, weight_save_dir, start_ts, iteration):
        end_ts = time.time()
        duration = end_ts - start_ts
        self.export_durations.append(duration)

        # delay wrt training iter
        finish_delay = max(0, int(self.current_training_iter) - int(iteration))
        self.finish_delays.append(finish_delay)

        # event log
        self.weight_export_events.append(
            {
                "weight_save_dir": weight_save_dir,
                "start": start_ts,
                "end": end_ts,
                "duration": duration,
                "status": "ok",
                "iteration": iteration,
                "finish_delay_iters": finish_delay,
            }
        )

        self.logger.info(f"updating weights events: {self.weight_export_events}")

        # cleanup
        self._exports.pop(weight_save_dir, None)

    def _finalise_export(self, weight_save_dir, start_ts, iteration):
        self._published_dirs.add(weight_save_dir)
        # Notify generation units
        self._notification_refs.append(
            self.dispatch_actor.notify_weights_update.remote(weight_save_dir)
        )
        self._update_metrics(weight_save_dir, start_ts, iteration)

    def wait_for_pending_exports(self):
        """Ensure every completed shard notification reached rollout before shutdown."""
        if self._exports:
            raise RuntimeError("Cannot finish while model shards are still being saved")
        ray.get(self._notification_refs, timeout=MAX_TIMEOUT)
        self._notification_refs.clear()

    def update_weights_to_file(self, weight_save_dir: str, iteration: int):
        self._update_weights_async(weight_save_dir=weight_save_dir, iteration=iteration)

    def update_weights_finished(self):
        if self.update_finished:
            ray.get(self._notification_refs, timeout=MAX_TIMEOUT)
            self._notification_refs.clear()
            self.update_finished = False
            return True
        return False

    def init_done(self):
        pass
