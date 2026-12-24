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
import io
import json
import ctypes
import gc
import os
import shutil
import threading
import time
from pathlib import Path

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
import requests
import torch
from fastapi import FastAPI

from aura.base.log.loggers import Loggers
from aura.base.utils.globals import ROLLOUT_WEIGHTS_PREFIX
from aura.data_manager.streaming_config import option, streaming_enabled, streaming_options
from aura.base.utils.http_server import start_server
from aura.controllers.train_controller.dispatch_actor import DispatchActor
from aura.controllers.train_controller.train_server import TrainServer
from aura.controllers.train_controller.train_weight_updater import WeightUpdateActor
from aura.controllers.utils.controller_config import ControllerConfig
from aura.controllers.utils.http_status import HTTP_OK_200
from aura.controllers.utils.utils import (
    create_actor,
    kill_actor,
    DEFAULT_SLEEP_TIME,
    MAX_CPUS,
    MAX_TIMEOUT,
    DEFAULT_URL_METHOD,
    TRAIN_CONTROLLER_NAMESPACE,
)

logger = Loggers(__name__).get_logger()


class TrainController:
    def __init__(
        self,
        global_batch_size,
        n_samples_per_prompt,
        validate_num_samples,
        init_num_group_batches,
        max_queue_size,
        train_iters,
        weight_save_dir,
        delta,
        data_loader,
        actor_worker,
        initialize_rollout_dataloader,
        consumed_train_samples,
        data_optimized,
        resume_iteration=None,
        local_weight_export=False,
        inference_export_options=None,
    ) -> None:
        self.dispatch_actor = None
        self.train_server = None
        self.weight_update_actor = None

        self.actor_worker = actor_worker
        self.local_weight_export = local_weight_export
        self.inference_export_options = inference_export_options or {}
        self.timing_training_unit = []
        self.initialization_timeout = MAX_TIMEOUT

        self.global_batch_size = global_batch_size
        self.n_samples_per_prompt = n_samples_per_prompt
        self.validate_num_samples = validate_num_samples
        self.init_num_group_batches = init_num_group_batches

        self.max_queue_size = max_queue_size
        self.train_iters = train_iters
        self.weight_save_dir = weight_save_dir
        self.delta = delta
        self.data_loader = data_loader
        self.initialize_rollout_dataloader = initialize_rollout_dataloader
        self.consumed_train_samples = consumed_train_samples
        self.data_optimized = data_optimized
        self.resume_iteration = resume_iteration
        self.replay_demand_mode = False
        self.replay_queue_timeout = 120.0
        self._replay_credit_pending = False

        controller_config = ControllerConfig()
        self.train_server_addr = controller_config.train_server_addr
        self.rollout_server_addr = controller_config.rollout_server_addr

    def pre_initialize(self):
        self.initialize_dispatch()
        self.initialize_train_server()
        self.initialize_weight_updater()
        # Dispatch now owns its tokenizer. Return freed initialization and
        # serialization buffers from this CPU coordinator's allocator arenas.
        gc.collect()
        if os.name == "posix":
            trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
            if trim is not None:
                trim.argtypes = [ctypes.c_size_t]
                trim.restype = ctypes.c_int
                trim(0)

    def initialize_rollout(self, resume_parameter_version=0):
        self.clean_train_updated_weights()
        if resume_parameter_version:
            self.update_rollout_weights(resume_parameter_version)
            self.restore_rollout_weights(resume_parameter_version)
        if not self.replay_demand_mode:
            self.send_initial_batch_groups_to_rollout()
        self.unlock_rollout_unit()

    def restore_rollout_weights(self, parameter_version):
        response = requests.post(
            f"{DEFAULT_URL_METHOD}://{self.rollout_server_addr}/rollout/restore_weights",
            json={"parameter_version": parameter_version}, timeout=self.initialization_timeout,
        )
        response.raise_for_status()
        restored_version = response.json().get("parameter_version")
        if type(restored_version) is not int or restored_version != parameter_version:
            raise RuntimeError("Inference did not confirm the restored parameter version")

    def enable_replay_demand(self, timeout):
        """Issue one generation credit only when the mixer needs an online batch."""
        self.replay_demand_mode = True
        self.replay_queue_timeout = timeout
        self.train_server.replay_demand_mode = True
        self._replay_credit_pending = False

    def request_online_batch(self):
        """One credit includes both generation in progress and the ready batch.

        Use only the data manager's controller copy. Keep the credit on failure:
        retrying an ambiguous send could duplicate generation.
        """
        if getattr(self, '_recovery_paused', False):
            raise RuntimeError('Source is paused for a paired checkpoint')
        if not self.replay_demand_mode or self._replay_credit_pending:
            return False
        self._replay_credit_pending = True
        sent = ray.get(self.dispatch_actor.send_batch_groups.remote(1), timeout=self.replay_queue_timeout)
        if sent != 1:
            raise RuntimeError("Online prompt source exhausted while replay needed a complete batch")
        ray.get(self.dispatch_actor.unlock_rollout_unit.remote(), timeout=self.replay_queue_timeout)
        return True

    def wait_for_online_batch(self):
        deadline = time.monotonic() + self.replay_queue_timeout
        url = f"{DEFAULT_URL_METHOD}://{self.train_server_addr}/train/wait_batch_ready"
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Timed out waiting for replay's requested online batch")
            wait = min(remaining, 30.0)
            response = requests.post(url, params={"timeout": wait}, timeout=(5, wait + 5))
            response.raise_for_status()
            if response.json().get("is_ready", False):
                return

    def update_rollout_weights(self, iteration: int):
        logger.info(f">>> start to export weights, iteration={iteration}...")
        start_time = time.time()
        weights_path = self._create_weight_dir(iteration)
        export_ref = None
        if self.local_weight_export:
            # The caller already owns the verl worker group. Register completion
            # tracking first, then retain its original dispatch/collect/retry RPC.
            # Ray handles carry method signatures that can import tensor backends;
            # none of the model worker handles need to enter the tracking actor.
            should_export = ray.get(self.weight_update_actor.begin_weights_update.remote(
                str(weights_path), iteration, len(self.actor_worker._workers)
            ))
            if should_export:
                self.actor_worker.prepare_infer_params_to_cpu(str(weights_path), **self.inference_export_options)
        else:
            export_ref = self.weight_update_actor.update_weights_to_file.remote(
                weight_save_dir=str(weights_path), iteration=iteration
            )
        while not ray.get(self.weight_update_actor.update_weights_finished.remote()):
            if export_ref is not None:
                completed, _ = ray.wait([export_ref], timeout=0)
                if completed:
                    # A worker failure may prevent all shard callbacks. Do not
                    # poll forever while the export RPC has already failed.
                    ray.get(completed)
            time.sleep(DEFAULT_SLEEP_TIME)
        if export_ref is not None:
            ray.get(export_ref)
        logger.info(f">>> finish export weights, iteration={iteration}, cost: {time.time() - start_time}")

    def enable_replay_recovery(self):
        if not self.replay_demand_mode:
            raise RuntimeError('Recovery requires demand-driven generation')
        ray.get(self.dispatch_actor.enable_replay_cursor.remote(), timeout=self.replay_queue_timeout)
        self._recovery_paused = False

    def confirm_replay_inference(self, path, version):
        response = requests.post(f'{DEFAULT_URL_METHOD}://{self.rollout_server_addr}/rollout/replay/recovery_status',
                                 timeout=self.replay_queue_timeout)
        response.raise_for_status()
        expected = {'path': path, 'policy_version': version, 'loaded_before_ready': True}
        if response.json() != {'receipt': expected}:
            raise RuntimeError('Inference did not restore the selected paired checkpoint before ready')

    def _replay_queue_rpc(self, operation, payload=None):
        response = requests.post(f'{DEFAULT_URL_METHOD}://{self.train_server_addr}/train/replay/{operation}',
                                 json=payload, timeout=self.replay_queue_timeout)
        response.raise_for_status()
        return response.json()

    def quiesce_replay_source(self):
        self._recovery_paused = True
        cursor = ray.get(self.dispatch_actor.pause_replay_source.remote(), timeout=self.replay_queue_timeout)
        if self._replay_credit_pending:
            self.wait_for_online_batch()
        queue = ray.get_actor('rollout_queue', namespace=TRAIN_CONTROLLER_NAMESPACE)
        deadline = time.monotonic() + self.replay_queue_timeout
        while not ray.get(queue.quiesce_replay.remote(), timeout=self.replay_queue_timeout):
            if time.monotonic() >= deadline:
                raise TimeoutError('Rollout executor did not reach the real generation barrier')
            time.sleep(0.01)
        frozen = self._replay_queue_rpc('freeze')
        if len(frozen['batches']) != int(self._replay_credit_pending):
            raise RuntimeError('Generation credit and ready FIFO disagree')
        return cursor, frozen['batches'], frozen['metrics']

    def restore_replay_source(self, cursor, batches, metrics):
        current, existing, _ = self.quiesce_replay_source()
        if existing or current['produced_batches']:
            raise RuntimeError('Restore requires fresh isolated producer/queue workers')
        restored = ray.get(self.dispatch_actor.restore_replay_cursor.remote(cursor), timeout=self.replay_queue_timeout)
        if restored != cursor:
            raise RuntimeError('Producer cursor restore receipt mismatch')
        receipt = self._replay_queue_rpc('restore', {'batches': batches, 'metrics': metrics})
        if receipt != {'batches': [{'replay_refs': b['replay_refs']} for b in batches], 'metrics': metrics}:
            raise RuntimeError('TrainQueue restore receipt mismatch')
        self._replay_credit_pending = bool(batches)

    def resume_replay_source(self):
        if not self._recovery_paused:
            raise RuntimeError('Source is not paused')
        queue = ray.get_actor('rollout_queue', namespace=TRAIN_CONTROLLER_NAMESPACE)
        self._replay_queue_rpc('resume')
        ray.get(queue.resume_replay.remote(), timeout=self.replay_queue_timeout)
        ray.get(self.dispatch_actor.resume_replay_source.remote(), timeout=self.replay_queue_timeout)
        self._recovery_paused = False

    def _get_old_iter_dirs(self):
        ckpt_dir = Path(self.weight_save_dir)
        # checkpoint filenames look like <ckpt_dir>/iter_<N>/
        all_iters = sorted(
            int(iter_path.name.split('_')[-1]) for iter_path in ckpt_dir.glob("iter_*") if iter_path.is_dir()
        )
        return ckpt_dir, all_iters

    def _clean_old_iters_than_delta(self, ckpt_dir, all_iters):
        # Remove the iters older than delta
        if len(all_iters) > self.delta:
            for iter_idx in range(len(all_iters) - self.delta):
                old = str(all_iters[iter_idx])
                old_path = ckpt_dir / f"iter_{old.zfill(7)}"
                try:
                    if os.path.exists(old_path):
                        shutil.rmtree(old_path)
                except OSError as e:
                    logger.warning(f"Failed to delete {old_path}: {e}")

    def _create_weight_dir(self, iteration: int) -> Path:
        ckpt_dir, all_iters = self._get_old_iter_dirs()
        self._clean_old_iters_than_delta(ckpt_dir, all_iters)
        return ckpt_dir / f"iter_{str(iteration).zfill(7)}"

    def clean_weight_files(self, iteration: int = 1):
        ckpt_dir, all_iters = self._get_old_iter_dirs()
        to_delete = [iter_idx for iter_idx in all_iters if iter_idx >= iteration]
        for old in to_delete:
            old = str(old)
            old_path = ckpt_dir / f"iter_{old.zfill(7)}"
            shutil.rmtree(old_path)

    def initialize_dispatch(self):
        actor_kwargs = {}
        if streaming_enabled(self.data_loader):
            iteration = self.resume_iteration if self.resume_iteration is not None else self.actor_worker.get_iteration()
            actor_kwargs["resume_iteration"] = iteration
            tokenizer_path = option(self.data_loader, "tokenizer_name_or_path")
            if tokenizer_path:
                from transformers import AutoTokenizer
                from aura.data_manager.cpu_tokenizer import CpuTokenizer

                tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False)
                snapshot = CpuTokenizer.from_tokenizer(tokenizer)
                if snapshot is not None:
                    actor_kwargs["tokenizer"] = snapshot
            if iteration:
                directory = option(streaming_options(self.data_loader), "checkpoint_dir")
                if not directory:
                    raise ValueError("Streaming resume requires data_loader.checkpoint_dir")
                path = Path(directory) / f"step_{iteration}.pt"
                # Dispatcher has hard affinity to this node. Native PyTorch
                # checkpoint I/O stays in the trainer that already owns PyTorch.
                actor_kwargs["resume_state"] = torch.load(path, map_location="cpu", weights_only=False)
        self.dispatch_actor = create_actor(
            name="dispatch",
            cls=DispatchActor,
            namespace=TRAIN_CONTROLLER_NAMESPACE,
            options={
                "num_cpus": MAX_CPUS,
                'scheduling_strategy': NodeAffinitySchedulingStrategy(
                    node_id=ray.get_runtime_context().node_id, soft=False
                ),  # Compulsory strong affinity
                # Streaming dispatch only reads/collates CPU data and sends it
                # over HTTP. Keep accelerator initialization in model workers.
                **({'runtime_env': {'env_vars': {'TORCH_DEVICE_BACKEND_AUTOLOAD': '0', 'USE_TORCH': '0'}}}
                   if streaming_enabled(self.data_loader) else {}),
            },
            actor_args=(
                self.n_samples_per_prompt,
                self.validate_num_samples,
                self.global_batch_size,
                self.train_iters,
                self.data_loader,
                self.initialize_rollout_dataloader,
                self.consumed_train_samples,
                self.data_optimized,
                self.rollout_server_addr,
            ),
            actor_kwargs=actor_kwargs,
        )
        ray.get(self.dispatch_actor.init_done.remote())
        logger.info(">>> dispatch actor create success")

    def initialize_weight_updater(self):
        self.weight_update_actor = create_actor(
            name="weight_updater",
            cls=WeightUpdateActor,
            namespace=TRAIN_CONTROLLER_NAMESPACE,
            options={"num_cpus": MAX_CPUS},
            actor_args=(self.dispatch_actor, None if self.local_weight_export else self.actor_worker),
        )
        ray.get(self.weight_update_actor.init_done.remote())
        logger.info(">>> weight update actor create success")

    def wait_for_rollout_unit_ready(self):
        init_time = time.time()
        logger.info("wait for all rollout units ready ...")
        while not ray.get(self.dispatch_actor.check_rollout_unit_ready.remote()):
            time.sleep(DEFAULT_SLEEP_TIME)
            if time.time() - init_time > self.initialization_timeout:
                raise TimeoutError("rollout unit did not signal its availability within timeout.")
        logger.info("all rollout units are ready!")

    def data_iter_complete(self):
        return ray.get(self.dispatch_actor.data_iter_finished.remote())

    def initialize_train_server(self):
        logger.info(">>> initializing train server")
        parts = self.train_server_addr.split(":")

        self.train_server = TrainServer(
            max_queue_size=self.max_queue_size,
            global_batch_size=self.global_batch_size,
            n_samples_per_prompt=self.n_samples_per_prompt,
            **({"streaming": True} if streaming_enabled(self.data_loader) else {}),
        )

        app = FastAPI()
        app.include_router(self.train_server.router)

        # Create a new thread to run the server
        threading.Thread(target=start_server, args=('Train Server', app, parts[0], parts[1])).start()
        logger.info(">>> train server start success")

    def send_initial_batch_groups_to_rollout(self):
        self.dispatch_actor.send_batch_groups.remote(self.init_num_group_batches)

    # If you need single unit controls from the driver:
    def unlock_rollout_unit(self):
        self.dispatch_actor.unlock_rollout_unit.remote()

    def training_batch_queue_ready(self):
        url = f"{DEFAULT_URL_METHOD}://{self.train_server_addr}/train/is_batch_ready"
        response = requests.post(url)
        if response.status_code != HTTP_OK_200:
            return False
        data = response.json()
        return data.get("is_ready", False)

    def get_next_training_batch(self, last_iteration: bool = False):
        if self.replay_demand_mode:
            self.request_online_batch()
            self.wait_for_online_batch()
        logger.info("waiting next training batch ...")
        while not self.replay_demand_mode and not self.training_batch_queue_ready():
            if streaming_enabled(self.data_loader):
                error = ray.get(self.dispatch_actor.get_streaming_error.remote())
                if error:
                    raise RuntimeError(error)
            time.sleep(DEFAULT_SLEEP_TIME)

        logger.info(">>> start to get a mini batch ....")
        start_time = time.time()
        url = f"{DEFAULT_URL_METHOD}://{self.train_server_addr}/train/get_minibatch"
        try:
            response = (requests.get(url, stream=True, timeout=self.replay_queue_timeout)
                        if self.replay_demand_mode else requests.get(url, stream=True))
            response.raise_for_status()

            metric = {}
            metadata_json = response.headers.get('X-Metrics-Metadata')
            if metadata_json:
                metric = json.loads(metadata_json)

            file_data_bytes = response.content
            file_buffer = io.BytesIO(file_data_bytes)
            file_buffer.seek(0)
            outputs = torch.load(file_buffer, map_location="cpu")
        except Exception as e:
            logger.warning(f">>> get mini batch failed: {e}")
            if self.replay_demand_mode:
                raise
            return None, None
        if self.replay_demand_mode:
            self._replay_credit_pending = False
        logger.warning(f">>> get mini batch succeed, cost {time.time() - start_time:.2f} s")
        # A batch of data has been retrieved. The queue is idle. Unconditionally unlock the rollout unit.
        if not last_iteration and not self.replay_demand_mode:
            self.unlock_rollout_unit()
        return outputs, metric

    def finish_training_iteration(self, iteration: int):
        if streaming_enabled(self.data_loader):
            ray.get(self.dispatch_actor.commit_streaming_state.remote(iteration))
            # A refill triggered by queue consumption may have run before this
            # acknowledgement returned dispatch credit (especially capacity=1).
            self.dispatch_actor.send_batch_groups.remote(1)
        self.timing_training_unit.append(time.time())
        self.dispatch_actor.set_current_training_iter.remote(iteration + 1)

    def save_streaming_checkpoint(self, iteration: int):
        if streaming_enabled(self.data_loader):
            state = ray.get(self.dispatch_actor.get_streaming_checkpoint_state.remote(iteration))
            buffer = io.BytesIO()
            torch.save(state, buffer)
            ray.get(self.dispatch_actor.save_streaming_checkpoint.remote(iteration, buffer.getvalue()))

    def wait_for_rollout_quit(self):
        while True:
            data = ray.get(self.dispatch_actor.rollout_already_quit.remote())
            status = data.get("Status")
            if status == "true":
                return
            time.sleep(DEFAULT_SLEEP_TIME)

    def finish_training(self):
        if self.weight_update_actor is not None:
            ray.get(self.weight_update_actor.wait_for_pending_exports.remote())
        ray.get(self.dispatch_actor.shutdown.remote())
        self.wait_for_rollout_quit()
        logger.info("stop rollout succeed")

        # 停止dispatch actor
        kill_actor(self.dispatch_actor)
        logger.info("stop dispatch actor succeed")
        # weight update actor
        kill_actor(self.weight_update_actor)
        logger.info("stop weight update actor succeed")

    def clean_train_updated_weights(self) -> None:
        # The default trainer checkpoint directory is nested under weight_save_dir.
        # Only remove generated export directories, never arbitrary descendants.
        if os.path.islink(self.weight_save_dir):
            return
        roots = ((self.weight_save_dir, "iter_"),
                 (os.path.join(self.weight_save_dir, ROLLOUT_WEIGHTS_PREFIX.lstrip("/")), "weights_"))
        for root, prefix in roots:
            if os.path.islink(root) or not os.path.isdir(root):
                continue
            with os.scandir(root) as entries:
                for entry in entries:
                    suffix = entry.name.removeprefix(prefix)
                    if (entry.name.startswith(prefix) and suffix.isascii() and suffix.isdecimal()
                            and entry.is_dir(follow_symlinks=False)):
                        shutil.rmtree(entry.path)
