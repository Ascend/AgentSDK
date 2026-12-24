#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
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
#
import time
import ray

from aura.base.log.loggers import Loggers
from aura.controllers.rollout_controller.rollout_queue import get_rollout_queue_actor
from aura.controllers.utils.utils import MIN_SLEEP_TIME

logger = Loggers(__name__).get_logger()


class OneStepOffRolloutExecutor:
    def __init__(
        self, controller, rollout_worker, train_iters, padding_dict_to_tensor_dict, put_prompts_experience, **kwargs
    ):
        self.controller = controller
        self.rollout_worker = rollout_worker
        self.queue_actor = get_rollout_queue_actor()
        self.train_iters = train_iters
        self.padding_dict_to_tensor_dict = padding_dict_to_tensor_dict
        self.put_prompts_experience = put_prompts_experience

        self.data_optimized = kwargs["data_optimized"]
        self.dataset_additional_keys = kwargs["dataset_additional_keys"] + ["response_mask"]
        self.n_samples_per_prompt = kwargs["n_samples_per_prompt"]
        self.hybrid_batch_num = kwargs["hybrid_batch_num"]
        self.sleep_time = MIN_SLEEP_TIME

        ray.get(self.rollout_worker.init_weight_manager.remote(self.controller.get_weight_manager()))

    def get_batch_dict(self, batch):
        # Native Parquet and current indexed loaders supply unexpanded prompts.
        # Grouped streams and legacy pre-expanded inputs only carry input_ids.
        if self.data_optimized and "prompts" not in batch and all(
            key in batch for key in ("input_ids", "prompt_id", "mini_batch_id")
        ):
            from aura.data_manager.streaming_train_loader import prepare_streaming_rollout_batch
            batch_dict, indexes, _ = prepare_streaming_rollout_batch(
                batch, self.dataset_additional_keys, self.padding_dict_to_tensor_dict,
            )
            return batch_dict, indexes
        if self.data_optimized:
            from aura.trainer.rollout.rollout_dataset import optimized_preprocess_input
            from aura.trainer.rollout.rollout_dataset import optimized_put_prompt_experience

            mini_batches, prompt_ids = optimized_preprocess_input(batch)
            batch_dict, indexes = optimized_put_prompt_experience(
                mini_batches, prompt_ids, self.padding_dict_to_tensor_dict,
                n_samples_per_prompt=self.n_samples_per_prompt,
                dataset_additional_keys=self.dataset_additional_keys,
            )
        else:
            batch_dict, indexes = self.put_prompts_experience(
                batch, self.n_samples_per_prompt, self.dataset_additional_keys
            )
        return batch_dict, indexes

    @staticmethod
    def merge_batch_list(batches):
        from aura.trainer.rollout.rollout_dataset import merge_rollout_batches
        return merge_rollout_batches(batches)

    def fit(self):
        iteration = 0
        logger.info(f"start grpo rollout loop, iteration: {iteration}/{self.train_iters} ...")

        init_wait_times = 100
        while iteration < self.train_iters and not ray.get(self.queue_actor.is_shutdown.remote()):
            queue_size = ray.get(self.queue_actor.queue_size.remote())
            is_running = ray.get(self.queue_actor.is_running.remote())
            if queue_size <= 0 or not is_running:
                time.sleep(self.sleep_time)
                continue

            # waiting until the train server to send two batch complete
            if queue_size < self.hybrid_batch_num and init_wait_times > 0:
                time.sleep(self.sleep_time)
                init_wait_times = init_wait_times - 1
                continue

            # Get data from queue
            start_time = time.time()
            actual_batch_num = min(self.hybrid_batch_num, queue_size)
            # Total number of hybrid batches cannot exceed the number of iterations
            if iteration + actual_batch_num > self.train_iters:
                actual_batch_num = self.train_iters - iteration

            logger.info(
                f"available rollout queue size: {queue_size}, "
                f"hybrid_batch_num: {self.hybrid_batch_num}, "
                f"actual_batch_num: {actual_batch_num}"
            )

            if not ray.get(self.queue_actor.begin_generation.remote()):
                time.sleep(self.sleep_time)
                continue
            batch_list = [ray.get(self.queue_actor.pop_queue.remote()) for _ in range(actual_batch_num)]
            batch = self.merge_batch_list(batch_list)

            logger.info(f"|perf-stat|rollout| rollout got {actual_batch_num} batch ... ")
            # Put the data into data_manager
            batch_dict, indexes = self.get_batch_dict(batch)
            logger.info("finish putting prompts experience...")
            if "_streaming_meta" in batch:
                from aura.data_manager.streaming_train_loader import expand_streaming_metadata
                metadata = expand_streaming_metadata(batch, indexes, self.n_samples_per_prompt, self.data_optimized)
                ray.get(self.rollout_worker.data_manager_put_experience.remote(
                    batch_dict=batch_dict, index=indexes, streaming_metadata=metadata,
                ))
            else:
                ray.get(self.rollout_worker.data_manager_put_experience.remote(batch_dict=batch_dict, index=indexes))

            # Extract data from data_manager for inference
            logger.info(f'rollout_worker start, actual_batch_num={actual_batch_num}, tasks={len(indexes)} ...')
            ray.get(self.rollout_worker.generate_sequences.remote(actual_batch_num))
            # Never mark a failed/uncertain generation as drained.
            ray.get(self.queue_actor.end_generation.remote())

            iteration += actual_batch_num
            logger.info(
                f"|perf-stat|rollout| ===rollout iteration for {actual_batch_num} batches: "
                f"{iteration}/{self.train_iters}, timing/rollout : {time.time() - start_time:.4f}==="
            )

        self.controller.finish_rollout()
        logger.info("one step off rollout process succeed!")
