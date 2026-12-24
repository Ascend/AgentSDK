#!/usr/bin/env python3
# coding=utf-8

# -------------------------------------------------------------------------
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# -------------------------------------------------------------------------


import asyncio
import gc
import json
import math
import os
import time
from collections import defaultdict

import numpy as np
import ray
import torch
from transformers import AutoTokenizer

from aura.base.log.loggers import Loggers
from aura.base.misc.misc import app_stats
from aura.base.utils.globals import ROLLOUT_WEIGHTS_PREFIX
from aura.controllers.rollout_controller.rollout_queue import get_rollout_queue_actor
from aura.controllers.utils.utils import DEFAULT_SLEEP_TIME
from aura.data_manager.data_manager import DataManager
from aura.data_manager.field_mapper import FieldMapper
from aura.runner.agent_router import AgentRouter
from aura.runner.infer_adapter.async_server import AsyncServerManager, AsyncServerProxyManager
from aura.trainer.rollout.trajectory_validation import PromptTooLongError, validate_trajectory_batch
from aura.base.exceptions.exceptions import RolloutShutdownException
from aura.base.analysis.data_analysis import json_save_data

logger = Loggers(__name__).get_logger()

UNAVAILABLE_WEIGHT_VERSION = -1
# Sleep interval used when polling for new weights under backpressure.
BACKPRESSURE_SLEEP_S = 0.5


def get_least_common_multiple(num_1: int, num_2: int):
    return abs(num_1 * num_2) // math.gcd(num_1, num_2)


def generate_dummy_trajectory(prompt_id):
    trajectory = {
        "prompt_tokens": torch.tensor([0]),
        "response_tokens": torch.tensor([0]),
        "response_masks": torch.tensor([1]),
        "trajectory_reward": 0.0,
        "idx": 0,
        "prompt_id": str(prompt_id),
        "chat_completions": [{"role": "system", "content": "0"}],
        "trajectory": {
            "task": {},
            "data_id": "000000000000000000000000000000000",
            "training_id": "20251218230427",
            "epoch_id": 0,
            "iteration_id": 0,
            "sample_id": 1,
            "trajectory_id": "000000000000000000000000000000000-20251218230427-0-0-1-0",
        },
        "metrics": {
            "steps": 1,
            "reward_time": None,
            "env_time": 0.0,
            "llm_time": 0.0,
            "total_time": 0.0,
            "toolcall_reward": 0.0,
            "res_reward": 0.0,
            "env_step_times": [0.0],
            "llm_step_times": [0.0],
        },
    }
    return trajectory


def parse_messages(prompt, model_name="qwen"):
    import re

    # Match Qwen ChatML format
    if "qwen" in model_name:
        pattern = r"<\|im_start\|>(.*?)\n(.*?)<\|im_end\|>"
    elif "deepseek" in model_name:
        pattern = r"<｜(.*?)｜>(.*?)(?=<｜|$)"
    else:
        raise NotImplementedError(f"{model_name} is not supported!")
    matches = re.findall(pattern, prompt, re.DOTALL)

    # Extract roles and content
    extracted_messages = []
    for role, content in matches:
        extracted_messages.append({"role": role.strip().lower(), "content": content.strip()})

    return extracted_messages


def _stat_rollout_metrics(rollout_cost, resharding_to_infer, metrics):
    rollout_metrics = {"rollout_cost": rollout_cost, "resharding_to_infer": resharding_to_infer}
    for k, value in metrics.items():
        if "res_reward" in k or "toolcall_reward" in k:
            actual_key = k.split("/")[1]
            rollout_metrics[f"{actual_key}"] = value
    return rollout_metrics


def clean_traj_groups(traj_groups, all_prompt_ids, trajectories):
    for traj in trajectories:
        try:
            traj_groups[traj['prompt_id']].remove(traj)
            all_prompt_ids.discard(int(traj['prompt_id']))
        except ValueError:
            pass


def get_all_prompt_ids(agent_tasks):
    all_prompt_ids = {task.prompt_id for task in agent_tasks}
    return all_prompt_ids


def _synchronize_and_collect():
    # A separated rollout worker only calls a remote inference service. Cache
    # cleanup must not create a local NPU context in that CPU-only process.
    npu = getattr(torch, "npu", None)
    initialized = npu is not None and npu.is_initialized()
    if initialized:
        npu.empty_cache()
    gc.collect()
    if initialized:
        npu.synchronize()


def pad_dataproto_to_divisor(tensor_batch: dict, size_divisor: int):
    current_len = len(tensor_batch["input_ids"])
    if current_len % size_divisor != 0:
        remaining_pad = size_divisor - current_len % size_divisor
        for key in tensor_batch:
            if isinstance(tensor_batch[key], list):
                tensor_batch[key] = tensor_batch[key] + tensor_batch[key][:remaining_pad]
            else:
                if key == "token_level_scores":
                    size = tensor_batch[key][0].size()[0]
                    pad_tensor = torch.zeros(remaining_pad, size)
                else:
                    pad_tensor = tensor_batch[key][:remaining_pad]
                tensor_batch[key] = torch.concat([tensor_batch[key], pad_tensor], dim=0)
    return tensor_batch


@ray.remote
class RolloutWorker:
    def __init__(
        self,
        generate_config,
        train_backend,
        weight_save_dir,
        trajectory_timeout,
        hybrid_batch_num,
        use_on_policy,
        wait_available_weight_timeout,
        n_parallel_agents=8,
        actor_rollout_dispatch_size=0,
        use_stepwise_advantage=False,
        validate_n_samples=1,
        traj_output_path=None,
        tokenizer_name_or_path=None,
        dataset_additional_keys=None,
        global_batch_size=None,
        worker_group=None,
        remove_padding_tensor_dict_to_dict=None,
        remove_padding_and_split_to_list=None,
        service_mode="train",
        agent_service=None,
        infer_service=None,
        llm_tokenizer_path=None,
        replay_config=None,
    ):
        # ------------------------------------------------
        import signal
        import threading

        # backup original signal handler
        _original_signal = signal.signal

        def _noop_signal(*args, **kwargs):
            if threading.current_thread() is not threading.main_thread():
                return
            return _original_signal(*args, **kwargs)

        signal.signal = _noop_signal
        # ------------------------------------------------

        # veRL defaults to None; MindSpeed-RL provides an explicit configuration.
        self.generate_config = generate_config
        self._replay_config = None
        self._replay_actor = None
        if replay_config is not None:
            if train_backend != "verl" or service_mode != "infer" or use_stepwise_advantage:
                raise ValueError("Replay P2 supports one-step verl trajectory-level GRPO only")
            from aura.memory.replay.config import ReplayConfig
            from aura.memory.replay.runtime import connect_actor
            import uuid
            self._replay_config = ReplayConfig.from_mapping(replay_config)
            self._replay_actor = connect_actor(self._replay_config)
            self._replay_producer_id = uuid.uuid4().hex
        self._replay_generation_version = None

        self.weight_save_dir = weight_save_dir
        self.actor_rollout_dispatch_size = actor_rollout_dispatch_size
        self.tokenizer_name_or_path = tokenizer_name_or_path
        self.validate_n_samples = validate_n_samples
        self.traj_output_path = traj_output_path
        logger.info(
            f"traj_output_path={self.traj_output_path}, "
            f"tokenizer_name_or_path={tokenizer_name_or_path}, "
            f"llm_tokenizer_path={llm_tokenizer_path}"
        )

        self.use_stepwise_advantage = use_stepwise_advantage

        self.parallel_state = None
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name_or_path)
        self.llm_tokenizer = None
        if llm_tokenizer_path is not None:
            self.llm_tokenizer = AutoTokenizer.from_pretrained(llm_tokenizer_path)
        self.iteration = 0
        self.group_count = 0
        self._trajectory_tasks = set()
        self.dataset_additional_keys = dataset_additional_keys
        self.global_batch_size = global_batch_size

        self.service_mode = service_mode
        self.train_backend = train_backend
        self.data_manager = DataManager(train_backend, service_mode)

        self.remove_padding_tensor_dict_to_dict = remove_padding_tensor_dict_to_dict
        self.remove_padding_and_split_to_list = remove_padding_and_split_to_list  # Provided by MindSpeed-RL, but not by veRL.
        self.n_samples_per_prompt = n_parallel_agents

        logger.info(f"in rollout worker, n_samples_per_prompt={self.n_samples_per_prompt}")

        # one step off weight update state
        self.rollout_weight_manager = None
        self.current_weights_version = 0

        self.agent_service = agent_service
        self.infer_service = infer_service

        # Timestamp for performance data file naming
        self.perf_timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        os.environ["TOKENIZERS_PARALLELISM"] = "true"

        self.worker_group = worker_group
        self.rollout_engine = None

        self.trajectory_timeout = trajectory_timeout
        self.retry_limit = 3
        self.prompt_ids: dict[str, int] = {}
        self.prompt_count: dict[str, int] = {}
        self.hybrid_batch_num = hybrid_batch_num
        self.use_on_policy = use_on_policy
        if self.use_on_policy and self.hybrid_batch_num > 1:
            raise AssertionError(
                f"Configuration error: hybrid_batch_num={self.hybrid_batch_num} "
                f"must be 1 when use_on_policy={self.use_on_policy}."
            )
        self.wait_timeout = wait_available_weight_timeout
        self.samples_since_last_weight = 0
        self.staleness_samples = 0
        self.max_required_samples = 0
        self.sample_queue = None
        self.rollout_weight_version = 0
        self.terminate_trajectories = 0

        logger.info(f"trajectory_timeout: {self.trajectory_timeout}")

    async def wait_init_finished(self, is_proxy_mode=True):
        if is_proxy_mode:
            # Training and inference separated deployment mode, controller managed via ray cluster co-deployment
            self.rollout_engine = AsyncServerProxyManager(
                config=self.generate_config,
                tokenizer_name_or_path=self.tokenizer_name_or_path,
                worker_group=self.worker_group,
                infer_service=self.infer_service,
            )
            await self.rollout_engine.init()
            return
        # 1. Training and inference separated deployment mode, controller deployed separately; 2. Training and inference on same card mode
        self.rollout_engine = AsyncServerManager(
            config=self.generate_config,
            tokenizer_name_or_path=self.tokenizer_name_or_path,
            worker_group=self.worker_group,
        )

    def init_data_manager(self, data_manager):
        return self.data_manager.sync_init_data_manager(data_manager)

    def data_manager_put_experience(self, batch_dict, index, streaming_metadata=None):
        self.streaming_metadata = streaming_metadata or {}
        deliveries = [meta.get("_delivery") for meta in self.streaming_metadata.values()]
        self.streaming_delivery = (deliveries[0] if deliveries
                                   and all(delivery == deliveries[0] for delivery in deliveries) else None)
        return self.data_manager.put_experience(batch_dict, index)

    def init_weight_manager(self, rollout_weight_manager):
        self.rollout_weight_manager = rollout_weight_manager
        logger.info("init rollout_weight_manager")

    def is_hybrid_mode(self):
        if self.rollout_weight_manager is not None:
            return False
        return True

    async def first_gen_update_model_weights(self, actual_batch_num=1):
        resume_iteration = int(os.getenv("RESUME_ITERATION", '-1'))  # Iteration ID restored from the checkpoint.
        if resume_iteration > 0:
            if self.train_backend == "verl":
                credit = actual_batch_num
                if self.current_weights_version < resume_iteration:
                    if getattr(self, "streaming_metadata", None):
                        await self.restore_weights(resume_iteration)
                    else:
                        # Legacy launchers pass only RESUME_ITERATION. Direct checkpoint
                        # loads already recorded this credit before rollout became ready.
                        self.current_weights_version = resume_iteration
                        credit += resume_iteration
                ray.get(self.rollout_weight_manager.update_max_version.remote(add_version_num=credit))
            else:
                # For a nonzero MindSpeed-RL resume iteration, update both weights and version.
                logger.info(f"=== update model weights from msrl resume iteration {resume_iteration} ===")
                await self.update_model_weights()
        else:
            # On a fresh start, update only the maximum version, not the weights.
            ray.get(self.rollout_weight_manager.update_max_version.remote(add_version_num=actual_batch_num))

    async def restore_weights(self, parameter_version):
        if type(parameter_version) is not int or parameter_version < 1:
            raise ValueError("parameter_version must be a positive integer")
        published = await self.rollout_weight_manager.get_weights_version.remote()
        if published != parameter_version:
            raise ValueError("Restored actor weights have not been published at the requested version")
        if self.rollout_engine.get_weight_offloaded():
            await self.rollout_engine.wake_up()
        cache_cleared = await self._load_weights_fully_async(parameter_version)
        if cache_cleared is False:
            raise RuntimeError("Restored inference weights require clearing the previous prefix cache")
        self._restored_weights_ready = True
        return self.current_weights_version

    async def record_restored_inference_version(self, parameter_version):
        """Record the checkpoint loaded by the rollout service before dispatch starts."""
        if self.rollout_engine.get_weight_offloaded():
            await self.rollout_engine.wake_up()
        await self.rollout_weight_manager.update_max_version.remote(add_version_num=parameter_version)
        self.current_weights_version = self.rollout_weight_version = parameter_version
        self._restored_weights_ready = True

    async def _do_update_model_weights(self, actual_batch_num=1):
        start_time = time.time()
        if getattr(self, "_restored_weights_ready", False):
            await self.first_gen_update_model_weights(actual_batch_num)
            self._restored_weights_ready = False
        elif self.service_mode == "train" or self.rollout_engine.get_weight_offloaded():
            logger.info("=== hybrid train mode or one step off mode first generation, wake up weights ===")
            await self.rollout_engine.wake_up()
            if not self.is_hybrid_mode():
                await self.first_gen_update_model_weights(actual_batch_num)
        else:
            logger.info("=== update model weights from train ===")
            await self.update_model_weights(actual_batch_num)
        cost_time = time.time() - start_time
        logger.info(
            f"==== infer update weights done, e2e cost: {cost_time}, "
            f"current version: {self.current_weights_version} ==="
        )
        return cost_time

    async def _do_update_model_weights_fully_async(self, actual_batch_num=1):
        start_time = time.time()
        service_mode = self.service_mode
        offloaded = self.rollout_engine.get_weight_offloaded()
        if getattr(self, "_restored_weights_ready", False):
            await self.first_gen_update_model_weights(actual_batch_num)
            self._restored_weights_ready = False
        elif service_mode == "train" or offloaded:
            await self.rollout_engine.wake_up()
            if not self.is_hybrid_mode():
                await self.first_gen_update_model_weights(actual_batch_num)
        else:
            await self.update_model_weights_fully_async(actual_batch_num)
        cost_time = time.time() - start_time
        logger.info(
            f"==== fully_async weight update done, e2e cost: {cost_time}, "
            f"current version: {self.current_weights_version} ==="
        )
        return cost_time

    async def _do_offload_model_weights(self):
        if self.service_mode == "train":
            logger.info("=== hybrid train mode, offload weights ===")
            await self.rollout_engine.sleep()

    def get_data_for_generation(self):
        experience_consumer_stage = 'actor_rollout'
        # These columns filter MindSpeed's training TransferDock only. In
        # separated training, InferDataManager returns the complete queued batch,
        # including Parquet metadata, sample_uid and tensor-column bookkeeping.
        experience_columns = ['prompts', 'prompt_length']
        if self.dataset_additional_keys is not None:
            experience_columns.extend(self.dataset_additional_keys)
        experience_count = self.actor_rollout_dispatch_size

        start_time_defined = False
        start_time = time.time()
        tasks = []
        indexes = []
        while self.data_manager.all_consumed(experience_consumer_stage) > 0:
            batch_data, index = self.data_manager.get_data(
                experience_consumer_stage, experience_columns, experience_count
            )
            if not index:
                continue

            # remove pad
            batch_data = self.remove_padding_tensor_dict_to_dict(batch_data)
            if not start_time_defined:
                start_time = time.time()
                start_time_defined = True
            model_name = self.tokenizer.name_or_path.lower()
            # TODO: Parse the data with an LLM.
            tokenizer_handle = self.tokenizer
            if self.llm_tokenizer is not None:
                tokenizer_handle = self.llm_tokenizer
            from aura.trainer.train_adapter.verl.data.batch_adapter import generation_fields
            additional_keys_dict = generation_fields(
                batch_data, self.dataset_additional_keys, tokenizer_handle, parse_messages
            )

            for i in range(len(index)):
                task = {"id": index[i]}
                for key in additional_keys_dict.keys():
                    task[key] = additional_keys_dict[key][i]
                tasks.append(task)
            indexes.extend(index)

        for task in tasks:
            metadata = getattr(self, "streaming_metadata", {}).get(task["id"])
            if metadata:
                task.update({key: value for key, value in metadata.items() if key != "_delivery"})
                continue
            if "sample_uid" in task:
                # Identical source rows remain distinct prompts; N trajectories share the source-row identity.
                identity = task["sample_uid"]
                if identity not in self.prompt_ids:
                    self.prompt_ids[identity] = len(self.prompt_ids)
                task["prompt_id"] = self.prompt_ids[identity]
                continue
            question = task["question"]
            self.prompt_count[question] = self.prompt_count.get(question, 0) + 1
            if question not in self.prompt_ids.keys():
                self.prompt_ids[question] = len(self.prompt_ids)
            else:
                # If there are duplicate question data, additional processing is needed
                if self.prompt_count[question] > self.n_samples_per_prompt:
                    tmp_idx = (self.prompt_count[question] - 1) // self.n_samples_per_prompt
                    question = question + str(tmp_idx)
                    if question not in self.prompt_ids.keys():
                        self.prompt_ids[question] = len(self.prompt_ids)
            task["prompt_id"] = self.prompt_ids[question]

        logger.info(f"generate_sequences with experience consumer stage: {experience_consumer_stage}")
        return tasks, indexes, start_time

    async def get_agents(self, tasks):
        from aura.runner.agent_engine_wrapper.base_engine_wrapper import AgentTask

        agent_tasks = [
            AgentTask(
                task_id=str(task["id"]),
                sample_id=task["id"] % self.n_samples_per_prompt,
                iteration=self.iteration,
                agent_name=self.agent_service,
                problem=task["question"],
                ground_truth=task["ground_truth"] if "ground_truth" in task else "",
                prompt_id=task["prompt_id"],
                content=task["content"] if "content" in task else "",  # Required for dtn_code scenario
                extra_args={
                    key: value
                    for key, value in task.items()
                    if key not in ["id", "question", "ground_truth", "prompt_id", "content"]
                },
            )
            for task in tasks
        ]
        agent_router = await AgentRouter.create()
        return agent_tasks, agent_router

    async def early_termination_requests(self, task, agent_router):
        logger.warning(f">>> long trajectory, early termination: {task}")
        await agent_router.cancel_request(task)
        self.terminate_trajectories += 1
        rollout_queue_actor = get_rollout_queue_actor()
        rollout_queue_actor.add_abort_queue.remote(task)

    async def stream_generate_trajectories(
        self, agent_tasks, agent_router, mode="Text", concurrency=64, with_task_ids=False,
    ):
        """Return completed task results in real-time streaming mode"""
        semaphore = asyncio.Semaphore(concurrency)

        async def worker_with_retry(task):
            retry_count = 0
            while retry_count < self.retry_limit:
                try:
                    async with semaphore:
                        task_result = await asyncio.wait_for(
                            agent_router.generate_trajectory(
                                task=task, mode=mode, addresses=self.rollout_engine.server_addresses
                            ),
                            timeout=self.trajectory_timeout,
                        )
                    return task_result
                except asyncio.TimeoutError:
                    logger.warning(
                        f"generate trajectory timeout, task id: {task.task_id}, prompt id: {task.prompt_id} "
                        f"after {self.trajectory_timeout}s, early termination."
                    )
                    await self.early_termination_requests(task, agent_router)
                    return None
                except Exception as exp:
                    if isinstance(exp, PromptTooLongError) or isinstance(getattr(exp, "cause", None), PromptTooLongError):
                        raise
                    retry_count += 1
                    logger.warning(
                        f"generate trajectory failed task: {task.task_id} prompt_id: {task.prompt_id}, "
                        f"retrying ({retry_count}/{self.retry_limit}), exp: {exp}"
                    )
            raise Exception(f"generate_agent_trajectory Task failed after {self.retry_limit} retries.")

        async def run_task(task):
            result = await worker_with_retry(task)
            if result is None and mode == "Token":
                raise ValueError("Missing trajectory in a trajectory-level GRPO batch")
            return (task.task_id, result) if with_task_ids else result

        futures = [asyncio.create_task(run_task(task)) for task in agent_tasks]
        try:
            for future in asyncio.as_completed(futures):
                try:
                    yield await future
                except Exception as e:
                    if with_task_ids:
                        raise RuntimeError("Streaming rollout task failed; source batch was not committed") from e
                    logger.error(f"Task failed: {e}")
                    if mode == "Token":
                        raise RuntimeError("Rollout group failed; refusing partial or dummy GRPO training") from e
        finally:
            for future in futures:
                if not future.done():
                    future.cancel()
            await asyncio.gather(*futures, return_exceptions=True)

    def hybrid_mode_metrics_handle(self, metrics, start_time, end_time):
        if not self.is_hybrid_mode():
            return
        for k, value in metrics.items():
            if "res_reward" in k or "toolcall_reward" in k:
                self.data_manager.update_metrics(k, value=[float(value)], cumulate=True)
        self.data_manager.update_metrics(
            "timing/rollout", value=[round(end_time, 4), round(start_time, 4)], cumulate=True
        )

    def reset_trajectory_reward(self, trajectories):
        scores = torch.tensor([trajectory.reward for trajectory in trajectories], dtype=torch.float64)
        scores = scores.reshape(-1, self.n_samples_per_prompt)
        scores = (scores - scores.mean(dim=-1, keepdim=True)) / (scores.std(dim=-1, keepdim=True) + 1e-6)
        scores = scores.reshape(-1)
        for i, trajectory in zip(range(len(trajectories)), trajectories):
            trajectory.reward = scores[i]
        print("-----reset trajectory_reward finish-----")

    def stepwise_normalization(self, trajectories):
        if self.use_stepwise_advantage:
            # record original trajectory reward before normalization
            traj_reward_list = []
            for traj in trajectories:
                traj_reward_list.append(traj.reward)
            max_traj_reward = max(traj_reward_list)
            min_traj_reward = min(traj_reward_list)
            mean_traj_reward = sum(traj_reward_list) / len(traj_reward_list)
            self.data_manager.update_metrics("traj_reward/max", value=[float(max_traj_reward)], cumulate=True)
            self.data_manager.update_metrics("traj_reward/min", value=[float(min_traj_reward)], cumulate=True)
            self.data_manager.update_metrics("traj_reward/mean", value=[float(mean_traj_reward)], cumulate=True)

            # normalization
            self.reset_trajectory_reward(trajectories)

    def stepwise_pad_datapro(self, final_gen_batch_output):
        if self.use_stepwise_advantage:
            # need to be set
            final_gen_batch_output = pad_dataproto_to_divisor(final_gen_batch_output, self.global_batch_size)
            indexes = [i for i in range(len(final_gen_batch_output["input_ids"]))]
            if self.is_hybrid_mode():
                self.data_manager.reset_experience_len(len(indexes))

    def add_output_for_verl(self, final_gen_batch_output, responses, outputs):
        if self.remove_padding_and_split_to_list is not None:
            return
        outputs["responses"] = responses  # veRL: equal-length tensors.
        outputs["input_ids"] = final_gen_batch_output['input_ids']  # veRL: padded to equal lengths.
        outputs["prompt_ids"] = final_gen_batch_output['prompt_ids']
        outputs["position_ids"] = final_gen_batch_output["position_ids"]
        outputs["attention_mask"] = final_gen_batch_output["attention_mask"]
        outputs["prompts"] = final_gen_batch_output["prompts"]
        outputs["prompt_length"] = final_gen_batch_output["prompt_length"]
        outputs["rm_scores"] = final_gen_batch_output["token_level_scores"]
        outputs["token_level_rewards"] = final_gen_batch_output["token_level_scores"]
        outputs["position_ids"] = final_gen_batch_output["position_ids"]
        outputs["response_mask"] = final_gen_batch_output["traj_mask"]
        if "rollout_log_probs" in final_gen_batch_output:
            outputs["rollout_log_probs"] = final_gen_batch_output["rollout_log_probs"]

    def add_output_for_msrl(self, responses, input_ids, outputs):
        if self.remove_padding_and_split_to_list is None:
            return
        responses_length = [torch.tensor([len(response)]) for response in responses]
        outputs["responses"] = responses  # MindSpeed-RL: variable-length lists for all subsequent response turns.
        outputs["input_ids"] = input_ids  # MindSpeed-RL: unpadded initial prompt and all subsequent responses.
        outputs["response_length"] = responses_length

    def handle_full_batch_trajectories(self, indexes, start_time, resharding_to_infer, trajectories):
        if not self.use_stepwise_advantage:
            validate_trajectory_batch(
                trajectories, self.n_samples_per_prompt, self.global_batch_size * self.n_samples_per_prompt
            )
        ## 3. 保存数据
        from aura.base.analysis.data_analysis import json_save_data

        json_save_data(trajectories, "trajectories_before_sort", self.iteration)

        from aura.trainer.rollout.trajectory_validation import trajectory_sort_key
        trajectories.sort(key=trajectory_sort_key)

        self.stepwise_normalization(trajectories)

        final_gen_batch_output, metrics = self._transform_agent_trajectories(trajectories)
        responses = final_gen_batch_output['responses']
        input_ids = final_gen_batch_output['input_ids']

        if not self.use_stepwise_advantage and self.remove_padding_and_split_to_list is not None:
            pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id else self.tokenizer.eos_token_id
            responses = self.remove_padding_and_split_to_list(responses, pad_token_id, pad_token_id)

        outputs = {
            "prompt_length": final_gen_batch_output['prompt_length'],
            "rm_scores": final_gen_batch_output["token_level_scores"],
            "token_level_rewards": final_gen_batch_output["token_level_scores"],
            "response_mask": final_gen_batch_output['traj_mask'],  # Tool outputs are masked out.
        }
        self.add_output_for_verl(final_gen_batch_output, responses, outputs)
        self.add_output_for_msrl(responses, input_ids, outputs)

        if getattr(self, "streaming_delivery", None) is not None:
            outputs["_streaming_delivery"] = self.streaming_delivery
        if self._replay_config is not None:
            if self._replay_generation_version != self.current_weights_version:
                raise RuntimeError("Weights changed during replay generation; refusing ambiguous behavior policy")
            from aura.memory.replay.runtime import persist_trajectories
            batch_id = f"{self._replay_producer_id}:{self.iteration}"
            outputs["replay_refs"] = persist_trajectories(
                trajectories, self._replay_config, self._replay_actor,
                batch_id, self._replay_generation_version)

        logger.info(f"outputs keys: {list(outputs.keys())}")

        self.write_file(trajectories, prefix="trajectories")
        self.write_file(outputs, prefix="outputs")
        self.iteration += 1
        end_time = time.time()

        self.stepwise_pad_datapro(final_gen_batch_output)

        rollout_cost = end_time - start_time
        rollout_metrics = _stat_rollout_metrics(rollout_cost, resharding_to_infer, metrics)
        # In asynchronous separation mode, send outputs and rollout metrics through put_data.
        self.data_manager.put_data(outputs, indexes, rollout_metrics)
        # In shared-device mode, write rollout metrics directly back to td.
        self.hybrid_mode_metrics_handle(metrics, start_time, end_time)

        logger.info(f'|perf-stat|rollout| rollout worker put_data iteration-{self.iteration} to train')
        logger.info(
            f"|perf-stat|rollout| ===rollout iteration: {self.iteration}, "
            f"timing/rollout : {time.time() - start_time:.4f}==="
        )
        app_stats.print(self.iteration)

    def trajectories_collect_done(self, trajectories, concurrency, done_batch_count, actual_batch_num):
        if not self.use_stepwise_advantage:
            return len(trajectories) == concurrency
        if len(trajectories) < concurrency:
            if (done_batch_count + 1) == actual_batch_num:
                if len(trajectories) + self.terminate_trajectories >= concurrency:
                    return True
            return False
        return True

    def get_train_batch_traj(self, traj_groups, concurrency: int, n_sample: int = 8):
        if not self.use_stepwise_advantage:
            if concurrency <= 0 or n_sample <= 0 or concurrency % n_sample:
                raise ValueError("Trajectory batch size must be a positive multiple of GRPO group size")
            if any(len(group) > n_sample for group in traj_groups.values()):
                raise ValueError("Too many trajectories for one GRPO prompt_id")
        trajectories = [traj for group in traj_groups.values() if len(group) == n_sample for traj in group][
            :concurrency
        ]
        logger.info(
            f"|perf-stat|rollout| ====finish trajectories: {len(trajectories)}/{concurrency}, "
            f"terminate trajectories: {self.terminate_trajectories}"
        )
        return trajectories

    def multi_batches_final_handle(
        self, traj_groups, all_prompt_ids, concurrency, indexes, start_time, resharding_to_infer
    ):
        if not all_prompt_ids:
            logger.info("prompt id is empty, go to next iteration")
            return
        if not self.use_stepwise_advantage:
            raise ValueError(
                f"Incomplete GRPO rollout groups {sorted(map(str, all_prompt_ids))}; "
                "refusing dummy padding or silent sample loss"
            )
        logger.info(f"maybe early terminated, traj_groups: {len(traj_groups)}, all_prompt_ids: {len(all_prompt_ids)}")
        trajectories = self.get_train_batch_traj(traj_groups, concurrency, self.n_samples_per_prompt)
        clean_traj_groups(traj_groups, all_prompt_ids, trajectories)
        if not trajectories:
            # No available trajectories, skip to next iteration
            logger.warning("skip empty trajectories, go to next iteration")
            return
        # Insufficient concurrency data, need to pad with dummy data, otherwise training will hang if it can't collect a complete td data
        if len(trajectories) < concurrency:
            for prompt_id in all_prompt_ids:
                for _ in range(self.n_samples_per_prompt):
                    traj = generate_dummy_trajectory(prompt_id)
                    trajectories.append(traj)
                if len(trajectories) == concurrency:
                    break
        logger.info(
            f"|perf-stat|rollout| ====finish trajectories: {len(trajectories)}/{concurrency}, "
            f"terminate trajectories: {self.terminate_trajectories}"
        )
        self.handle_full_batch_trajectories(indexes, start_time, resharding_to_infer, trajectories)

    async def multi_batches_generate_sequences(
        self, agent_tasks, agent_router, indexes, start_time, resharding_to_infer, actual_batch_num
    ):
        logger.info(
            f'|perf-stat|rollout| generate_sequences iteration: {self.iteration} begin, '
            f'tasks: {len(agent_tasks)}, actual_batch_num: {actual_batch_num}'
        )
        concurrency = int(len(agent_tasks) / actual_batch_num)
        mode = "Step" if self.use_stepwise_advantage else "Token"
        result_stream = self.stream_generate_trajectories(agent_tasks, agent_router, mode=mode, concurrency=concurrency)
        traj_groups = defaultdict(list)
        all_prompt_ids = get_all_prompt_ids(agent_tasks)
        done_batch_count = 0
        async for trajectory in result_stream:
            if trajectory is None:
                continue
            prompt_id = trajectory['prompt_id']
            traj_groups[prompt_id].append(trajectory)
            logger.info(f"prompt_id: {prompt_id}, group len: {len(traj_groups[prompt_id])}")
            # Process immediately whenever concurrency results are collected
            trajectories = self.get_train_batch_traj(traj_groups, concurrency, self.n_samples_per_prompt)
            if not self.trajectories_collect_done(trajectories, concurrency, done_batch_count, actual_batch_num):
                continue
            # Clear groups and enter next batch collection
            clean_traj_groups(traj_groups, all_prompt_ids, trajectories)
            self.handle_full_batch_trajectories(indexes, start_time, resharding_to_infer, trajectories)
            done_batch_count += 1
            if done_batch_count < actual_batch_num:
                logger.info(f'|perf-stat|rollout| generate_sequences iteration: {self.iteration} begin')
                # Update start time for next batch
                start_time = time.time()

        # Loop may exit early due to truncation, need to process data one final time
        self.multi_batches_final_handle(
            traj_groups, all_prompt_ids, concurrency, indexes, start_time, resharding_to_infer
        )

    async def streaming_batches_generate_sequences(
        self, agent_tasks, agent_router, indexes, start_time, resharding_to_infer, actual_batch_num,
    ):
        from aura.data_manager.streaming_rollout import OrderedRolloutBatches

        collector = OrderedRolloutBatches({index: self.streaming_metadata[index] for index in indexes})
        if len(collector.batches) != actual_batch_num:
            raise ValueError("Streaming rollout source batch count does not match actual_batch_num")
        mode = "Step" if self.use_stepwise_advantage else "Token"
        result_stream = self.stream_generate_trajectories(
            agent_tasks, agent_router, mode=mode, concurrency=max(1, len(agent_tasks) // actual_batch_num),
            with_task_ids=True,
        )
        try:
            async for task_id, trajectory in result_stream:
                for batch in collector.add(task_id, trajectory):
                    self.streaming_delivery = batch["delivery"]
                    trajectories = collector.trajectories(batch, generate_dummy_trajectory)
                    self.handle_full_batch_trajectories(
                        list(batch["metadata"]), start_time, resharding_to_infer, trajectories,
                    )
                    start_time = time.time()
            collector.finish()
        finally:
            await result_stream.aclose()

    async def generate_sequences(self, actual_batch_num=1):
        resharding_to_infer = await self._do_update_model_weights(actual_batch_num)
        if self._replay_config is not None:
            self._replay_generation_version = self.current_weights_version
        agent_router = None
        try:
            tasks, indexes, start_time = self.get_data_for_generation()
            agent_tasks, agent_router = await self.get_agents(tasks)
            self.terminate_trajectories = 0
            streaming = any(meta.get("_delivery") for meta in getattr(self, "streaming_metadata", {}).values())
            generate = self.streaming_batches_generate_sequences if streaming else self.multi_batches_generate_sequences
            await generate(agent_tasks, agent_router, indexes, start_time, resharding_to_infer, actual_batch_num)
            return len(indexes) // self.global_batch_size if streaming else actual_batch_num
        finally:
            try:
                if agent_router is not None:
                    await agent_router.clear_cache(self.agent_service)
            finally:
                await self._do_offload_model_weights()

    def write_file(self, data_dict, prefix):
        # Convert tensor to string
        # # TODO: Store original Tensor and decoded content in file
        def convert_to_string(value):
            if isinstance(value, torch.Tensor):
                return str(value.tolist())  # Convert tensor to string
            elif isinstance(value, list):
                return [convert_to_string(v) for v in value]  # Recursively process list
            elif isinstance(value, dict):
                return {key: convert_to_string(v) for key, v in value.items()}  # Recursively process dict
            else:
                return str(value)  # Directly return if other type

        add_iter = {"iteration": self.iteration, f"{prefix}": data_dict}
        data_str = convert_to_string(add_iter)
        # Write dictionary to JSON file
        os.makedirs(self.traj_output_path, exist_ok=True)
        with open(os.path.join(self.traj_output_path, f'rollout_{prefix}_{self.perf_timestamp}.json'), 'a') as f:
            # Save with indent=4 formatting
            # noinspection PyTypeChecker
            json.dump(data_str, f, indent=4, ensure_ascii=False)
            f.write('\n')
            logger.info(f'write_file rollout_{prefix}_{self.perf_timestamp}.json in iteration {self.iteration} done')

    async def generate_validation(self, batch, index):
        from aura.trainer.train_adapter.verl.data.batch_adapter import generation_fields
        additional_keys_dict = generation_fields(batch, self.dataset_additional_keys, self.tokenizer, parse_messages)

        tasks = []
        for i in range(len(index)):
            task = {"id": index[i]}
            for key in additional_keys_dict.keys():
                task[key] = additional_keys_dict[key][i]
            tasks.append(task)

        agent_tasks, agent_router = await self.get_agents(tasks)

        await self._do_update_model_weights()
        trajectories = await agent_router.generate_trajectories(agent_tasks, mode='Token')
        await self._do_offload_model_weights()

        from aura.trainer.rollout.trajectory_validation import trajectory_sort_key
        trajectories.sort(key=trajectory_sort_key)

        keys_to_remove = {"prompt_tokens", "response_tokens", "response_masks"}
        trajectories_without_remove_keys = [
            {k: v for k, v in traj_dict.items() if k not in keys_to_remove} for traj_dict in trajectories
        ]
        self.write_file(trajectories_without_remove_keys, prefix="val_trajs")

        final_gen_batch_output, metrics = self._transform_agent_trajectories(trajectories)

        batch_reward_tensor = final_gen_batch_output["token_level_scores"]
        # Sum scores for each token in the last dimension
        return batch_reward_tensor.sum(-1).detach().cpu(), [item["id"] for item in tasks]

    def _transform_agent_trajectories(self, trajectories):
        """
        Helper function to transform a list of trajectories into tokenized DataProto format.

        Args:
            trajectories (list of dict): List of trajectories to process.

        Returns:
            DataProto: A structured dataset containing input tokens, masks, and rewards.
        """

        all_prompt_ids = []
        all_initial_tokens_list = []
        all_response_tokens_list = []
        all_masks_list = []
        all_logprobs_list = []
        traj_scores = []
        chat_completions = []
        step_nums = []
        cancel_logprobs = False

        for traj in trajectories:
            if self.use_stepwise_advantage:
                # step mode
                for step in traj.steps:
                    chat_completions = step.chat_completions

                    prompt = self.chat_parser.parse(
                        chat_completions[:-1], is_first_msg=True, add_generation_prompt=True
                    )
                    prompt = torch.tensor(self.tokenizer.encode(prompt, add_special_tokens=False), dtype=torch.long)
                    all_initial_tokens_list.append(prompt)

                    response = chat_completions[-1]["content"]
                    response = torch.tensor(self.tokenizer.encode(response, add_special_tokens=False), dtype=torch.long)
                    all_response_tokens_list.append(response)

                step_nums.append(len(traj.steps))
                traj_scores.append(traj.reward)
            else:
                prompt_id = traj["prompt_id"]
                prompt_tokens = traj["prompt_tokens"]
                response_tokens = traj["response_tokens"]
                # test if trajectory is empty
                if prompt_tokens.numel() == 0 or response_tokens.numel() == 0:
                    raise ValueError(
                        f"Both prompt {prompt_tokens.numel()} and response {response_tokens.numel()} "
                        f"of trajectory shouldn't be empty. Please check make sure environment is working and the config"
                    )
                all_initial_tokens_list.append(prompt_tokens)
                all_response_tokens_list.append(response_tokens)
                if "logprobs" in traj and len(traj["logprobs"]) != 0 and not cancel_logprobs:
                    all_logprobs_list.append(torch.tensor(traj["logprobs"]))
                else:
                    cancel_logprobs = True
                all_masks_list.append(traj["response_masks"])
                traj_scores.append(traj["trajectory_reward"])
                chat_completions.append(traj["chat_completions"])
                all_prompt_ids.append(prompt_id)

        metrics = self.run_trajectories_perf_metric(trajectories)

        tensor_batch = FieldMapper.convert_rollout_tokens(
            all_initial_tokens_list,
            all_response_tokens_list,
            all_masks_list,
            all_prompt_ids,
            self.tokenizer.pad_token_id,
            rollout_log_probs=None if cancel_logprobs else all_logprobs_list,
        )

        # Place all rewards to last response token
        score_batch = torch.zeros_like(tensor_batch["responses"], dtype=torch.float32)
        prompt_width = tensor_batch["prompts"].shape[1]
        valid_response_length_sequences = tensor_batch["attention_mask"][:, prompt_width:].sum(dim=-1)

        if self.use_stepwise_advantage:
            step_index = 0
            for i, traj_score in enumerate(traj_scores):
                step_num = step_nums[i]
                for _ in range(step_num):
                    last_valid_idx = valid_response_length_sequences[step_index] - 1
                    if 0 <= last_valid_idx < score_batch.shape[1]:
                        score_batch[step_index, last_valid_idx] = traj_score
                    step_index += 1
        else:
            for i, traj_score in enumerate(traj_scores):
                last_valid_idx = valid_response_length_sequences[i] - 1
                if 0 <= last_valid_idx < score_batch.shape[1]:
                    score_batch[i, last_valid_idx] = traj_score
        tensor_batch["token_level_scores"] = score_batch

        self.visualize_trajectory(tensor_batch)

        return tensor_batch, metrics

    def visualize_trajectory(self, tensor_batch, sample_idx=0, max_samples=1, mask_key="traj_mask"):
        """
        Visualize the trajectory from tensor_batch by de-tokenizing prompts and responses,
        and highlighting the masked parts with color.

        Args:
            tensor_batch: The tensor batch containing trajectory data
            sample_idx: Starting index of samples to visualize
            max_samples: Maximum number of samples to visualize
            mask_key: mask key
        """
        from aura.base.misc.misc import colorful_print

        # Get the relevant tensors
        prompts = tensor_batch["prompts"]
        responses = tensor_batch["responses"]
        traj_mask = tensor_batch[mask_key]
        token_level_scores = tensor_batch["token_level_scores"]

        batch_size = prompts.shape[0]
        end_idx = min(sample_idx + max_samples, batch_size)

        for i in range(sample_idx, end_idx):
            # Detokenize response with color highlighting for masked tokens
            response_tokens = responses[i]
            response_mask = traj_mask[i]

            # Get non-padding tokens
            valid_indices = response_tokens != self.tokenizer.pad_token_id
            valid_response_tokens = response_tokens[valid_indices]
            valid_response_mask = response_mask[valid_indices]

            # Then show token-by-token with masking
            # colorful_print("Response with masking:", fg="yellow", bold=True)

            for j, (token, mask) in enumerate(zip(valid_response_tokens, valid_response_mask, strict=False)):
                token_text = self.tokenizer.decode(token)

                # Check if this token has a reward
                has_reward = token_level_scores[i, j] != 0

                # Apply different colors based on mask and rewards
                if mask == 0:
                    # Masked token (not used in training)
                    colorful_print(token_text, fg="red", end="")
                elif has_reward:
                    # Token with reward
                    colorful_print(token_text, bg="green", end="")

                    reward_info = ""
                    if has_reward:
                        reward_info += f" R:{token_level_scores[i, j].item():.2f}"

                    colorful_print(reward_info, fg="magenta", end="")
                else:
                    # Normal token used in training
                    colorful_print(token_text, fg="blue", end="")

            # Print reward summary
            total_reward = token_level_scores[i].sum().item()
            colorful_print(f"Rewards: {total_reward:.2f}", fg="green", bold=True)

    # Trajectory metric and performance data statistics
    def run_trajectories_perf_metric(self, trajectories):
        traj_metrics = []
        metrics = {}
        for traj in trajectories:
            # Remove metrics for dummy trajectories
            if traj["metrics"]["total_time"] == 0.0:
                continue
            traj_metrics.append(traj["metrics"])

        # Flatten traj_metrics into a dict of lists
        traj_metrics = {k: [d[k] for d in traj_metrics] for k in traj_metrics[0]}
        # Aggregate metrics (mean, min, max)
        for k, v_list in traj_metrics.items():
            if k == "traj_start_time":
                continue
            if k in ["llm_step_times", "env_step_times", "step_reward"]:
                v_list = [item for sublist in v_list for item in sublist]
                v_list = np.array(v_list)
                logger.info(
                    f"iteration {self.iteration} traj/{k}_mean: {v_list.mean()} || "
                    f"traj/{k}_min: {v_list.min()} || traj/{k}_max: {v_list.max()}"
                )
            else:
                # fix: reward may negative
                v_list = [v for v in v_list if v is not None]
                if not v_list:
                    continue
                v_list = np.array(v_list)
                metrics.update(
                    {
                        f"traj/{k}_mean": v_list.mean(),
                        f"traj/{k}_min": v_list.min(),
                        f"traj/{k}_max": v_list.max(),
                    }
                )
                if k in ["env_time", "llm_time", "total_time"]:
                    logger.info(
                        f"iteration {self.iteration} traj/{k}_mean: {v_list.mean()} || "
                        f"traj/{k}_min: {v_list.min()} || traj/{k}_max: {v_list.max()}"
                    )
        return metrics

    def _wait_available_version(self, wait_timeout=0):
        start_time = time.time()
        logger.info(f"|perf-stat|rollout| start to detect available weights for iteration: {self.iteration}")
        while True:
            # Get the latest trainable weight version after training
            weights_version = ray.get(self.rollout_weight_manager.get_weights_version.remote())
            if self.current_weights_version < weights_version:
                break

            # Optional timeout judgment
            if 0 <= wait_timeout < (time.time() - start_time):
                weights_version = UNAVAILABLE_WEIGHT_VERSION
                logger.info(f"Waiting for weights update timed out after {wait_timeout} seconds")
                break
            time.sleep(DEFAULT_SLEEP_TIME)
        logger.info(
            f"|perf-stat|rollout| end waiting available weights for iteration: {self.iteration}, "
            f"version: {weights_version}/{self.current_weights_version}"
        )
        return weights_version

    async def update_model_weights(self, actual_batch_num=1):
        if not self.use_on_policy and self.iteration == 1:
            # The second rollout batch still uses the initial policy, but it
            # advances the producer window: accept the first trained version.
            ray.get(self.rollout_weight_manager.update_max_version.remote(add_version_num=actual_batch_num))
            # After the first iteration, if entering update judgment, one_step_off weight is 0, no need to wait for weight update
            logger.info(f"|perf-stat|rollout| one_step_off skip update_weights on iteration: {self.iteration}")
            return
        logger.info(f"update_model_weights {actual_batch_num=}")
        weights_version = self._wait_available_version(wait_timeout=self.wait_timeout)
        ray.get(self.rollout_weight_manager.update_max_version.remote(add_version_num=actual_batch_num))
        if weights_version == UNAVAILABLE_WEIGHT_VERSION:
            return

        start_time = time.time()
        weights_path = self._weights_path_for_version(weights_version)
        logger.info(f"|perf-stat|rollout| start update_weights from {weights_path}")

        _synchronize_and_collect()

        cache_cleared = await self.rollout_engine.update_weights(weights_path)
        if cache_cleared is False:
            logger.error(
                f"|perf-stat|rollout| prefix cache was NOT fully cleared after updating weights "
                f"from {weights_path}, stale KV entries may be reused with the new weights"
            )

        _synchronize_and_collect()
        # All inference RPCs completed and transfers are synchronized. Retain
        # the immutable version files without retaining their CPU read cache.
        from aura.base.utils.checkpoint_io import release_directory_cache

        release_directory_cache(weights_path, ".safetensors")
        self.current_weights_version = weights_version
        logger.info(
            f"|perf-stat|rollout| infer update_weights done, cost: {time.time() - start_time}, "
            f"current version: {self.current_weights_version} ==="
        )

    def _weights_path_for_version(self, weights_version):
        """Build the on-disk weights directory path for a given version."""
        return self.weight_save_dir + ROLLOUT_WEIGHTS_PREFIX + "/weights_" + str(weights_version)

    def _remove_padding_for_responses(self, responses):
        """Strip padding from responses when msrl padding-removal is configured.

        Returns the original responses unchanged when no padding-removal function
        was injected by the caller. Fully-async paths always run in Token mode,
        so ``use_stepwise_advantage`` (which would imply Step mode) is treated as
        inactive here regardless of its flag value.
        """
        if self.remove_padding_and_split_to_list is None:
            return responses
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id else self.tokenizer.eos_token_id
        return self.remove_padding_and_split_to_list(responses, pad_token_id, pad_token_id)

    def _build_outputs(self, final_gen_batch_output, responses):
        """Assemble the standardized outputs dict consumed by the trainer backend.

        The dict always carries prompt_length / rm_scores / token_level_rewards /
        response_mask; verl- and msrl-specific fields are filled in by the
        corresponding ``add_output_for_*`` helpers.
        """
        outputs = {
            "prompt_length": final_gen_batch_output['prompt_length'],
            "rm_scores": final_gen_batch_output["token_level_scores"],
            "token_level_rewards": final_gen_batch_output["token_level_scores"],
            "response_mask": final_gen_batch_output['traj_mask'],
        }
        input_ids = final_gen_batch_output['input_ids']
        self.add_output_for_verl(final_gen_batch_output, responses, outputs)
        self.add_output_for_msrl(responses, input_ids, outputs)
        return outputs

    def _pad_trajectories_to_concurrency(self, trajectories, all_prompt_ids, concurrency):
        """Append dummy trajectories until ``concurrency`` samples are collected.

        Needed when the stream finishes early (e.g. due to terminations): training
        would hang waiting for a complete batch, so we pad with dummy data.
        """
        if len(trajectories) >= concurrency:
            return
        for prompt_id in all_prompt_ids:
            for _ in range(self.n_samples_per_prompt):
                trajectories.append(generate_dummy_trajectory(prompt_id))
            if len(trajectories) == concurrency:
                break

    @staticmethod
    def _outputs_gen_count(outputs):
        """Best-effort count of generated trajectories inside an outputs dict."""
        if "input_ids" in outputs:
            return len(outputs["input_ids"])
        responses = outputs["responses"]
        if hasattr(responses, "shape"):
            return responses.shape[0]
        return len(responses)

    @staticmethod
    def _slice_outputs_for_prompt(outputs, start, end):
        """Slice the batched outputs dict to the [start, end) range for one prompt.

        Tensor / list / ndarray values are sliced; scalar / shared objects are
        passed through unchanged so all prompts reference the same instance.
        """
        prompt_outputs = {}
        for key, val in outputs.items():
            if isinstance(val, (torch.Tensor, list, np.ndarray)):
                prompt_outputs[key] = val[start:end]
            else:
                prompt_outputs[key] = val
        return prompt_outputs

    async def _apply_backpressure(self, backpressure_count, weight_reload_count):
        """Stall when staleness or queue size reaches the limit.

        While blocked, polls the weight manager for newer weights and reloads them
        on-the-fly so the next enqueued samples use fresh weights. Returns the
        updated (backpressure_count, weight_reload_count) tuple.
        """
        while self.max_required_samples > 0:
            try:
                queue_size = await self.sample_queue.get_queue_size.remote()
            except Exception:
                queue_size = 0
            if self.staleness_samples < self.max_required_samples and queue_size < self.max_required_samples:
                break
            # Backpressure triggered: log once and poll for new weights.
            if backpressure_count == 0:
                logger.info(
                    f"[async-rollout] backpressure triggered: "
                    f"staleness={self.staleness_samples}/{self.max_required_samples}, "
                    f"queue_size={queue_size}/{self.max_required_samples}, "
                    f"current_weight_version={self.current_weights_version}"
                )
            backpressure_count += 1
            weights_version = await self.rollout_weight_manager.get_weights_version.remote()
            if weights_version > self.current_weights_version:
                logger.info(
                    f"[async-rollout] loading new weight v{weights_version} "
                    f"(>current v{self.current_weights_version}) during backpressure"
                )
                await self._load_weights_fully_async(weights_version)
                weight_reload_count += 1
                continue
            await asyncio.sleep(BACKPRESSURE_SLEEP_S)
        return backpressure_count, weight_reload_count

    def set_fully_async_config(self, sample_queue, max_required_samples):
        self.sample_queue = sample_queue
        self.max_required_samples = int(max_required_samples)
        logger.info(f"fully_async config set, max_required_samples={self.max_required_samples}")

    async def _load_weights_fully_async(self, weights_version):
        # Backpressure can request a reload while the result stream is suspended
        # at a yield. Finish all submitted trajectories (including queued ones)
        # before mutating their dedicated inference service's weights/cache.
        pending = tuple(self._trajectory_tasks)
        if pending:
            await asyncio.gather(*pending)
        start_time = time.time()
        weights_path = self._weights_path_for_version(weights_version)
        logger.info(f"[async-rollout] start update_weights from {weights_path}")
        _synchronize_and_collect()
        cache_cleared = await self.rollout_engine.update_weights(weights_path)
        _synchronize_and_collect()
        self.current_weights_version = weights_version
        self.rollout_weight_version = weights_version
        if cache_cleared is False:
            # Weights are already the new version, so the version must advance, but
            # stale KV blocks may still be reused by new requests. Surface it instead
            # of silently advancing.
            logger.error(
                f"[async-rollout] weights v{weights_version} loaded but prefix cache was not cleared; "
                f"KV computed with the previous weights may still be reused"
            )
        try:
            in_flight = await self.sample_queue.get_queue_size.remote()
        except Exception:
            in_flight = 0
        self.staleness_samples = in_flight
        logger.info(
            f"[async-rollout] weights reloaded: cost={time.time() - start_time:.2f}s, "
            f"new_version={self.current_weights_version}, "
            f"staleness_reset_to={self.staleness_samples} (in-flight stale samples)"
        )
        return cache_cleared

    async def update_model_weights_fully_async(self, actual_batch_num=1):
        self.rollout_weight_manager.update_max_version.remote(add_version_num=actual_batch_num)
        if self.staleness_samples < self.max_required_samples:
            logger.info(
                f"[async-rollout] skip weight check: staleness={self.staleness_samples}/{self.max_required_samples} "
                f"under limit, keep overlap"
            )
            return
        weights_version = await self.rollout_weight_manager.get_weights_version.remote()
        if weights_version <= self.current_weights_version:
            logger.info(
                f"[async-rollout] no new weights (wv={weights_version}<=cwv={self.current_weights_version}), "
                f"keep stale weights"
            )
            return
        logger.info(
            f"[async-rollout] staleness={self.staleness_samples}/{self.max_required_samples} reached, "
            f"loading new weight v{weights_version}"
        )
        await self._load_weights_fully_async(weights_version)

    async def _put_sample_streaming(self, outputs, rollout_metrics):
        batch_size = self._outputs_gen_count(outputs)
        n = self.n_samples_per_prompt
        assert batch_size % n == 0, (
            f"batch_size ({batch_size}) must be divisible by n_samples_per_prompt ({n}) "
            f"to pack per-prompt samples aligned with verl"
        )
        num_prompts = batch_size // n
        sample_weight_version = self._generation_weight_version
        backpressure_count = 0
        weight_reload_count = 0
        for p in range(num_prompts):
            # Backpressure check: stall when staleness or queue size reaches the limit.
            backpressure_count, weight_reload_count = await self._apply_backpressure(
                backpressure_count, weight_reload_count
            )
            start = p * n
            end = start + n
            prompt_outputs = self._slice_outputs_for_prompt(outputs, start, end)
            sample = (prompt_outputs, sample_weight_version, rollout_metrics)
            put_success = await self.sample_queue.put_sample.remote(sample)
            if not put_success:
                logger.warning(
                    f"[async-rollout] SampleQueue shutdown detected, stop putting "
                    f"(weight_version={self.rollout_weight_version})"
                )
                raise RolloutShutdownException("SampleQueue shutdown, abort rollout generation")
            self.staleness_samples += 1
        logger.info(
            f"[async-rollout] put_batch done: prompts={num_prompts}, trajectories={batch_size}, "
            f"weight_version={self.rollout_weight_version}, "
            f"staleness_after={self.staleness_samples}/{self.max_required_samples}, "
            f"backpressure_events={backpressure_count}, weight_reloads={weight_reload_count}"
        )

    async def handle_prompt_group_trajectories_fully_async(
        self, start_time, resharding_to_infer, trajectories, prompt_id
    ):
        """Group-level streaming: process and enqueue once n_sample trajectories
        for one prompt are ready, without waiting for the whole batch.
        """
        group_start = time.time()
        trajectories.sort(key=lambda x: x["idx"])

        final_gen_batch_output, metrics = self._transform_agent_trajectories(trajectories)
        responses = self._remove_padding_for_responses(final_gen_batch_output['responses'])
        outputs = self._build_outputs(final_gen_batch_output, responses)

        self.group_count += 1
        group_end = time.time()
        group_cost = group_end - group_start
        batch_cost = group_end - start_time
        rollout_metrics = _stat_rollout_metrics(group_cost, resharding_to_infer, metrics)
        rollout_gen_count = self._outputs_gen_count(outputs)
        logger.info(
            f"[async-rollout] group={self.group_count} iter={self.iteration} prompt_id={prompt_id} "
            f"gen_count={rollout_gen_count}, "
            f"staleness_before={self.staleness_samples}/{self.max_required_samples} "
            f"({self.staleness_samples / max(self.max_required_samples, 1) * 100:.1f}%), "
            f"weight_version={self.rollout_weight_version}, "
            f"group_cost={group_cost:.2f}s, batch_cost={batch_cost:.2f}s"
        )
        await self._put_sample_streaming(outputs, rollout_metrics)
        self.hybrid_mode_metrics_handle(metrics, group_start, group_end)

    async def handle_full_batch_trajectories_fully_async(self, start_time, resharding_to_infer, trajectories):

        json_save_data(trajectories, "trajectories_before_sort", self.iteration)
        trajectories.sort(key=lambda x: x["idx"])

        final_gen_batch_output, metrics = self._transform_agent_trajectories(trajectories)
        responses = self._remove_padding_for_responses(final_gen_batch_output['responses'])
        outputs = self._build_outputs(final_gen_batch_output, responses)

        self.write_file(trajectories, prefix="trajectories")
        self.write_file(outputs, prefix="outputs")
        end_time = time.time()

        rollout_cost = end_time - start_time
        rollout_metrics = _stat_rollout_metrics(rollout_cost, resharding_to_infer, metrics)
        rollout_gen_count = self._outputs_gen_count(outputs)
        logger.info(
            f"[async-rollout] batch={self.iteration} gen_count={rollout_gen_count}, "
            f"staleness_before={self.staleness_samples}/{self.max_required_samples} "
            f"({self.staleness_samples / max(self.max_required_samples, 1) * 100:.1f}%), "
            f"weight_version={self.rollout_weight_version}, rollout_cost={rollout_cost:.2f}s"
        )
        await self._put_sample_streaming(outputs, rollout_metrics)
        self.hybrid_mode_metrics_handle(metrics, start_time, end_time)
        logger.info(
            f"[async-rollout] batch={self.iteration} done, total_cost={time.time() - start_time:.2f}s"
        )
        app_stats.print(self.iteration)

    async def multi_batches_final_handle_fully_async(
        self, traj_groups, all_prompt_ids, concurrency, indexes, start_time, resharding_to_infer
    ):
        if not all_prompt_ids:
            logger.info("prompt id is empty, go to next iteration")
            return
        logger.info(f"maybe early terminated, traj_groups: {len(traj_groups)}, all_prompt_ids: {len(all_prompt_ids)}")
        trajectories = self.get_train_batch_traj(traj_groups, concurrency, self.n_samples_per_prompt)
        clean_traj_groups(traj_groups, all_prompt_ids, trajectories)
        if not trajectories:
            logger.warning("skip empty trajectories, go to next iteration")
            return
        # Insufficient concurrency data, need to pad with dummy data, otherwise training will hang if it can't collect a complete td data
        self._pad_trajectories_to_concurrency(trajectories, all_prompt_ids, concurrency)
        logger.info(
            f"|perf-stat|rollout| ====finish trajectories: {len(trajectories)}/{concurrency}, "
            f"terminate trajectories: {self.terminate_trajectories}"
        )
        await self.handle_full_batch_trajectories_fully_async(start_time, resharding_to_infer, trajectories)

    async def multi_batches_generate_sequences_fully_async(
        self, agent_tasks, agent_router, indexes, start_time, resharding_to_infer, actual_batch_num
    ):
        self._generation_weight_version = self.rollout_weight_version
        batch_start_time = time.time()
        concurrency = int(len(agent_tasks) / actual_batch_num)
        mode = "Token"
        logger.info(
            f"[async-rollout] batch_start iter={self.iteration} tasks={len(agent_tasks)} "
            f"concurrency={concurrency} actual_batch_num={actual_batch_num}"
        )
        result_stream = self.stream_generate_trajectories(agent_tasks, agent_router, mode=mode, concurrency=concurrency)
        traj_groups = defaultdict(list)
        all_prompt_ids = get_all_prompt_ids(agent_tasks)
        group_count_before = self.group_count
        traj_count = 0
        async for trajectory in result_stream:
            traj_count += 1
            if trajectory is None:
                continue
            prompt_id = trajectory['prompt_id']
            traj_groups[prompt_id].append(trajectory)
            # Group-level streaming: process and enqueue once n_sample trajectories
            # for one prompt are ready, without waiting for the whole batch.
            if len(traj_groups[prompt_id]) < self.n_samples_per_prompt:
                continue
            group_trajectories = traj_groups[prompt_id][:self.n_samples_per_prompt]
            traj_groups[prompt_id] = traj_groups[prompt_id][self.n_samples_per_prompt:]
            if not traj_groups[prompt_id]:
                del traj_groups[prompt_id]
                all_prompt_ids.discard(int(prompt_id))
            await self.handle_prompt_group_trajectories_fully_async(
                start_time, resharding_to_infer, group_trajectories, prompt_id
            )
        groups_in_batch = self.group_count - group_count_before
        logger.info(
            f"[async-rollout] stream_done iter={self.iteration} traj_count={traj_count} "
            f"groups_in_batch={groups_in_batch} stream_cost={time.time() - batch_start_time:.2f}s"
        )
        await self.multi_batches_final_handle_fully_async(
            traj_groups, all_prompt_ids, concurrency, indexes, start_time, resharding_to_infer
        )

    async def generate_sequences_fully_async(self, actual_batch_num=1):
        self.iteration += 1
        gen_start_time = time.time()
        logger.info(f"[async-rollout] gen_start iter={self.iteration} actual_batch_num={actual_batch_num}")
        resharding_to_infer = await self._do_update_model_weights_fully_async(actual_batch_num)
        tasks, indexes, start_time = self.get_data_for_generation()
        agent_tasks, agent_router = await self.get_agents(tasks)
        self.terminate_trajectories = 0
        await self.multi_batches_generate_sequences_fully_async(
            agent_tasks, agent_router, indexes, start_time, resharding_to_infer, actual_batch_num
        )
        await agent_router.clear_cache(self.agent_service)
        await self._do_offload_model_weights()
        logger.info(
            f"[async-rollout] gen_end iter={self.iteration} total_cost={time.time() - gen_start_time:.2f}s"
        )
        return actual_batch_num
