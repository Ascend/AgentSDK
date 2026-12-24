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
import os

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from aura.base.log.loggers import Loggers
from aura.base.log.config import redact_config
from aura.trainer.rollout.rollout_worker import RolloutWorker
from aura.trainer.rollout.rollout_executor import OneStepOffRolloutExecutor
from aura.trainer.rollout.fully_async_rollout_executor import FullyAsyncRolloutExecutor
from aura.controllers.rollout_controller.rollout_controller import RolloutController

from aura.base.utils.pad_process import (
    remove_padding_tensor_dict_to_dict,
    remove_padding_and_split_to_list,
    padding_dict_to_tensor_dict,
    put_prompts_experience,
)

logger = Loggers(__name__).get_logger()


def _restore_inference_checkpoint(infer_service):
    resume_hf_path = os.getenv("AURA_RESUME_HF_PATH", "")
    if not resume_hf_path:
        return
    from aura.runner.infer_router import InferRouter

    async def restore_inference():
        router = await InferRouter.create()
        instance = await router.infer_manager.get_instance.remote(infer_service)
        count = len(instance.executor_list)
        if not count:
            raise RuntimeError('Cannot restore inference without executors')
        loaded = await router.update_weights(
            model_name=infer_service, kwargs_list=[{"path": [resume_hf_path]} for _ in range(count)])
        if not isinstance(loaded, list) or len(loaded) != count or any(item is False for item in loaded):
            raise RuntimeError('Checkpoint weights were not loaded by every inference executor')
        cleared = await router.reset_prefix_cache(model_name=infer_service)
        if not isinstance(cleared, list) or len(cleared) != count or any(item is not True for item in cleared):
            raise RuntimeError('Checkpoint restore requires successful prefix cache reset on every executor')

    asyncio.run(restore_inference())
    logger.info(f"Restored inference weights before rollout ready: {resume_hf_path}")


def _create_rollout_worker(rollout_config, agent_service, infer_service, generate_config=None,
                           split_to_list=None, replay_config=None):
    """Build a RolloutWorker with hard node affinity.

    Args:
        rollout_config: Rollout config object providing worker parameters.
        agent_service: Name of the agent service used by the worker.
        infer_service: Name of the inference service used by the worker.
        generate_config: Optional generate config; None for verl backends.
        split_to_list: Optional callable to remove padding and split to list;
            None for verl backends.
    """
    replay_kwargs = {"replay_config": replay_config} if replay_config is not None else {}
    return RolloutWorker.options(
        **({"runtime_env": {"env_vars": {
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "ACCELERATE_USE_CPU": "true"}}}
           if rollout_config.train_backend == "verl" else {}),
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=ray.get_runtime_context().node_id,
            soft=False,
        )
    ).remote(
        generate_config=generate_config,
        train_backend=rollout_config.train_backend,
        trajectory_timeout=rollout_config.trajectory_timeout,
        weight_save_dir=rollout_config.weight_save_dir,
        hybrid_batch_num=rollout_config.hybrid_batch_num,
        use_on_policy=rollout_config.use_on_policy,
        wait_available_weight_timeout=rollout_config.wait_available_weight_timeout,
        n_parallel_agents=rollout_config.n_samples_per_prompt,
        actor_rollout_dispatch_size=rollout_config.actor_rollout_dispatch_size,
        validate_n_samples=rollout_config.validate_n_samples,
        traj_output_path=rollout_config.traj_output_path,
        tokenizer_name_or_path=rollout_config.tokenizer_name_or_path,
        dataset_additional_keys=rollout_config.dataset_additional_keys,
        global_batch_size=rollout_config.global_batch_size,
        remove_padding_tensor_dict_to_dict=remove_padding_tensor_dict_to_dict,
        remove_padding_and_split_to_list=split_to_list,
        service_mode="infer",
        agent_service=agent_service,
        infer_service=infer_service,
        llm_tokenizer_path=getattr(rollout_config, 'llm_tokenizer_path', None),
        **replay_kwargs,
    )


def _create_rollout_controller(rollout_config, model_name, rollout_worker=None):
    """Build a RolloutController from the rollout config.

    Args:
        rollout_config: Rollout config object providing controller parameters.
        model_name: Name of the inference model.
    """
    return RolloutController(
        max_queue_size=getattr(rollout_config, "max_queue_size", 256),
        weight_save_dir=rollout_config.weight_save_dir,
        tokenizer_name_or_path=rollout_config.tokenizer_name_or_path,
        trust_remote_code=rollout_config.trust_remote_code,
        infer_tensor_parallel_size=rollout_config.infer_tensor_parallel_size,
        train_tensor_parallel_size=rollout_config.train_tensor_parallel_size,
        infer_expert_parallel_size=rollout_config.infer_expert_parallel_size,
        enable_version_control=rollout_config.enable_version_control,
        use_on_policy=rollout_config.use_on_policy,
        model_name=model_name,
        **({"rollout_worker": rollout_worker} if rollout_worker is not None else {}),
    )


@ray.remote
def start_async_rollout_worker(
    config, rl_config, agentic_env_config, actor_config, generate_config, agent_service, infer_service
):
    rollout_worker = RolloutWorker.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=ray.get_runtime_context().node_id,
            soft=False,  # Force hard affinity
        )
    ).remote(
        generate_config=generate_config,
        train_backend=generate_config.train_backend,
        trajectory_timeout=agentic_env_config.trajectory_timeout,
        weight_save_dir=generate_config.weight_save_dir,
        hybrid_batch_num=generate_config.hybrid_batch_num,
        use_on_policy=generate_config.use_on_policy,
        wait_available_weight_timeout=generate_config.wait_available_weight_timeout,
        n_parallel_agents=rl_config.n_samples_per_prompt,
        actor_rollout_dispatch_size=rl_config.actor_rollout_dispatch_size,
        validate_n_samples=rl_config.validate_n_samples,
        traj_output_path=agentic_env_config.rollout_output_path,
        tokenizer_name_or_path=actor_config.tokenizer_name_or_path,
        dataset_additional_keys=actor_config.dataset_additional_keys,
        global_batch_size=actor_config.global_batch_size,
        remove_padding_tensor_dict_to_dict=remove_padding_tensor_dict_to_dict,
        remove_padding_and_split_to_list=remove_padding_and_split_to_list,
        service_mode="infer",
        agent_service=agent_service,
        infer_service=infer_service,
    )
    ray.get(rollout_worker.wait_init_finished.remote(is_proxy_mode=True))

    controller = RolloutController(
        max_queue_size=generate_config.max_queue_size,
        weight_save_dir=generate_config.weight_save_dir,
        tokenizer_name_or_path=actor_config.tokenizer_name_or_path,
        trust_remote_code=generate_config.trust_remote_code,
        infer_tensor_parallel_size=generate_config.infer_tensor_parallel_size,
        train_tensor_parallel_size=actor_config.tensor_model_parallel_size,
        infer_expert_parallel_size=generate_config.infer_expert_parallel_size,
        enable_version_control=generate_config.enable_version_control,
        use_on_policy=generate_config.use_on_policy,
        model_name=infer_service,
    )
    _restore_inference_checkpoint(infer_service)
    # Notify training side only after the checkpoint's inference weights are loaded.
    controller.send_ready_to_train()

    executor = OneStepOffRolloutExecutor(
        controller,
        rollout_worker,
        train_iters=actor_config.train_iters,
        padding_dict_to_tensor_dict=padding_dict_to_tensor_dict,
        put_prompts_experience=put_prompts_experience,
        dataset_additional_keys=actor_config.dataset_additional_keys,
        **rl_config.dict(),
        **generate_config.dict(),
    )
    executor.fit()
    logger.info("one step off rollout process successfully!")


@ray.remote(runtime_env={"env_vars": {
    "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "ACCELERATE_USE_CPU": "true"}})
def start_rollout(rollout_config, agent_service, infer_service):
    """Start the one-step-off rollout worker for verl backends.

    Args:
        rollout_config: Rollout config object providing worker/controller/executor params.
        agent_service: Name of the agent service.
        infer_service: Name of the inference service.
    """
    logger.info(f"rollout_config={redact_config(rollout_config)}, {agent_service=}, {infer_service=}")
    from aura.memory.replay.config import replay_ratio
    replay_kwargs = {"replay_config": dict(rollout_config.replay)} if replay_ratio(rollout_config) > 0 else {}
    rollout_worker = _create_rollout_worker(rollout_config, agent_service, infer_service, **replay_kwargs)
    ray.get(rollout_worker.wait_init_finished.remote(is_proxy_mode=True))

    controller = _create_rollout_controller(rollout_config, infer_service, rollout_worker)
    _restore_inference_checkpoint(infer_service)

    executor = OneStepOffRolloutExecutor(
        controller,
        rollout_worker,
        train_iters=rollout_config.train_iters,
        padding_dict_to_tensor_dict=padding_dict_to_tensor_dict,
        put_prompts_experience=put_prompts_experience,
        dataset_additional_keys=rollout_config.dataset_additional_keys,
        data_optimized=rollout_config.data_optimized,
        n_samples_per_prompt=rollout_config.n_samples_per_prompt,
        hybrid_batch_num=rollout_config.hybrid_batch_num,
    )
    resume_path = os.getenv("AURA_RESUME_HF_PATH", "")
    resume_version = max(0, int(os.getenv("RESUME_ITERATION", "-1")))
    if resume_path and resume_version:
        ray.get(rollout_worker.record_restored_inference_version.remote(resume_version))
    if os.getenv("AURA_PAIRED_RECOVERY") == "1":
        controller.rollout_server.recovery_receipt = {
            "path": resume_path, "policy_version": resume_version, "loaded_before_ready": True,
        }
    controller.send_ready_to_train()
    executor.fit()
    logger.info("one step off rollout process successfully!")


@ray.remote(runtime_env={"env_vars": {
    "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "ACCELERATE_USE_CPU": "true"}})
def start_fully_async_rollout(rollout_config, agent_service, infer_service):
    """Start the fully-async rollout worker with stream-based sample queue.

    Args:
        rollout_config: Rollout config object providing worker/controller/executor params.
        agent_service: Name of the agent service.
        infer_service: Name of the inference service.
    """
    logger.info(f"fully_async rollout_config={redact_config(rollout_config)}, {agent_service=}, {infer_service=}")

    rollout_worker = _create_rollout_worker(rollout_config, agent_service, infer_service)
    ray.get(rollout_worker.wait_init_finished.remote(is_proxy_mode=True))

    if isinstance(rollout_config, dict):
        max_required_samples = rollout_config.get("max_required_samples", 0)
    else:
        max_required_samples = getattr(rollout_config, "max_required_samples", 0)
    if max_required_samples:
        from aura.controllers.rollout_controller.sample_queue import get_sample_queue
        try:
            sample_queue = get_sample_queue()
            ray.get(rollout_worker.set_fully_async_config.remote(sample_queue, max_required_samples))
            logger.info(f"fully_async injected SampleQueue, max_required_samples={max_required_samples}")
        except Exception as e:
            logger.error(f"fully_async failed to inject SampleQueue: {e}", exc_info=True)
            raise

    controller = _create_rollout_controller(rollout_config, infer_service, rollout_worker)

    executor = FullyAsyncRolloutExecutor(
        controller,
        rollout_worker,
        train_iters=rollout_config.train_iters,
        padding_dict_to_tensor_dict=padding_dict_to_tensor_dict,
        put_prompts_experience=put_prompts_experience,
        dataset_additional_keys=rollout_config.dataset_additional_keys,
        data_optimized=rollout_config.data_optimized,
        n_samples_per_prompt=rollout_config.n_samples_per_prompt,
        hybrid_batch_num=rollout_config.hybrid_batch_num,
    )
    controller.send_ready_to_train()
    executor.fit()
    logger.info("fully_async rollout process successfully!")
