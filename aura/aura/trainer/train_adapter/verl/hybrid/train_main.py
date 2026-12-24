# -*- coding: utf-8 -*-
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2026 Huawei Technologies Co.,Ltd.
import os
import socket

import ray

from verl.trainer.main_ppo import TaskRunner, create_rl_dataset, create_rl_sampler
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config

from aura.trainer.train_adapter.verl.hybrid.ray_trainer import HybridTrainer
from aura.base.log.loggers import Loggers
from aura.base.log.config import redact_config
from aura.data_manager.streaming_config import streaming_enabled

logger = Loggers(__name__).get_logger()


def _validate_hybrid_config(config) -> None:
    """Validate common VERL settings once before hybrid workers are constructed."""
    from aura.trainer.config_validation.startup import (
        HYBRID_TASK_RUNNER_SCOPES,
        HYBRID_TASK_RUNNER_STAGE,
        take_dispatched_report_run_id,
        take_dispatched_source_map,
        take_dispatched_work_mode,
        validate_startup_config,
    )

    source_map = take_dispatched_source_map(config)
    run_id = take_dispatched_report_run_id(config)
    if take_dispatched_work_mode(config, default="hybrid") != "hybrid":
        raise ValueError("HybridTaskRunner requires hybrid work_mode")
    validate_startup_config(
        config,
        work_mode="hybrid",
        scopes=HYBRID_TASK_RUNNER_SCOPES,
        source_map=source_map,
        logger=logger,
        stage=HYBRID_TASK_RUNNER_STAGE,
        run_id=run_id,
    )


def _shutdown_trainer_rollout_servers(trainer) -> None:
    """Gracefully release rollout engine processes and IPC resources."""
    rollout_manager = getattr(trainer, "async_rollout_manager", None)
    shutdown_servers = getattr(rollout_manager, "shutdown_servers", None)
    if not callable(shutdown_servers):
        return

    try:
        shutdown_servers()
    except Exception as exc:  # Cleanup must not replace a training result.
        logger.warning("Failed to shut down rollout servers: %s", exc)


def _shutdown_trainer_dataloaders(trainer) -> None:
    """Stop persistent DataLoader workers before the Ray actor exits.

    PyTorch keeps an iterator on a DataLoader when persistent workers are
    enabled.  If the Ray actor is stopped while that iterator is still alive,
    its atexit callback reports the already-terminated worker as an error.
    Explicit shutdown also makes the normal and exceptional exit paths behave
    consistently.
    """
    for name in ("train_dataloader", "val_dataloader"):
        dataloader = getattr(trainer, name, None)
        iterator = getattr(dataloader, "_iterator", None)
        shutdown_workers = getattr(iterator, "_shutdown_workers", None)
        if not callable(shutdown_workers):
            continue

        try:
            shutdown_workers()
        except Exception as exc:  # Cleanup must not replace a training result.
            logger.warning("Failed to shut down %s workers: %s", name, exc)
        finally:
            try:
                dataloader._iterator = None
            except Exception as exc:
                logger.warning("Failed to clear %s iterator: %s", name, exc)


@ray.remote
class HybridTaskRunner(TaskRunner):
    """Ray remote task runner for hybrid PPO training with agent loop support."""

    def run(self, config) -> None:
        """Run the hybrid PPO training pipeline.

        Args:
            config: OmegaConf configuration object for the training run.
        """
        _validate_hybrid_config(config)

        from omegaconf import OmegaConf

        from verl.utils.fs import copy_to_local

        logger.info(f"TaskRunner hostname: {socket.gethostname()}, PID: {os.getpid()}")
        logger.info(f"Config: {redact_config(config)}")
        OmegaConf.resolve(config)
        from aura.trainer.train_adapter.verl.data.format_resolver import validate_hybrid_source
        streaming_config = config.get("extras", {}).get("data_loader", {})
        use_streaming = streaming_enabled(config.data) or streaming_enabled(streaming_config)
        validate_hybrid_source(config, streaming=use_streaming)

        actor_rollout_cls, ray_worker_group_cls = self.add_actor_rollout_worker(config)
        self.add_critic_worker(config)

        # Add reward model resource pool (v0.7.1: changed from add_reward_model_worker)
        self.add_reward_model_resource_pool(config)

        # Add a reference policy worker if KL loss or KL reward is used.
        self.add_ref_policy_worker(config, actor_rollout_cls)

        # validate config
        validate_config(
            config=config,
            use_reference_policy=need_reference_policy(config),
            use_critic=need_critic(config),
        )

        # Download the checkpoint from HDFS to the local machine.
        # `use_shm` determines whether to use shared memory, which could lead to faster model loading if turned on
        local_path = copy_to_local(
            config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False)
        )

        # Instantiate the tokenizer and processor.
        from verl.utils import hf_processor, hf_tokenizer

        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        # Used for multimodal LLM, could be None
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

        resource_pool_manager = self.init_resource_pool_mgr(config)

        from verl.utils.dataset.rl_dataset import collate_fn

        # Create training and validation datasets.
        if use_streaming:
            from aura.data_manager.streaming_verl import RLStreamingDataset
            train_dataset = RLStreamingDataset(
                config.data.train_files, tokenizer, config.data, processor,
                max_samples=config.data.get("train_max_samples", -1),
                streaming_config=streaming_config if streaming_enabled(streaming_config) else config.data,
            )
        else:
            train_dataset = create_rl_dataset(
                config.data.train_files,
                config.data,
                tokenizer,
                processor,
                is_train=True,
                max_samples=config.data.get("train_max_samples", -1),
            )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            is_train=False,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = None if use_streaming else create_rl_sampler(config.data, train_dataset)

        # Initialize the PPO trainer.
        trainer = HybridTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            collate_fn=collate_fn,
            train_sampler=train_sampler,
        )
        try:
            # Initialize the workers of the trainer.
            trainer.init_workers()

            # Start the training process.
            trainer.fit()
        finally:
            _shutdown_trainer_rollout_servers(trainer)
            _shutdown_trainer_dataloaders(trainer)


@ray.remote
def start_train(work_mode, train_config, rollout_config, agent_service, infer_service):
    logger.info(f"train_config={redact_config(train_config)}, work_mode={work_mode}")
    from verl.trainer.main_ppo import run_ppo
    from time import time

    start_time = time()
    run_ppo(train_config, task_runner_class=HybridTaskRunner)
    logger.info(f"total time: {time() - start_time:.2f} seconds")
