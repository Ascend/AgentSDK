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
from collections.abc import Mapping
from typing import Any, Optional

import ray
from omegaconf import OmegaConf
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from aura.base.execution.executor import Executor, public_api
from aura.base.log.loggers import Loggers

logger = Loggers(__name__).get_logger()


def _validate_train_executor_config(
    train_config: Any,
    rollout_config: Any,
    work_mode: str,
    source_map: Mapping[str, str],
    run_id: str,
) -> None:
    """Validate configs before any Ray training task is submitted."""
    from aura.trainer.config_validation.startup import (
        TRAIN_EXECUTOR_SCOPES,
        TRAIN_EXECUTOR_STAGE,
        HYBRID_TRAIN_EXECUTOR_SCOPES,
        validate_startup_config,
    )

    validate_startup_config(
        train_config,
        rollout_config=rollout_config,
        work_mode=work_mode,
        scopes=HYBRID_TRAIN_EXECUTOR_SCOPES if work_mode == "hybrid" else TRAIN_EXECUTOR_SCOPES,
        source_map=source_map,
        logger=logger,
        stage=TRAIN_EXECUTOR_STAGE,
        run_id=run_id,
    )


class TrainExecutor(Executor):
    """Executor that orchestrates distributed training and rollout via Ray."""

    def __init__(
        self,
        work_mode: str,
        train_engine: str,
        train_config: Any,
        rollout_config: Any,
        agent_service: str,
        infer_service: str,
        config_source_map: Optional[Mapping[str, str]] = None,
        *args,
        **kwargs,
    ):
        """
        Initialize the TrainExecutor.

        Args:
            work_mode: Deployment topology identifier (e.g. "hybrid").
            train_engine: Name of the RL training framework to use.
            train_config: Raw training configuration (converted to OmegaConf).
            rollout_config: Raw rollout configuration (converted to OmegaConf).
            agent_service: Address or identifier of the agent service.
            infer_service: Address or identifier of the inference service.
            config_source_map: Optional provenance labels for resolved configuration values.
            *args: Passed through to the parent Executor.
            **kwargs: Passed through to the parent Executor.
        """
        super().__init__(*args, **kwargs)
        self.work_mode = work_mode
        self.train_engine = train_engine
        self.train_config = OmegaConf.create(train_config)
        self.rollout_config = OmegaConf.create(rollout_config)
        self.config_source_map = dict(config_source_map or {})
        self.config_validation_run_id = None

        if self.train_engine in {"verl", "mindspeed_rl", "omni_rl"}:
            from aura.trainer.config_validation.launch import validate_launch_config

            validate_launch_config({"train_instances": [{"executor_kwargs": {
                "train_engine": self.train_engine, "work_mode": self.work_mode,
                "train_config": self.train_config,
            }}]})

        if self.train_engine == "verl" and self.work_mode in {"one_step_off", "hybrid", "fully_async"}:
            from aura.trainer.config_validation.startup import new_validation_run_id

            self.config_validation_run_id = new_validation_run_id()
            _validate_train_executor_config(
                self.train_config,
                self.rollout_config,
                self.work_mode,
                self.config_source_map,
                self.config_validation_run_id,
            )

        self.agent_service = agent_service
        self.infer_service = infer_service

        logger.info(f"TrainExecutor: train_engine={train_engine}, work_mode={work_mode} is initialized.")

    @classmethod
    async def _run_method(cls, start_method: Optional[Any], is_blocking: bool, *args, **kwargs) -> None:
        """
        Schedule a Ray remote method on the current node and optionally await it.

        Args:
            start_method: Ray remote function to invoke, or None to skip.
            is_blocking: If True, await the remote future before returning.
            *args: Positional arguments forwarded to the remote call.
            **kwargs: Keyword arguments forwarded to the remote call.
        """
        if start_method is None:
            logger.error(f"start_method={start_method} is None, args={args}, kwargs={kwargs}.")
            return

        future = start_method.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=ray.get_runtime_context().node_id, soft=False)
        ).remote(*args, **kwargs)

        if not is_blocking:
            return
        await future

    async def _run_train_and_rollout(self) -> None:
        """Start the rollout worker (non-blocking) followed by the train worker (blocking)."""
        from aura.trainer.trainer_register.train_register import get_train_method
        from aura.trainer.config_validation.startup import prepare_train_config_for_dispatch

        start_train = get_train_method(train_engine=self.train_engine, work_mode=self.work_mode)
        dispatched_train_config = prepare_train_config_for_dispatch(
            self.train_config,
            self.config_source_map,
            self.config_validation_run_id,
            work_mode=self.work_mode if self.train_engine == "verl" and self.config_validation_run_id else None,
        )

        await self._run_method(
            start_method=start_train,
            is_blocking=True,
            work_mode=self.work_mode,
            train_config=dispatched_train_config,
            rollout_config=self.rollout_config,
            agent_service=self.agent_service,
            infer_service=self.infer_service,
        )

    @public_api(name="fit")
    async def fit(self, *args, **kwargs) -> None:
        """
        Run the full train-and-rollout pipeline.

        Raises:
            Exception: Re-raises any exception from the training pipeline
                after logging.
        """
        try:
            await self._run_train_and_rollout()
        except Exception as exc:
            logger.error(f"Training pipeline failed: {exc}.")
            raise exc
