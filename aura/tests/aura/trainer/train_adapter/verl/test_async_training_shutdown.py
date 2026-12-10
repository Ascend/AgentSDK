# SPDX-License-Identifier: Apache-2.0 OR MulanPSL-2.0
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
"""Exercise end-of-training validation and completion without NPU workers."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from aura.trainer.train_adapter.verl.full_async.full_async_trainer import (
    FullyAsyncTrainer,
    TrainingStopException,
)


def test_training_completion_calls_synchronous_validation():
    trainer_class = FullyAsyncTrainer.__ray_metadata__.modified_class
    trainer = object.__new__(trainer_class)
    trainer.global_steps = 0
    trainer.current_param_version = 2
    trainer.local_trigger_step = 1
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(test_freq=1000))
    trainer.progress_bar = Mock()
    trainer.controller = Mock()
    trainer._load_checkpoint = Mock()
    trainer.fit_step = AsyncMock(side_effect=TrainingStopException())
    trainer._fit_update_weights = AsyncMock()
    trainer._fit_validate = Mock(return_value=None)
    trainer._fit_save_checkpoint = Mock()

    asyncio.run(trainer.fit())

    trainer._fit_update_weights.assert_awaited_once_with()
    trainer._fit_validate.assert_called_once_with()
    trainer._fit_save_checkpoint.assert_called_once_with(force=True)
    trainer.controller.finish_training.assert_called_once_with()
    trainer.progress_bar.close.assert_called_once_with()
