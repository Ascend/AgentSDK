# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Keep the separated trainer and rollout on the same input sampling contract."""

import copy

from aura.data_manager.streaming_config import option, set_option, streaming_enabled


def data_optimized(config):
    value = option(config.extras, "data_optimized", False)
    if type(value) is not bool:
        raise ValueError("extras.data_optimized must be a boolean")
    return value


def synchronize_data_mode(train_config, rollout_config):
    """Validate before either service starts; old configs still default to false.

    The existing public rollout option remains accepted. An explicitly set
    trainer option must agree, so a pre-expanded source is never expanded again
    because one side silently used its default.
    """
    rollout_mode = option(rollout_config, "data_optimized", False)
    if type(rollout_mode) is not bool:
        raise ValueError("rollout_config.data_optimized must be a boolean")
    trainer_mode = option(train_config.extras, "data_optimized", None)
    if trainer_mode is not None and (type(trainer_mode) is not bool or trainer_mode != rollout_mode):
        raise ValueError("extras.data_optimized must match rollout_config.data_optimized")
    set_option(train_config.extras, "data_optimized", rollout_mode)
    return rollout_mode


def optimized_controller_dataloader(config, validate_num_samples, consumed_train_samples, *, resume_step=None, resume_state=None, tokenizer=None):
    """Adapt the original grouped factory to TrainController's tuple interface."""
    if streaming_enabled(config):
        from aura.data_manager.streaming_prompt_loader import build_streaming_dataloader

        return build_streaming_dataloader(config, consumed_train_samples, grouped=True, resume_step=resume_step, resume_state=resume_state, tokenizer=tokenizer)
    from aura.trainer.train_adapter.mindspeed_rl.one_step_off_policy.train_dataloader import (
        optimize_train_dataloader,
    )

    if not option(config, "data_path"):
        path = option(config, "train_data_path")
        if not path:
            raise ValueError("Optimized indexed input requires data_path or train_data_path")
        config = copy.copy(config)
        set_option(config, "data_path", path)
    result = optimize_train_dataloader(
        config, validate_num_samples, consumed_train_samples, resume_step=resume_step,
    )
    # The streaming factory already returns the controller tuple; the original
    # MindSpeed indexed factory returns only its train iterator.
    return result if isinstance(result, tuple) and len(result) == 3 else (result, None, None)


def default_controller_dataloader(config, validate_num_samples, consumed_train_samples, *, resume_step=None, resume_state=None, tokenizer=None):
    """Stream directly; only indexed input/validation needs the MindSpeed adapter."""
    if streaming_enabled(config) and not option(config, "test_data_path"):
        from aura.data_manager.streaming_prompt_loader import build_streaming_dataloader

        return build_streaming_dataloader(config, consumed_train_samples, resume_step=resume_step, resume_state=resume_state, tokenizer=tokenizer)
    from aura.trainer.train_adapter.mindspeed_rl.utils.default_train_dataloader import default_train_dataloader

    return default_train_dataloader(config, validate_num_samples, consumed_train_samples, resume_step=resume_step, resume_state=resume_state, tokenizer=tokenizer)


def controller_dataloader(config):
    return optimized_controller_dataloader if data_optimized(config) else default_controller_dataloader
