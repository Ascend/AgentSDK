# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Streaming configuration helpers, independent of training/runtime imports."""

from collections.abc import Mapping


# Each queued batch retains its payload and a copy of the reader state.
# Cap the queue depth to bound how many of these can occupy host memory.
MAX_PREFETCH_BATCHES = 8


def option(config, key, default=None):
    """Read either a configuration mapping or a backend configuration object."""
    return config.get(key, default) if isinstance(config, Mapping) else getattr(config, key, default)


def streaming_options(config):
    return option(config, "data_loader", None) or config


def streaming_enabled(config):
    return option(streaming_options(config), "streaming", False) is True


def validate_delivery_id(delivery, message="Invalid streaming delivery ID"):
    """Validate the shared wire format without changing either endpoint's state."""
    if (not isinstance(delivery, dict) or set(delivery) != {"stream", "sequence"}
            or not isinstance(delivery["stream"], str)
            or type(delivery["sequence"]) is not int or delivery["sequence"] < 1):
        raise ValueError(message)


def set_option(config, key, value):
    if isinstance(config, dict):
        config[key] = value
    elif isinstance(config, Mapping):
        from omegaconf import open_dict, read_write

        with open_dict(config), read_write(config):
            setattr(config, key, value)
    else:
        setattr(config, key, value)
