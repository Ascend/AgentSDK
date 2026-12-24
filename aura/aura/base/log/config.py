# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Create configuration snapshots suitable for logs and experiment trackers."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import re
from urllib.parse import urlsplit, urlunsplit


def redact_config(config):
    """Copy configuration without resolving interpolations or exposing secrets.

    Remote storage options can contain arbitrary provider-specific credentials,
    including HTTP headers, so hide that entire subtree. Never mutate the actual
    configuration used to connect to storage or initialize the trainer.
    """
    def sensitive(key):
        key = re.sub(r"[^a-z0-9]+", "_", str(key).lower())
        return key == "storage_options" or any(
            part in {"key", "secret", "token", "password", "passwd", "credential", "credentials",
                     "authorization", "cookie", "cookies"}
            for part in key.split("_")
        )

    # OmegaConf.to_container(resolve=False) avoids evaluating env resolvers at
    # logging time. DictConfig otherwise resolves values during iteration.
    from omegaconf import OmegaConf

    if OmegaConf.is_config(config):
        config = OmegaConf.to_container(config, resolve=False)
    if isinstance(config, Mapping):
        return {key: "<redacted>" if sensitive(key) else redact_config(value)
                for key, value in config.items()}
    if is_dataclass(config) and not isinstance(config, type):
        return {field.name: "<redacted>" if sensitive(field.name) else redact_config(getattr(config, field.name))
                for field in fields(config)}
    if isinstance(config, (tuple, list)):
        return [redact_config(value) for value in config]
    if isinstance(config, str):
        if "://" in config:
            try:
                url = urlsplit(config)
                return urlunsplit((url.scheme, url.netloc.rsplit("@", 1)[-1], url.path, "", ""))
            except ValueError:
                return "<redacted URL>"
        return config
    if config is None or isinstance(config, (bool, int, float)):
        return config
    # Unknown configuration objects may have unsafe repr implementations.
    return f"<{type(config).__name__}>"
