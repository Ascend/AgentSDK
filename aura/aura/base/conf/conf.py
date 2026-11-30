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

import base64
import gzip
import os

from omegaconf import OmegaConf

from aura.base.log.loggers import Loggers

logger = Loggers(__name__).get_logger()


class AgenticRLConf:
    CONF_ENV: str = "AURA_CONF"
    SOURCE_MAPS_ENV: str = "AURA_CONFIG_SOURCE_MAPS"
    COMPRESSED_CONF_ENV: str = "AURA_CONF_GZIP_B64"
    COMPRESSED_SOURCE_MAPS_ENV: str = "AURA_CONFIG_SOURCE_MAPS_GZIP_B64"
    MAX_ENV_ENTRY_BYTES: int = 128 * 1024

    @staticmethod
    def encode_env_payload(payload: str) -> str:
        """Compress a runtime payload so Ray workers can safely receive large configs."""
        if not isinstance(payload, str):
            raise TypeError("Runtime environment payload must be a string")
        compressed = gzip.compress(payload.encode("utf-8"), mtime=0)
        return base64.b64encode(compressed).decode("ascii")

    @staticmethod
    def decode_env_payload(payload: str) -> str:
        """Decode a payload produced by :meth:`encode_env_payload`."""
        if not isinstance(payload, str):
            raise TypeError("Compressed runtime environment payload must be a string")
        try:
            compressed = base64.b64decode(payload.encode("ascii"), validate=True)
            return gzip.decompress(compressed).decode("utf-8")
        except (ValueError, UnicodeError, OSError, EOFError) as exc:
            raise ValueError("Invalid gzip/Base64 runtime environment payload") from exc

    @classmethod
    def validate_env_entry_size(cls, name: str, value: str) -> None:
        """Fail before Ray startup if one environment entry cannot be executed on Linux."""
        entry_size = len(name.encode("utf-8")) + len(value.encode("utf-8")) + 2
        if entry_size >= cls.MAX_ENV_ENTRY_BYTES:
            raise ValueError(
                f"Compressed runtime environment entry {name} is {entry_size} bytes; "
                f"it must be smaller than {cls.MAX_ENV_ENTRY_BYTES} bytes"
            )

    @classmethod
    def _load_env_payload(cls, plain_name: str, compressed_name: str) -> str | None:
        compressed_payload = os.environ.get(compressed_name)
        if compressed_payload:
            return cls.decode_env_payload(compressed_payload)
        return os.environ.get(plain_name)

    @classmethod
    def load_config(cls):
        conf_str = cls._load_env_payload(cls.CONF_ENV, cls.COMPRESSED_CONF_ENV)
        if not conf_str:
            logger.warning(
                f"Environment variables {cls.CONF_ENV} and {cls.COMPRESSED_CONF_ENV} are empty."
            )
            return OmegaConf.create({})

        # Load the original complete configuration
        conf = OmegaConf.create(conf_str)

        logger.debug(f"AgenticRLConf: {conf}")

        return conf

    @classmethod
    def load_config_source_maps(cls) -> dict:
        """Load per-training-instance configuration provenance."""
        source_maps_str = cls._load_env_payload(
            cls.SOURCE_MAPS_ENV,
            cls.COMPRESSED_SOURCE_MAPS_ENV,
        )
        if not source_maps_str:
            return {}

        source_maps = OmegaConf.to_container(OmegaConf.create(source_maps_str), resolve=True)
        if not isinstance(source_maps, dict):
            raise TypeError(f"Environment variable {cls.SOURCE_MAPS_ENV} must contain a mapping")
        return source_maps
