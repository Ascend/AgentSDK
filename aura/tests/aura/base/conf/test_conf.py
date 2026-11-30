#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
-------------------------------------------------------------------------
This file is part of the AgentSDK project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

AgentSDK is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import os
import pytest
from unittest.mock import patch

from aura.base.conf.conf import AgenticRLConf


class TestAgenticRLConf:
    """
    Tests for AgenticRLConf class.

    Covers:
      - Configuration loading from string and environment variable
      - Configuration filtering based on whitelist keys
      - Various input scenarios (empty, None, nested structures)
    """

    @pytest.fixture(autouse=True)
    def setup_teardown(self):
        """
        Save and restore environment variable around each test.
        """
        original_env = os.environ.get(AgenticRLConf.CONF_ENV)
        original_source_maps = os.environ.get(AgenticRLConf.SOURCE_MAPS_ENV)
        original_compressed_env = os.environ.get(AgenticRLConf.COMPRESSED_CONF_ENV)
        original_compressed_source_maps = os.environ.get(AgenticRLConf.COMPRESSED_SOURCE_MAPS_ENV)
        yield
        if original_env is not None:
            os.environ[AgenticRLConf.CONF_ENV] = original_env
        elif AgenticRLConf.CONF_ENV in os.environ:
            del os.environ[AgenticRLConf.CONF_ENV]
        if original_source_maps is not None:
            os.environ[AgenticRLConf.SOURCE_MAPS_ENV] = original_source_maps
        elif AgenticRLConf.SOURCE_MAPS_ENV in os.environ:
            del os.environ[AgenticRLConf.SOURCE_MAPS_ENV]
        if original_compressed_env is not None:
            os.environ[AgenticRLConf.COMPRESSED_CONF_ENV] = original_compressed_env
        else:
            os.environ.pop(AgenticRLConf.COMPRESSED_CONF_ENV, None)
        if original_compressed_source_maps is not None:
            os.environ[AgenticRLConf.COMPRESSED_SOURCE_MAPS_ENV] = original_compressed_source_maps
        else:
            os.environ.pop(AgenticRLConf.COMPRESSED_SOURCE_MAPS_ENV, None)

    @patch('aura.base.conf.conf.logger')
    def test_load_config_with_env_variable(self, mock_logger):
        """
        Test loading configuration from environment variable.
        """
        conf_str = '''{
            "agentic_ai": {
                "model": "env_model"
            }
        }'''
        os.environ[AgenticRLConf.CONF_ENV] = conf_str

        conf = AgenticRLConf.load_config()
        assert conf.agentic_ai.model == "env_model"
        mock_logger.debug.assert_called_once()

    def test_load_config_source_maps(self):
        os.environ[AgenticRLConf.SOURCE_MAPS_ENV] = """
train-a:
  train_config.trainer.device: user_explicit
"""

        source_maps = AgenticRLConf.load_config_source_maps()

        assert source_maps == {
            "train-a": {"train_config.trainer.device": "user_explicit"},
        }

    def test_missing_config_source_maps_returns_empty_mapping(self):
        os.environ.pop(AgenticRLConf.SOURCE_MAPS_ENV, None)

        assert AgenticRLConf.load_config_source_maps() == {}

    def test_load_config_from_compressed_environment(self):
        conf_str = "agentic_ai:\n  model: compressed_model\n"
        os.environ[AgenticRLConf.CONF_ENV] = "invalid: plain fallback must not win"
        os.environ[AgenticRLConf.COMPRESSED_CONF_ENV] = AgenticRLConf.encode_env_payload(conf_str)

        conf = AgenticRLConf.load_config()

        assert conf.agentic_ai.model == "compressed_model"

    def test_load_source_maps_from_compressed_environment(self):
        source_maps = "train-a:\n  train_config.trainer.device: user_explicit\n"
        os.environ[AgenticRLConf.COMPRESSED_SOURCE_MAPS_ENV] = AgenticRLConf.encode_env_payload(source_maps)

        assert AgenticRLConf.load_config_source_maps() == {
            "train-a": {"train_config.trainer.device": "user_explicit"},
        }

    def test_large_runtime_payload_compresses_below_environment_limit(self):
        payload = "train_config:\n" + "  repeated_value: abcdefghijklmnopqrstuvwxyz\n" * 10000

        encoded = AgenticRLConf.encode_env_payload(payload)
        AgenticRLConf.validate_env_entry_size(AgenticRLConf.COMPRESSED_CONF_ENV, encoded)

        assert AgenticRLConf.decode_env_payload(encoded) == payload

    def test_oversized_compressed_environment_entry_is_rejected(self):
        with pytest.raises(ValueError, match="must be smaller"):
            AgenticRLConf.validate_env_entry_size(
                AgenticRLConf.COMPRESSED_CONF_ENV,
                "x" * AgenticRLConf.MAX_ENV_ENTRY_BYTES,
            )
