#!/usr/bin/env python3
# coding=utf-8
# -------------------------------------------------------------------------# This file is part of the AgentSDK project.
# Copyright (c) 2026 Huawei Co.,Ltd.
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
import os
import unittest.mock as mock

from aura.base.utils.run_env import (
    CURRENT_PATH,
    ROOT_PATH,
    THIRD_PARTY_PATH,
    MINDSPEED_RL_PATH,
    MINDSPEED_PATH,
    MINDSPEED_LLM_PATH,
    MEGATRON_PATH,
    VLLM_PATH,
    VLLM_ASCEND_PATH,
    RLLM__PATH,
    get_thirty_path,
    get_vllm_version
)


class TestRunEnv:
    def test_path_constants(self):
        """Test that path constants are properly defined."""
        # Verify CURRENT_PATH is an existing directory
        assert os.path.exists(CURRENT_PATH)
        assert os.path.isdir(CURRENT_PATH)

        # Verify other paths are built based on CURRENT_PATH
        assert ROOT_PATH in THIRD_PARTY_PATH
        assert THIRD_PARTY_PATH in MINDSPEED_RL_PATH
        assert THIRD_PARTY_PATH in MINDSPEED_PATH
        assert THIRD_PARTY_PATH in MINDSPEED_LLM_PATH
        assert THIRD_PARTY_PATH in MEGATRON_PATH
        assert THIRD_PARTY_PATH in VLLM_PATH
        assert THIRD_PARTY_PATH in VLLM_ASCEND_PATH
        assert THIRD_PARTY_PATH in RLLM__PATH

    def test_get_thirty_path(self):
        """Test get_thirty_path function."""
        run_env = get_thirty_path()

        # Verify return value structure
        assert isinstance(run_env, dict)
        assert "env_vars" in run_env
        assert isinstance(run_env["env_vars"], dict)
        assert "PYTHONPATH" in run_env["env_vars"]

        # Verify PYTHONPATH contains all necessary paths
        pythonpath = run_env["env_vars"]["PYTHONPATH"]
        assert MINDSPEED_RL_PATH in pythonpath
        assert MINDSPEED_PATH in pythonpath
        assert MINDSPEED_LLM_PATH in pythonpath
        assert MEGATRON_PATH in pythonpath
        assert VLLM_PATH in pythonpath
        assert VLLM_ASCEND_PATH in pythonpath
        assert RLLM__PATH in pythonpath
        assert THIRD_PARTY_PATH in pythonpath
        assert "$PYTHONPATH" in pythonpath

    def test_get_vllm_version_from_environment(self):
        with mock.patch.dict(os.environ, {"VLLM_VERSION": "0.22.1"}):
            assert get_vllm_version() == "0.22.1"

    @mock.patch("aura.base.utils.run_env.version", return_value="0.22.1")
    def test_get_vllm_version_from_installed_package(self, mock_version):
        with mock.patch.dict(os.environ, {"VLLM_VERSION": ""}):
            assert get_vllm_version() == "0.22.1"
        mock_version.assert_called_once_with("vllm")
