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
"""Verify strict startup rejects stuck I/O and the process can exit."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap


def test_pre_ray_timeout_rejects_config_and_python_exits_with_stuck_io():
    # Never release this Event. A ThreadPoolExecutor implementation would hang
    # at interpreter shutdown even after validate_preflight_config raises.
    source = textwrap.dedent('''
        from threading import Event
        from aura.trainer.config_validation import ConfigValidationError, RuleRegistry, ValidationRule
        from aura.trainer.config_validation import startup

        class StuckRule(ValidationRule):
            rule_id = "paths.stuck_nfs"
            scopes = frozenset({"paths"})
            io_bound = True

            def validate(self, context):
                Event().wait()

        registry = RuleRegistry()
        registry.register(StuckRule())
        startup.build_default_registry = lambda: registry
        try:
            startup.validate_preflight_config(
                {"config_validation": {"io_timeout": 0.1}}, work_mode="one_step_off",
            )
        except ConfigValidationError as error:
            assert [issue.rule_id for issue in error.report.issues] == ["paths.stuck_nfs.timeout"]
            print("pre_ray_timeout_reported", flush=True)
            raise SystemExit(3)
        raise AssertionError("Strict startup must reject an incomplete filesystem check")
    ''')
    env = os.environ.copy()
    root = Path(__file__).resolve().parents[4]
    env["PYTHONPATH"] = str(root) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    result = subprocess.run([sys.executable, "-c", source], env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 3, result.stdout + result.stderr
    assert "pre_ray_timeout_reported" in result.stdout
    assert "paths.stuck_nfs" in result.stderr
