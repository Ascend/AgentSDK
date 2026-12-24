# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
# Licensed under the Mulan PSL v2. See LICENSE for details.
"""Run real dependencies outside the legacy suites' shared mock registry."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture
def run_python():
    def run(source, *args, prelude="", timeout=45, inherit_pythonpath=False, env_overrides=None):
        environment = os.environ.copy()
        paths = [str(Path(__file__).resolve().parents[2])]
        if inherit_pythonpath:
            paths.append(environment.get("PYTHONPATH", ""))
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, paths))
        environment.update(env_overrides or {})
        result = subprocess.run(
            [sys.executable, "-c", prelude + source, *map(str, args)],
            env=environment, capture_output=True, text=True, timeout=timeout,
        )
        assert result.returncode == 0, result.stdout + result.stderr

    return run
