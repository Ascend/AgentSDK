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

"""Security-related Pydantic models."""

from datetime import datetime
from typing import List
from pydantic import BaseModel, Field


class SandboxOptions(BaseModel):
    """Sandbox execution options."""

    read_only_dirs: List[str] = Field(default_factory=list)
    write_dirs: List[str] = Field(default_factory=list)
    network: bool = False
    timeout: int = 300  # seconds
    memory_limit: int = 512  # MB


class SandboxResult(BaseModel):
    """Sandbox execution result."""

    exit_code: int
    stdout: str
    stderr: str
    duration: float


class InstallEvent(BaseModel):
    """Installation audit event."""

    timestamp: datetime
    skill: str
    version: str
    source: str
    repository: str
    ref: str
    checksum: str
    success: bool
