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

"""SkillHub CLI - Decentralized skill management."""

__version__ = "0.1.0"

# Import submodules for proper package structure
from skillhub import config
from skillhub import models
from skillhub import adapters
from skillhub import services
from skillhub import interfaces
from skillhub import exceptions
from skillhub import utils

__all__ = [
    "__version__",
    "config",
    "models",
    "adapters",
    "services",
    "interfaces",
    "exceptions",
    "utils",
]
