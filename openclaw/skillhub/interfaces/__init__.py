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

"""Abstract base classes and interfaces for SkillHub CLI."""

from skillhub.interfaces.adapter import GitPlatformAdapter
from skillhub.interfaces.source_manager import SourceManager
from skillhub.interfaces.skill_resolver import SkillResolver
from skillhub.interfaces.install_engine import InstallEngine
from skillhub.interfaces.cache_manager import CacheManager
from skillhub.interfaces.security_manager import SecurityManager
from skillhub.interfaces.credential_manager import CredentialManager

__all__ = [
    "GitPlatformAdapter",
    "SourceManager",
    "SkillResolver",
    "InstallEngine",
    "CacheManager",
    "SecurityManager",
    "CredentialManager",
]
