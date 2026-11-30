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

"""Platform adapters for SkillHub CLI."""

from skillhub.adapters.base import BaseGitAdapter
from skillhub.adapters.github import GitHubAdapter
from skillhub.adapters.gitee import GiteeAdapter
from skillhub.adapters.gitcode import GitCodeAdapter
from skillhub.adapters.factory import AdapterFactory

__all__ = [
    "BaseGitAdapter",
    "GitHubAdapter",
    "GiteeAdapter",
    "GitCodeAdapter",
    "AdapterFactory",
]
