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

"""Utility functions for SkillHub CLI."""

from skillhub.utils.semver import parse_version, compare_versions, satisfies_version
from skillhub.utils.checksum import compute_checksum, verify_checksum
from skillhub.utils.archive import extract_archive, create_archive
from skillhub.utils.http import HttpClient
from skillhub.utils.logger import setup_logger

__all__ = [
    "parse_version",
    "compare_versions",
    "satisfies_version",
    "compute_checksum",
    "verify_checksum",
    "extract_archive",
    "create_archive",
    "HttpClient",
    "setup_logger",
]
