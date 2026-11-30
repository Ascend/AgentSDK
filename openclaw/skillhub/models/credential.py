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

"""Credential-related Pydantic models."""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field

from skillhub.models.repository import RateLimit


class TokenInfo(BaseModel):
    """Token information."""

    platform: str
    type: str  # 'pat' | 'oauth' | 'app'
    has_token: bool
    expires_at: Optional[datetime] = None
    scopes: List[str] = Field(default_factory=list)


class TokenValidation(BaseModel):
    """Token validation result."""

    valid: bool
    scopes: List[str]
    rate_limit: Optional[RateLimit] = None
    message: Optional[str] = None
