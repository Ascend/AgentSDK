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

"""Cache-related Pydantic models."""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field


class CacheOptions(BaseModel):
    """Cache options."""

    ttl: Optional[int] = None  # seconds
    tags: List[str] = Field(default_factory=list)
    immutable: bool = False


class CacheStats(BaseModel):
    """Cache statistics."""

    size: int
    hit_rate: float
    miss_rate: float
    total_size: int  # bytes
    oldest_entry: Optional[datetime] = None
    newest_entry: Optional[datetime] = None
