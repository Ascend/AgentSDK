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

"""Credential manager interface."""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import List, Optional

from skillhub.models.credential import TokenInfo, TokenValidation


class CredentialManager(ABC):
    """Manages authentication credentials."""

    @abstractmethod
    async def store_token(
        self,
        platform: str,
        token: str,
        token_type: str = "pat",
        expires_at: Optional[datetime] = None,
        scopes: Optional[List[str]] = None,
    ) -> None:
        """Store authentication token."""
        pass

    @abstractmethod
    async def get_token(self, platform: str) -> Optional[str]:
        """Get stored token."""
        pass

    @abstractmethod
    async def remove_token(self, platform: str) -> None:
        """Remove stored token."""
        pass

    @abstractmethod
    async def list_tokens(self) -> List[TokenInfo]:
        """List stored tokens."""
        pass

    @abstractmethod
    async def validate_token(self, platform: str, token: str) -> TokenValidation:
        """Validate token."""
        pass

    @abstractmethod
    def is_secure_storage_available(self) -> bool:
        """Check if secure storage is available."""
        pass
