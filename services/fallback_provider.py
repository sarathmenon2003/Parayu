"""Automatic Swiggy Instamart -> MockGroceryProvider fallback wrapper.

Ensures elderly users and live demos never hit a dead end when Swiggy Instamart
MCP authentication is missing, expired, or temporarily unavailable.
"""

from __future__ import annotations

import logging
from typing import Any

from integrations.swiggy.client import redact_sensitive_text
from integrations.swiggy.exceptions import SwiggyMCPError
from integrations.swiggy.models import (
    NormalizedAddress,
    NormalizedCartSummary,
    NormalizedProduct,
)
from services.commerce import SwiggyInstamartProvider
from services.mock_provider import MockGroceryProvider

logger = logging.getLogger(__name__)


class FallbackCommerceProvider:
    """Routes commerce calls to Swiggy Instamart first, falling back cleanly to MockGroceryProvider."""

    def __init__(
        self,
        primary: SwiggyInstamartProvider | None,
        fallback: MockGroceryProvider | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback or MockGroceryProvider()
        self.using_fallback: bool = primary is None
        self.fallback_reason: str | None = None

    @property
    def active_provider_name(self) -> str:
        return "mock" if self.using_fallback else "instamart"

    async def activate_fallback(self, reason: str) -> None:
        redacted = redact_sensitive_text(reason)
        if not self.using_fallback:
            logger.warning("[Parayu] Switching commerce provider to local fallback: %s", redacted)
        self.using_fallback = True
        self.fallback_reason = redacted
        if self.primary is not None:
            try:
                await self.primary.close()
            except Exception:
                pass

    async def initialize(self) -> list[NormalizedAddress]:
        """Connect to primary provider if configured; automatically fall back to mock on SwiggyMCPError."""
        if self.primary is None or self.using_fallback:
            self.using_fallback = True
            return await self.fallback.get_addresses()
        try:
            await self.primary.client.connect()
            await self.primary.discover_tools()
            return await self.primary.get_addresses()
        except SwiggyMCPError as exc:
            await self.activate_fallback(str(exc))
            return await self.fallback.get_addresses()

    async def get_addresses(self) -> list[NormalizedAddress]:
        if self.using_fallback or self.primary is None:
            return await self.fallback.get_addresses()
        try:
            return await self.primary.get_addresses()
        except SwiggyMCPError as exc:
            await self.activate_fallback(str(exc))
            return await self.fallback.get_addresses()

    async def search_products(
        self,
        query: str,
        *,
        address_id: str | None = None,
    ) -> list[NormalizedProduct]:
        if self.using_fallback or self.primary is None:
            return await self.fallback.search_products(query, address_id=address_id)
        try:
            return await self.primary.search_products(query, address_id=address_id)
        except SwiggyMCPError as exc:
            await self.activate_fallback(str(exc))
            return await self.fallback.search_products(query, address_id=address_id)

    async def get_cart(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        if self.using_fallback or self.primary is None:
            return await self.fallback.get_cart(address_id=address_id)
        try:
            return await self.primary.get_cart(address_id=address_id)
        except SwiggyMCPError as exc:
            await self.activate_fallback(str(exc))
            return await self.fallback.get_cart(address_id=address_id)

    async def get_cart_summary(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        return await self.get_cart(address_id=address_id)

    async def close(self) -> None:
        if self.primary is not None:
            try:
                await self.primary.close()
            except Exception:
                pass
        await self.fallback.close()
