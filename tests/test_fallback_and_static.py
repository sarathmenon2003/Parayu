"""Unit tests for MockGroceryProvider, FallbackCommerceProvider, and static asset serving."""

from __future__ import annotations

import os
import tempfile

import unittest

from aiohttp.test_utils import TestClient, TestServer

import server
from integrations.swiggy.exceptions import TokenExpiredError
from services.fallback_provider import FallbackCommerceProvider
from services.mock_provider import MockGroceryProvider


os.environ["PARAYU_MEMORY_FILE"] = os.path.join(tempfile.mkdtemp(prefix="parayu-test-"), "memory.json")

class _FailingPrimaryProvider:
    async def get_addresses(self):
        raise TokenExpiredError("Swiggy session expired")

    async def search_products(self, query: str, *, address_id: str | None = None):
        raise TokenExpiredError("Swiggy session expired")

    async def get_cart(self, *, address_id: str | None = None):
        raise TokenExpiredError("Swiggy session expired")

    async def close(self) -> None:
        return None


class FallbackAndStaticTests(unittest.IsolatedAsyncioTestCase):
    async def test_mock_provider_searches_malayalam_and_returns_normalized_products(self) -> None:
        provider = MockGroceryProvider()
        results = await provider.search_products("paal")
        self.assertTrue(len(results) >= 1)
        self.assertTrue(any("Milk" in p.name for p in results))

    async def test_fallback_provider_switches_to_mock_when_instamart_fails(self) -> None:
        primary = _FailingPrimaryProvider()
        wrapper = FallbackCommerceProvider(primary=primary)  # type: ignore[arg-type]
        self.assertFalse(wrapper.using_fallback)

        results = await wrapper.search_products("bread")
        self.assertTrue(wrapper.using_fallback)
        self.assertEqual(wrapper.active_provider_name, "mock")
        self.assertTrue(len(results) >= 1)
        self.assertTrue(any("Bread" in p.name for p in results))

    async def test_server_serves_index_and_split_static_assets(self) -> None:
        async with TestClient(TestServer(server.create_app())) as client:
            for path in (
                "/",
                "/static/styles.css",
                "/static/js/audio.js",
                "/static/js/cart.js",
                "/static/js/call.js",
                "/api/status",
            ):
                resp = await client.get(path)
                self.assertEqual(resp.status, 200, f"{path} returned {resp.status}")


if __name__ == "__main__":
    unittest.main()
