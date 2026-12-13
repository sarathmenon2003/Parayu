"""Unit tests for Swiggy Instamart MCP client, allowlist, normalization, and error handling."""

from __future__ import annotations

import os

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp.shared.auth import OAuthToken

from integrations.swiggy.auth import FileTokenStorage
from integrations.swiggy.client import (
    SwiggyInstamartMCPClient,
    classify_tool_safety,
    redact_address_payload,
    redact_sensitive_text,
)
from integrations.swiggy.exceptions import (
    RateLimitError,
    SwiggyTimeoutError,
    TokenExpiredError,
    ToolExecutionError,
    ToolPermissionError,
)
from services.commerce import (
    SwiggyInstamartProvider,
    normalize_addresses_payload,
    normalize_cart_payload,
    normalize_products_payload,
)


os.environ["PARAYU_MEMORY_FILE"] = os.path.join(tempfile.mkdtemp(prefix="parayu-test-"), "memory.json")

class AllowlistAndSafetyTests(unittest.TestCase):
    def test_tool_classification_blocks_checkout_and_payments(self) -> None:
        self.assertEqual(classify_tool_safety("search_products"), "read_only")
        self.assertEqual(classify_tool_safety("get_addresses"), "read_only")
        self.assertEqual(classify_tool_safety("get_cart"), "read_only")
        self.assertEqual(classify_tool_safety("update_cart"), "cart_write")
        self.assertEqual(classify_tool_safety("clear_cart"), "cart_write")
        self.assertEqual(classify_tool_safety("confirm_order"), "blocked")
        self.assertEqual(classify_tool_safety("checkout"), "blocked")
        self.assertEqual(classify_tool_safety("check_payment_status"), "blocked")
        self.assertEqual(classify_tool_safety("delete_address"), "blocked")
        self.assertEqual(classify_tool_safety("unknown_future_tool"), "blocked")

    def test_client_enforces_read_only_default(self) -> None:
        client = SwiggyInstamartMCPClient(allow_cart_mutations=False)
        self.assertEqual(client.assert_tool_allowed("search_products"), "read_only")
        with self.assertRaises(ToolPermissionError):
            client.assert_tool_allowed("update_cart")
        with self.assertRaises(ToolPermissionError):
            client.assert_tool_allowed("confirm_order")

    def test_client_allows_cart_write_only_when_opted_in_and_still_blocks_checkout(self) -> None:
        client = SwiggyInstamartMCPClient(allow_cart_mutations=True)
        self.assertEqual(client.assert_tool_allowed("update_cart"), "cart_write")
        with self.assertRaises(ToolPermissionError):
            client.assert_tool_allowed("checkout")
        with self.assertRaises(ToolPermissionError):
            client.assert_tool_allowed("confirm_order")

    def test_pii_and_token_redaction(self) -> None:
        masked = redact_sensitive_text("Authorization: Bearer secret.jwt.token phone +91 9876543210")
        self.assertNotIn("secret.jwt.token", masked)
        self.assertNotIn("9876543210", masked)

        redacted_addr = redact_address_payload(
            {
                "id": "addr_1",
                "annotation": "Home",
                "addressCategory": "Home",
                "addressTag": "Secret Person Name",
                "area": "Indiranagar",
                "city": "Bengaluru",
                "addressLine": "Flat 402 Secret Street",
                "phoneNumber": "9876543210",
                "lat": 12.9716,
            }
        )
        self.assertEqual(redacted_addr["id"], "addr_1")
        self.assertEqual(redacted_addr["area"], "Indiranagar")
        self.assertEqual(redacted_addr["addressLine"], "[ADDRESS_LINE_REDACTED]")
        self.assertEqual(redacted_addr["phoneNumber"], "[PII_REDACTED]")
        self.assertEqual(redacted_addr["addressTag"], "[PII_REDACTED]")
        self.assertEqual(redacted_addr["lat"], "[GEO_REDACTED]")


class TokenStorageTests(unittest.IsolatedAsyncioTestCase):
    async def test_token_storage_roundtrip_and_redacted_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "tokens.json"
            storage = FileTokenStorage(path)
            await storage.set_tokens(
                OAuthToken(
                    access_token="access-secret-value",
                    refresh_token="refresh-secret-value",
                    expires_in=432000,
                    scope="mcp:tools",
                )
            )
            loaded = await storage.get_tokens()
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded.access_token, "access-secret-value")

            status = storage.get_redacted_status()
            status_json = json.dumps(status)
            self.assertTrue(status["has_access_token"])
            self.assertTrue(status["has_refresh_token"])
            self.assertNotIn("access-secret-value", status_json)
            self.assertNotIn("refresh-secret-value", status_json)

            await storage.clear_tokens()
            self.assertIsNone(await storage.get_tokens())


class ClientErrorAndRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_tokens_raise_in_non_interactive_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            client = SwiggyInstamartMCPClient(
                token_path=str(Path(tmpdir) / "missing.json"),
                interactive_auth=False,
            )
            with self.assertRaises(TokenExpiredError):
                await client.connect()

    async def test_read_only_call_retries_timeout_then_succeeds(self) -> None:
        client = SwiggyInstamartMCPClient(max_read_retries=1, timeout_seconds=1.0)
        ok_result = SimpleNamespace(
            isError=False,
            structuredContent={"products": [{"id": "milk-1", "name": "Amul Milk", "price": 56}]},
            content=[],
        )
        fake_session = SimpleNamespace(call_tool=AsyncMock(side_effect=[TimeoutError(), ok_result]))
        client._session = fake_session  # noqa: SLF001

        parsed = await client.call_tool("search_products", {"query": "milk"})
        self.assertEqual(fake_session.call_tool.await_count, 2)
        self.assertEqual(parsed["products"][0]["id"], "milk-1")

    async def test_cart_write_never_retries_on_failure(self) -> None:
        client = SwiggyInstamartMCPClient(allow_cart_mutations=True, max_read_retries=2, timeout_seconds=1.0)
        fake_session = SimpleNamespace(call_tool=AsyncMock(side_effect=TimeoutError()))
        client._session = fake_session  # noqa: SLF001

        with self.assertRaises(SwiggyTimeoutError):
            await client.call_tool("update_cart", {"items": []})
        self.assertEqual(fake_session.call_tool.await_count, 1)

    async def test_mcp_error_payload_raises_tool_execution_error(self) -> None:
        client = SwiggyInstamartMCPClient(max_read_retries=0)
        err_result = SimpleNamespace(
            isError=True,
            structuredContent=None,
            content=[SimpleNamespace(text="Invalid addressId")],
        )
        client._session = SimpleNamespace(call_tool=AsyncMock(return_value=err_result))  # noqa: SLF001

        with self.assertRaises(ToolExecutionError):
            await client.call_tool("search_products", {"query": "milk"})


class NormalizationTests(unittest.TestCase):
    def test_normalize_products_preserves_none_when_fields_absent(self) -> None:
        products = normalize_products_payload(
            {
                "products": [
                    {
                        "productId": "p-101",
                        "name": "Nandini Toned Milk",
                        "brand": "Nandini",
                        "packSize": "1 L",
                        "mrp": 54,
                        "offerPrice": 52,
                        "inStock": True,
                    },
                    {
                        "productId": "p-102",
                        "name": "Eggs",
                    },
                ]
            }
        )
        self.assertEqual(len(products), 2)
        self.assertEqual(products[0].price_inr, 54.0)
        self.assertEqual(products[0].discounted_price_inr, 52.0)
        self.assertIsNone(products[0].delivery_eta)
        self.assertIsNone(products[1].price_inr)
        self.assertIsNone(products[1].in_stock)

    def test_normalize_addresses_redacts_street_and_extracts_area(self) -> None:
        addresses = normalize_addresses_payload(
            {
                "defaultAddressId": "addr-9",
                "addresses": [
                    {
                        "id": "addr-9",
                        "annotation": "Home",
                        "area": "Indiranagar",
                        "city": "Bengaluru",
                        "addressLine1": "Flat 402 Hidden",
                        "serviceable": True,
                    }
                ],
            }
        )
        self.assertEqual(len(addresses), 1)
        self.assertEqual(addresses[0].address_id, "addr-9")
        self.assertTrue(addresses[0].is_default)
        self.assertEqual(addresses[0].area_summary, "Indiranagar, Bengaluru")

        live_shaped = normalize_addresses_payload(
            {
                "addresses": [
                    {
                        "id": "addr-tvm",
                        "addressCategory": "Other",
                        "addressTag": "Secret Person",
                        "phoneNumber": "9876543210",
                        "addressLine": "Flat 4B, Secret Tower, Secret Road, Paruthikunnu, Thiruvananthapuram, Kerala, India",
                    },
                    {
                        "id": "addr-plk",
                        "addressCategory": "Home",
                        "addressTag": "Family",
                        "addressLine": "House 12, Pallikkara, Pallikkara, Kerala, India",
                    },
                ]
            }
        )
        self.assertEqual(live_shaped[0].area_summary, "Paruthikunnu, Thiruvananthapuram, Kerala")
        self.assertNotIn("Flat 4B", live_shaped[0].area_summary or "")
        self.assertNotIn("Secret", live_shaped[0].area_summary or "")
        self.assertEqual(live_shaped[1].area_summary, "Pallikkara, Kerala")

    def test_normalize_cart_summary_without_inventing_fees(self) -> None:
        cart = normalize_cart_payload(
            {
                "cart": {
                    "items": [
                        {"productId": "p-101", "name": "Nandini Toned Milk", "quantity": 2, "price": 52, "total": 104}
                    ],
                    "bill": {"item_total": 104, "to_pay": 104},
                }
            }
        )
        self.assertEqual(len(cart.items), 1)
        self.assertEqual(cart.subtotal_inr, 104.0)
        self.assertEqual(cart.total_payable_inr, 104.0)
        self.assertIsNone(cart.delivery_fee_inr)
        self.assertIsNone(cart.handling_fee_inr)

    def test_normalize_live_swiggy_variations_and_bill_breakdown(self) -> None:
        products = normalize_products_payload(
            {
                "products": [
                    {
                        "productId": "JVRFLO9JVS",
                        "displayName": "Muralya Whole Milk",
                        "brand": "Muralya",
                        "inStock": True,
                        "variations": [
                            {
                                "spinId": "QXX1AFZTMV",
                                "skuId": "F3PZZXF0H1",
                                "quantityDescription": "1 ltr",
                                "price": {"mrp": 84, "offerPrice": 84, "unitLevelPrice": "8.4/100 ml"},
                                "isInStockAndAvailable": True,
                                "sla": {"value": "13", "unit": "MINS"},
                                "maxQuantity": 20,
                            }
                        ],
                    }
                ]
            }
        )
        self.assertEqual(len(products), 1)
        self.assertEqual(products[0].spin_id, "QXX1AFZTMV")
        self.assertEqual(products[0].sku_id, "F3PZZXF0H1")
        self.assertEqual(products[0].quantity_or_size, "1 ltr")
        self.assertEqual(products[0].price_inr, 84.0)
        self.assertIsNone(products[0].discounted_price_inr)
        self.assertEqual(products[0].delivery_eta, "13 mins")
        self.assertEqual(products[0].max_quantity, 20)

        cart = normalize_cart_payload(
            {
                "selectedAddress": "addr-5",
                "cartTotalAmount": "₹131",
                "items": [
                    {
                        "productId": "Y4S8PXG5OU",
                        "itemName": "Elite Chapati",
                        "itemVariant": "10 Pieces",
                        "quantity": 1,
                        "discountedFinalPrice": 60,
                    }
                ],
                "billBreakdown": {
                    "lineItems": [
                        {"label": "Item Total", "value": "₹60.00"},
                        {"label": "Handling Fee", "value": "₹12.00"},
                        {"label": "Delivery Partner Fee", "value": "FREE"},
                        {"label": "Small Cart Fee", "value": "₹23.60"},
                    ],
                    "toPay": {"label": "To Pay", "value": "₹131"},
                },
            }
        )
        self.assertEqual(cart.items[0].name, "Elite Chapati")
        self.assertEqual(cart.items[0].quantity_or_size, "10 Pieces")
        self.assertEqual(cart.subtotal_inr, 60.0)
        self.assertEqual(cart.delivery_fee_inr, 0.0)
        self.assertEqual(cart.handling_fee_inr, 12.0)
        self.assertEqual(cart.extra_charges_inr["Small Cart Fee"], 23.6)
        self.assertEqual(cart.total_payable_inr, 131.0)
        self.assertEqual(cart.selected_address_id, "addr-5")


class ProviderSchemaMappingTests(unittest.IsolatedAsyncioTestCase):
    async def test_provider_maps_discovered_schema_arguments(self) -> None:
        client = SwiggyInstamartMCPClient()
        client.call_tool = AsyncMock(  # type: ignore[method-assign]
            side_effect=[
                {"addresses": [{"id": "addr-1", "city": "Bengaluru", "default": True}]},
                {"products": []},
            ]
        )
        client.discover_tools = AsyncMock(  # type: ignore[method-assign]
            return_value=[
                SimpleNamespace(
                    name="get_addresses",
                    description="",
                    input_schema={"properties": {"page": {"type": "number"}}},
                    required_params=[],
                    optional_params=["page"],
                    safety_level="read_only",
                ),
                SimpleNamespace(
                    name="search_products",
                    description="",
                    input_schema={"properties": {"query": {"type": "string"}, "selectedAddressId": {"type": "string"}}},
                    required_params=["query", "selectedAddressId"],
                    optional_params=[],
                    safety_level="read_only",
                ),
            ]
        )
        provider = SwiggyInstamartProvider(client)
        await provider.discover_tools()
        products = await provider.search_products("brown bread")
        self.assertEqual(products, [])
        client.call_tool.assert_any_await(
            "search_products",
            {"query": "brown bread", "selectedAddressId": "addr-1"},
        )

    async def test_prepare_cart_preserves_existing_items_and_requires_opt_in(self) -> None:
        client_ro = SwiggyInstamartMCPClient(allow_cart_mutations=False)
        client_ro.call_tool = AsyncMock(  # type: ignore[method-assign]
            side_effect=[
                {"addresses": [{"id": "addr-1", "default": True}]},
                {"items": [{"spinId": "SPIN_OLD", "skuId": "SKU_OLD", "quantity": 1}]},
                ToolPermissionError("blocked"),
            ]
        )
        # Ensure real assert_tool_allowed still blocks when not mocked:
        with self.assertRaises(ToolPermissionError):
            client_ro.assert_tool_allowed("update_cart")

        client_rw = SwiggyInstamartMCPClient(allow_cart_mutations=True)
        client_rw.call_tool = AsyncMock(  # type: ignore[method-assign]
            side_effect=[
                {"addresses": [{"id": "addr-1", "default": True}]},
                {"items": [{"spinId": "SPIN_OLD", "skuId": "SKU_OLD", "quantity": 1}]},
                {
                    "selectedAddress": "addr-1",
                    "items": [
                        {"productId": "OLD", "itemName": "Elite Chapati", "quantity": 1, "discountedFinalPrice": 60},
                        {"productId": "NEW", "itemName": "Milma Milk", "quantity": 1, "discountedFinalPrice": 75},
                    ],
                    "billBreakdown": {"toPay": {"value": "₹135"}},
                },
            ]
        )
        provider = SwiggyInstamartProvider(client_rw)
        summary = await provider.prepare_cart(
            [{"spinId": "SPIN_NEW", "skuId": "SKU_NEW", "quantity": 1}],
            preserve_existing=True,
        )
        self.assertEqual(len(summary.items), 2)
        self.assertEqual(summary.total_payable_inr, 135.0)
        client_rw.call_tool.assert_any_await(
            "update_cart",
            {
                "selectedAddressId": "addr-1",
                "items": [
                    {"spinId": "SPIN_OLD", "quantity": 1, "skuId": "SKU_OLD"},
                    {"spinId": "SPIN_NEW", "quantity": 1, "skuId": "SKU_NEW"},
                ],
            },
        )


if __name__ == "__main__":
    unittest.main()
