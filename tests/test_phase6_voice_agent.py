"""Comprehensive tests for Phase 6 LiveKit voice agent, session state, ranking, UI sync, and safety."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import agent as agent_module
import mock_store
import server as server_module
from aiohttp.test_utils import AioHTTPTestCase
from integrations.swiggy.client import SwiggyInstamartMCPClient
from integrations.swiggy.exceptions import (
    ConcurrentCartModificationError,
    SwiggyTimeoutError,
    ToolPermissionError,
)
from integrations.swiggy.models import NormalizedAddress, NormalizedCartItem, NormalizedCartSummary, NormalizedProduct
from services.commerce import SwiggyInstamartProvider
from services.search_ranker import (
    analyze_search_conversation_guidance,
    filter_and_rank_products,
    normalize_multilingual_query,
    parse_pack_measure,
)
from services.session_state import CommerceSessionState


def _make_product(
    pid: str,
    name: str,
    *,
    brand: str = "Brand",
    size: str = "1 ltr",
    price: float = 80.0,
    offer: float | None = None,
    in_stock: bool = True,
    spin: str | None = None,
    sku: str | None = None,
) -> NormalizedProduct:
    return NormalizedProduct(
        product_id=pid,
        name=name,
        brand=brand,
        quantity_or_size=size,
        price_inr=price,
        discounted_price_inr=offer,
        in_stock=in_stock,
        delivery_eta="13 mins",
        spin_id=spin or f"SPIN_{pid}",
        sku_id=sku or f"SKU_{pid}",
    )


class SearchRankerAndMultilingualTests(unittest.TestCase):
    def test_malayalam_and_mixed_queries_normalize_accurately(self) -> None:
        self.assertIn("milk", normalize_multilingual_query("Enikku oru litre paal venam"))
        self.assertIn("6 eggs", normalize_multilingual_query("aaru mutta"))
        self.assertIn("cheapest", normalize_multilingual_query("vila kuranja brown bread"))

    def test_package_quantity_conversion_and_ranking(self) -> None:
        val, dim = parse_pack_measure("500 ml x 2")
        self.assertEqual((val, dim), (1000.0, "volume"))
        val2, dim2 = parse_pack_measure("1 ltr")
        self.assertEqual((val2, dim2), (1000.0, "volume"))

        products = [
            _make_product("p1", "Amul Skimmed Milk", brand="Amul", size="1 ltr x 12", price=1056.0),
            _make_product("p2", "Muralya Whole Milk", brand="Muralya", size="1 ltr", price=84.0),
            _make_product("p3", "Milma Milk", brand="Milma", size="500 ml x 2", price=76.0),
        ]
        ranked, intent, brand_ok = filter_and_rank_products("1 litre milk", products)
        self.assertTrue(brand_ok)
        self.assertEqual(intent.target_quantity_base, 1000.0)
        self.assertEqual(ranked[0].product_id, "p3")

    def test_unavailable_brand_flagged_without_silent_substitution(self) -> None:
        products = [_make_product("p1", "Milma Whole Milk", brand="Milma", size="1 ltr", price=75.0)]
        ranked, intent, brand_ok = filter_and_rank_products("Amul 1 litre milk", products)
        self.assertEqual(intent.requested_brand, "amul")
        self.assertFalse(brand_ok)
        self.assertEqual(len(ranked), 1)

    def test_fuzzy_noise_filtered_out(self) -> None:
        products = [
            _make_product("b1", "Yelakki Banana", brand="Fresh", size="7 Pieces", price=62.0),
            _make_product("a1", "Royal Gala Apple", brand="Fresh", size="2 Pieces", price=119.0),
        ]
        ranked, _, _ = filter_and_rank_products("bananas", products)
        self.assertEqual([p.product_id for p in ranked], ["b1"])

    def test_broad_bread_and_vegetable_queries_keep_variety_and_guidance(self) -> None:
        breads = [
            _make_product("w1", "Modern White Bread", brand="Modern", size="400 g", price=42.0),
            _make_product("w2", "Elite White Milk Bread", brand="Elite", size="400 g", price=45.0),
            _make_product("w3", "Classic White Sandwich Bread", brand="Britannia", size="400 g", price=48.0),
            _make_product("h1", "Britannia Whole Wheat Brown Bread", brand="Britannia", size="400 g", price=55.0),
            _make_product("h2", "Modern Multigrain Bread", brand="Modern", size="450 g", price=60.0),
        ]
        ranked_breads, bread_intent, _ = filter_and_rank_products("bread", breads, limit=4)
        self.assertTrue(any("White" in p.name for p in ranked_breads))
        self.assertTrue(any("Brown" in p.name or "Multigrain" in p.name for p in ranked_breads))

        bread_guidance = analyze_search_conversation_guidance("bread", bread_intent, ranked_breads)
        self.assertTrue(bread_guidance["needs_clarification"])
        self.assertTrue(any("regular white bread" in s for s in bread_guidance["available_styles"]))
        self.assertTrue(any("healthier" in s for s in bread_guidance["available_styles"]))

        tomatoes = [
            _make_product("t1", "Desi Tomato", brand="Fresh", size="500 g", price=28.0),
            _make_product("t2", "Hybrid Tomato", brand="Fresh", size="500 g", price=24.0),
            _make_product("t3", "Hybrid Tomato", brand="Fresh", size="1 kg", price=45.0),
        ]
        ranked_tom, tom_intent, _ = filter_and_rank_products("tomato", tomatoes, limit=4)
        tom_guidance = analyze_search_conversation_guidance("tomato", tom_intent, ranked_tom)
        self.assertTrue(tom_guidance["needs_clarification"])
        self.assertEqual(tom_guidance["available_pack_sizes"], ["500 g", "1 kg"])
        self.assertIn("how many days", tom_guidance["conversation_hint"])


class SessionStateAndSyncTests(unittest.IsolatedAsyncioTestCase):
    def _build_state_with_addresses(self) -> CommerceSessionState:
        state = CommerceSessionState(provider_name="instamart")
        state.set_available_addresses(
            [
                NormalizedAddress(address_id="addr_1", label="Home", area_summary="TVM", is_default=True),
                NormalizedAddress(address_id="addr_2", label="Work", area_summary="Kochi", is_default=False),
            ]
        )
        state.select_address("addr_1")
        return state

    async def test_session_refs_address_validation_and_unavailable_rejection(self) -> None:
        state = self._build_state_with_addresses()
        refs = state.register_search_results(
            "1 litre milk",
            "addr_1",
            [
                _make_product("p1", "Milma Milk", brand="Milma", size="1 ltr", price=75.0, in_stock=True),
                _make_product("p2", "Out Milk", brand="Other", size="1 ltr", price=70.0, in_stock=False),
            ],
        )
        self.assertEqual(refs[0].ref_id, "milk_1")
        self.assertEqual(refs[1].ref_id, "milk_2")

        with self.assertRaises(Exception):
            state.add_to_draft("unknown_ref_99", 1)
        with self.assertRaises(Exception):
            state.add_to_draft("milk_2", 1)

        item = state.add_to_draft("milk_1", 1)
        self.assertEqual(item.quantity, 1)

        state.select_address("addr_2")
        self.assertEqual(state.product_refs, {})
        self.assertTrue(state.draft_cart["milk_1"].needs_revalidation)
        with self.assertRaises(Exception):
            state.add_to_draft("milk_1", 1)

    async def test_draft_vs_synced_ui_snapshot_never_fakes_zero_fees(self) -> None:
        state = self._build_state_with_addresses()
        state.register_search_results(
            "milk",
            "addr_1",
            [_make_product("p1", "Milma Milk", size="1 ltr", price=75.0)],
        )
        state.add_to_draft("milk_1", 1)
        snap = state.to_ui_snapshot()
        self.assertEqual(snap["cart_state"], "draft")
        self.assertFalse(snap["checkout_enabled"])
        self.assertIsNone(snap["handling_fee_inr"])
        self.assertIsNone(snap["delivery_fee_inr"])
        self.assertEqual(snap["total_label"], "Estimated Item Subtotal")
        self.assertEqual(snap["total_inr"], 75.0)

    async def test_concurrent_external_cart_modification_blocks_overwrite(self) -> None:
        state = self._build_state_with_addresses()
        state.update_provider_cart(
            NormalizedCartSummary(
                items=[NormalizedCartItem(product_id="OLD", name="Elite Chapati", quantity=1)]
            )
        )
        state.register_search_results(
            "milk",
            "addr_1",
            [_make_product("p1", "Milma Milk", size="1 ltr", price=75.0)],
        )
        state.add_to_draft("milk_1", 1)
        state.approve_sync()

        client = SwiggyInstamartMCPClient(allow_cart_mutations=True)
        provider = SwiggyInstamartProvider(client)
        provider.get_cart = AsyncMock(  # type: ignore[method-assign]
            return_value=NormalizedCartSummary(
                items=[
                    NormalizedCartItem(product_id="OLD", name="Elite Chapati", quantity=1),
                    NormalizedCartItem(product_id="EXT", name="External Butter", quantity=1),
                ]
            )
        )
        with self.assertRaises(ConcurrentCartModificationError):
            await provider.sync_draft_to_provider(state, preserve_existing=True)
        self.assertFalse(state.is_sync_approved())

    async def test_idempotent_sync_and_approval_invalidation(self) -> None:
        state = self._build_state_with_addresses()
        state.update_provider_cart(
            NormalizedCartSummary(
                items=[NormalizedCartItem(product_id="OLD", name="Elite Chapati", quantity=1)]
            )
        )
        state.register_search_results(
            "milk",
            "addr_1",
            [_make_product("p1", "Milma Milk", size="1 ltr", price=75.0)],
        )
        state.add_to_draft("milk_1", 1)
        state.approve_sync()
        state.set_draft_quantity("milk_1", 2)
        self.assertFalse(state.is_sync_approved())
        state.approve_sync()

        client = SwiggyInstamartMCPClient(allow_cart_mutations=True)
        provider = SwiggyInstamartProvider(client)
        provider.get_cart = AsyncMock(  # type: ignore[method-assign]
            return_value=NormalizedCartSummary(
                items=[NormalizedCartItem(product_id="OLD", name="Elite Chapati", quantity=1)]
            )
        )
        synced_cart = NormalizedCartSummary(
            items=[
                NormalizedCartItem(product_id="OLD", name="Elite Chapati", quantity=1),
                NormalizedCartItem(product_id="p1", name="Milma Milk", quantity=2, unit_price_inr=75.0, line_total_inr=150.0),
            ],
            subtotal_inr=210.0,
            delivery_fee_inr=0.0,
            handling_fee_inr=12.0,
            total_payable_inr=222.0,
        )
        provider.prepare_cart = AsyncMock(return_value=synced_cart)  # type: ignore[method-assign]

        result = await provider.sync_draft_to_provider(state, preserve_existing=True)
        self.assertEqual(result.total_payable_inr, 222.0)
        self.assertEqual(state.cart_sync_state, "synced")
        self.assertFalse(state.is_sync_approved())
        provider.prepare_cart.assert_awaited_once()

        state.approve_sync()
        provider.get_cart = AsyncMock(return_value=synced_cart)  # type: ignore[method-assign]
        provider.prepare_cart.reset_mock()
        result2 = await provider.sync_draft_to_provider(state, preserve_existing=True)
        self.assertEqual(result2.total_payable_inr, 222.0)
        provider.prepare_cart.assert_not_awaited()


class InstamartAgentToolTests(unittest.IsolatedAsyncioTestCase):
    def _build_agent(self, *, write_enabled: bool = False) -> tuple[agent_module.InstamartGroceryAgent, SwiggyInstamartProvider]:
        client = SwiggyInstamartMCPClient(allow_cart_mutations=write_enabled)
        provider = SwiggyInstamartProvider(client)
        state = CommerceSessionState(provider_name="instamart")
        addrs = [
            NormalizedAddress(address_id="addr_1", label="Home", area_summary="TVM", is_default=True),
            NormalizedAddress(address_id="addr_2", label="Work", area_summary="Kochi", is_default=False),
        ]
        state.set_available_addresses(addrs)
        state.select_address("addr_1")
        ag = agent_module.InstamartGroceryAgent(provider=provider, session_state=state, room=None)
        return ag, provider

    async def test_multi_item_search_malayalam_correction_and_readonly_sync_block(self) -> None:
        ag, provider = self._build_agent(write_enabled=False)

        async def _fake_search(q: list[str], *, address_id: str | None = None, max_concurrency: int = 3, limit_per_query: int = 4):  # noqa: ARG001
            return {
                "1 litre paal": ([_make_product("p1", "Milma Cow Milk", brand="Milma", size="1 ltr", price=75.0)], SimpleNamespace(requested_brand=None), True),
                "6 mutta": ([_make_product("p2", "Fresh Eggs", brand="Fresh", size="6 Pieces", price=65.0)], SimpleNamespace(requested_brand=None), True),
            }

        provider.search_products_multi = AsyncMock(side_effect=_fake_search)  # type: ignore[method-assign]
        provider.get_cart = AsyncMock(return_value=NormalizedCartSummary())  # type: ignore[method-assign]

        search_json = json.loads(await ag.search_groceries("1 litre paal, 6 mutta"))
        self.assertTrue(search_json["ok"])
        milk_ref = search_json["results"]["1 litre paal"]["options"][0]["product_ref"]
        eggs_ref = search_json["results"]["6 mutta"]["options"][0]["product_ref"]
        self.assertNotIn("SPIN_", json.dumps(search_json))

        await ag.add_to_cart(milk_ref, 1)
        await ag.add_to_cart(eggs_ref, 1)
        corr = json.loads(await ag.update_cart_item_quantity(milk_ref, 2))
        self.assertEqual(corr["quantity"], 2)
        self.assertEqual(corr["estimated_subtotal_inr"], 215.0)

        sync_res = json.loads(await ag.approve_and_sync_cart(user_confirmed=True))
        self.assertFalse(sync_res["synced"])
        self.assertEqual(sync_res["error"], "ToolPermissionError")

        # Confirm order is not exposed as a tool on InstamartGroceryAgent and UI confirm is blocked
        self.assertFalse(hasattr(ag, "confirm_and_place_order"))
        await ag.handle_ui_command({"action": "confirm_order"})
        self.assertEqual(ag.session_state.cart_sync_state, "draft")

    async def test_address_change_revalidates_draft_and_auth_or_timeout_fails_without_mock_fallback(self) -> None:
        ag, provider = self._build_agent(write_enabled=False)
        ag.session_state.register_search_results(
            "milk",
            "addr_1",
            [_make_product("p1", "Milma Cow Milk", brand="Milma", size="1 ltr", price=75.0)],
        )
        await ag.add_to_cart("milk_1", 1)

        provider.revalidate_draft_cart = AsyncMock(return_value={"revalidated": ["milk_1"], "unavailable": []})  # type: ignore[method-assign]
        addr_res = json.loads(await ag.select_delivery_address("addr_2"))
        self.assertTrue(addr_res["ok"])
        self.assertEqual(addr_res["revalidation"]["revalidated"], ["milk_1"])

        provider.search_products_multi = AsyncMock(side_effect=SwiggyTimeoutError("Timed out"))  # type: ignore[method-assign]
        timeout_res = json.loads(await ag.search_groceries("milk"))
        self.assertFalse(timeout_res["ok"])
        self.assertEqual(timeout_res["error"], "SwiggyTimeoutError")

        ag.session_state.auth_available = False
        ag.session_state.provider_error = "OAuth expired"
        auth_res = json.loads(await ag.search_groceries("milk"))
        self.assertFalse(auth_res["ok"])
        self.assertEqual(auth_res["error"], "TokenExpiredError")

    async def test_existing_swiggy_bag_requires_keep_or_replace_choice_and_respects_replace(self) -> None:
        from datetime import datetime

        ag, provider = self._build_agent(write_enabled=True)
        existing_summary = NormalizedCartSummary(
            items=[NormalizedCartItem(product_id="OLD_1", name="Elite Chapati", quantity=1, unit_price_inr=50.0)]
        )
        ag.session_state.update_provider_cart(existing_summary)
        ag.session_state.register_search_results(
            "milk",
            "addr_1",
            [_make_product("p1", "Milma Cow Milk", brand="Milma", size="1 ltr", price=75.0)],
        )
        await ag.add_to_cart("milk_1", 1)

        # Default existing_bag_action="ask" pauses so Parayu asks whether to keep or replace older items.
        ask_res = json.loads(await ag.approve_and_sync_cart(user_confirmed=True))
        self.assertFalse(ask_res["synced"])
        self.assertTrue(ask_res["needs_existing_bag_choice"])
        self.assertEqual(ask_res["existing_items_count"], 1)
        self.assertEqual(ask_res["existing_items"][0]["name"], "Elite Chapati")

        # Choosing "replace" passes preserve_existing=False so only the newly chosen item is placed in Swiggy.
        replaced_cart = NormalizedCartSummary(
            items=[NormalizedCartItem(product_id="p1", name="Milma Cow Milk", quantity=1, unit_price_inr=75.0)],
            subtotal_inr=75.0,
            handling_fee_inr=12.0,
            delivery_fee_inr=0.0,
            total_payable_inr=87.0,
        )
        provider.sync_draft_to_provider = AsyncMock(return_value=replaced_cart)  # type: ignore[method-assign]
        replace_res = json.loads(
            await ag.approve_and_sync_cart(user_confirmed=True, existing_bag_action="replace")
        )
        self.assertTrue(replace_res["synced"])
        self.assertEqual(replace_res["existing_bag_action_used"], "replace")
        provider.sync_draft_to_provider.assert_awaited_once()
        _, kwargs = provider.sync_draft_to_provider.await_args
        self.assertFalse(kwargs["preserve_existing"])

        # Verify IST time context buckets and elder-friendly instruction guardrails
        ist = agent_module.IST_TZ
        self.assertEqual(agent_module._build_ist_time_context(datetime(2026, 12, 9, 8, 30, tzinfo=ist))["time_of_day"], "morning")
        self.assertEqual(agent_module._build_ist_time_context(datetime(2026, 12, 9, 14, 0, tzinfo=ist))["time_of_day"], "afternoon")
        self.assertEqual(agent_module._build_ist_time_context(datetime(2026, 12, 9, 19, 30, tzinfo=ist))["time_of_day"], "evening")
        self.assertEqual(agent_module._build_ist_time_context(datetime(2026, 12, 9, 22, 15, tzinfo=ist))["time_of_day"], "night")
        self.assertIn("NEVER say technical words like \"draft\", \"sync\"", agent_module.INSTAMART_AGENT_INSTRUCTIONS)

    async def test_select_delivery_address_by_spoken_city_and_ambiguity(self) -> None:
        ag, _provider = self._build_agent(write_enabled=False)
        ag.session_state.set_available_addresses(
            [
                NormalizedAddress(address_id="a_tvm", label="Other", area_summary="Paruthikunnu, Thiruvananthapuram, Kerala"),
                NormalizedAddress(address_id="a_ekm", label="Other", area_summary="Ernakulam, Kochi, Kerala"),
                NormalizedAddress(address_id="a_raj", label="Other", area_summary="Rajagiri Valley, Kochi, Kerala 682030"),
                NormalizedAddress(address_id="a_ktm", label="Home", area_summary="Eerayil Kadavu, Kottayam, Kerala"),
            ]
        )
        ag.session_state.selected_address = None

        # Saying "Trivandrum" matches Thiruvananthapuram uniquely and locks it immediately
        res_tvm = json.loads(await ag.select_delivery_address("Trivandrum"))
        self.assertTrue(res_tvm["ok"])
        self.assertEqual(res_tvm["selected_address"]["address_id"], "a_tvm")

        # Saying "Kochi" matches two Kochi addresses -> returns ambiguous=True for clarification
        res_kochi = json.loads(await ag.select_delivery_address("Kochi"))
        self.assertFalse(res_kochi["ok"])
        self.assertTrue(res_kochi["ambiguous"])
        self.assertEqual({m["address_id"] for m in res_kochi["matches"]}, {"a_ekm", "a_raj"})

        # Narrowing with "Rajagiri Valley" locks uniquely
        res_raj = json.loads(await ag.select_delivery_address("Rajagiri Valley"))
        self.assertTrue(res_raj["ok"])
        self.assertEqual(res_raj["selected_address"]["address_id"], "a_raj")

    async def test_manual_push_to_talk_session_commands(self) -> None:
        from unittest.mock import MagicMock

        audio_states: list[bool] = []
        fake_session = SimpleNamespace(
            input=SimpleNamespace(set_audio_enabled=lambda val: audio_states.append(bool(val))),
            interrupt=AsyncMock(),
            clear_user_turn=MagicMock(),
            commit_user_turn=AsyncMock(return_value="One litre milk"),
        )

        # Unrelated actions return False
        self.assertFalse(await agent_module.handle_ptt_command(fake_session, None, {"action": "change_qty"}))

        # ptt_start interrupts any speech, clears stale turn, and enables audio
        self.assertTrue(await agent_module.handle_ptt_command(fake_session, None, {"action": "ptt_start"}))
        fake_session.interrupt.assert_awaited_once_with(force=True)
        fake_session.clear_user_turn.assert_called_once()
        self.assertEqual(audio_states[-1], True)

        # ptt_stop disables mic input immediately and commits turn
        self.assertTrue(await agent_module.handle_ptt_command(fake_session, None, {"action": "ptt_stop"}))
        self.assertEqual(audio_states[-1], False)
        fake_session.commit_user_turn.assert_awaited_once()

        # ptt_cancel disables input cleanly without committing a turn
        fake_session.commit_user_turn.reset_mock()
        self.assertTrue(await agent_module.handle_ptt_command(fake_session, None, {"action": "ptt_cancel"}))
        self.assertEqual(audio_states[-1], False)
        fake_session.commit_user_turn.assert_not_awaited()


class MockModeRegressionTests(unittest.IsolatedAsyncioTestCase):
    async def test_mock_agent_full_order_flow_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            orders_file = Path(tmpdir) / "mock_orders.json"
            with patch.object(mock_store, "MOCK_ORDERS_FILE", orders_file):
                ag = agent_module.GroceryOrderingAgent(room=None)
                snap = ag._cart_snapshot()
                self.assertEqual(snap["commerce_provider"], "mock")
                self.assertTrue(snap["checkout_enabled"])

                add_res = json.loads(await ag.add_to_cart("milk_toned_1l", 2))
                self.assertTrue(add_res["added"])
                await ag.handle_ui_command({"action": "change_qty", "item_id": "milk_toned_1l", "delta": -1})
                self.assertEqual(ag._cart["milk_toned_1l"]["qty"], 1)

                order_res = json.loads(await ag.confirm_and_place_order("Cash on Delivery"))
                self.assertTrue(order_res["simulated"])
                self.assertTrue(orders_file.exists())


class ServerStatusModeTests(AioHTTPTestCase):
    async def get_application(self):  # type: ignore[override]
        return server_module.create_app()

    async def test_status_respects_commerce_provider_mode(self) -> None:
        with patch.dict(os.environ, {"COMMERCE_PROVIDER": "instamart"}):
            resp = await self.client.request("GET", "/api/status")
            self.assertEqual(resp.status, 200)
            data = await resp.json()
            self.assertEqual(data["commerce_provider"], "instamart")
            self.assertFalse(data["checkout_enabled"])
            self.assertNotIn("Shanti Niketan", data["user_profile"]["address"])

        with patch.dict(os.environ, {"COMMERCE_PROVIDER": "mock"}):
            resp = await self.client.request("GET", "/api/status")
            self.assertEqual(resp.status, 200)
            data = await resp.json()
            self.assertEqual(data["commerce_provider"], "mock")
            self.assertTrue(data["checkout_enabled"])


if __name__ == "__main__":
    unittest.main()
