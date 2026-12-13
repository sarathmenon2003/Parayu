"""Regression tests for the conversational fixes: catalog matching, act-then-tell tools,
cart-scoped corrections, the read-back guard, language following, and session tuning.

Each test names the user-facing problem it pins down.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import agent as agent_module
import mock_store
from agents import voice
from agents.instamart_agent import InstamartGroceryAgent
from agents.mock_agent import GroceryOrderingAgent, parse_item_request
from integrations.swiggy.models import NormalizedAddress, NormalizedCartSummary, NormalizedProduct
from services.commerce import SwiggyInstamartProvider
from services.preferences import PreferenceMemory
from services.session_state import CommerceSessionState


def _isolate_memory(test: unittest.TestCase) -> Path:
    """Point remembered choices at a fresh file for this test; returns its path."""
    tmp = tempfile.TemporaryDirectory()
    test.addCleanup(tmp.cleanup)
    path = Path(tmp.name) / "memory.json"
    patcher = patch.dict(os.environ, {"PARAYU_MEMORY_FILE": str(path)})
    patcher.start()
    test.addCleanup(patcher.stop)
    return path


def _ids(query: str, limit: int = 3) -> list[str]:
    return [item["id"] for item in mock_store.search_catalog(query, limit=limit)]


class CatalogMatchingTests(unittest.TestCase):
    def test_pointing_words_never_resolve_to_a_random_product(self) -> None:
        # "the first one" used to resolve to Amul milk via substring matching.
        for phrase in ("the first one", "first one", "that one", "the other one"):
            self.assertEqual(_ids(phrase), [], phrase)

    def test_regional_words_and_scripts(self) -> None:
        self.assertEqual(_ids("paal")[0], "milk_toned_1l")
        self.assertEqual(_ids("പാൽ")[0], "milk_toned_1l")
        self.assertEqual(_ids("mutta")[0], "eggs_12")
        self.assertEqual(_ids("velichenna")[0], "oil_coconut_1l")
        self.assertEqual(_ids("parippu")[0], "dal_toor_1kg")

    def test_specific_words_pick_the_specific_variant(self) -> None:
        self.assertEqual(_ids("full cream milk")[0], "milk_fullcream_1l")
        self.assertEqual(_ids("brown bread")[0], "bread_wheat")
        self.assertEqual(_ids("matta rice")[0], "rice_matta_5kg")
        self.assertEqual(_ids("atta")[0], "atta_5kg")

    def test_size_and_usual_order_break_ties(self) -> None:
        self.assertEqual(_ids("500 ml milk")[0], "milk_toned_500ml")
        self.assertEqual(_ids("milk")[0], "milk_toned_1l")  # in the usual order
        self.assertEqual(_ids("6 eggs")[0], "eggs_6")

    def test_prescription_drug_is_not_in_store(self) -> None:
        self.assertEqual(_ids("metformin"), [])

    def test_item_request_parsing(self) -> None:
        self.assertEqual(parse_item_request("2 x 1 litre milk"), (2, "1 litre milk"))
        self.assertEqual(parse_item_request("brown bread"), (1, "brown bread"))
        self.assertEqual(parse_item_request("99 x eggs"), (20, "eggs"))


class MockAgentToolTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.memory_path = _isolate_memory(self)
        self.agent = GroceryOrderingAgent(room=None)

    async def _add(self, *items: str) -> dict:
        return json.loads(await self.agent.add_items(list(items)))

    async def _user_turn(self, text: str = "yes") -> None:
        ctx = self.agent.chat_ctx.copy()
        ctx.add_message(role="user", content=text)
        await self.agent.update_chat_ctx(ctx)

    async def test_specific_requests_are_added_in_one_call(self) -> None:
        res = await self._add("2 x 1 litre toned milk", "brown bread", "tomatoes")
        self.assertEqual([r["status"] for r in res["results"]], ["added", "added", "added"])
        self.assertEqual(self.agent._cart["milk_toned_1l"]["qty"], 2)
        self.assertIn("bread_wheat", self.agent._cart)
        self.assertEqual(res["order_total_inr"], self.agent._total())

    async def test_open_request_asks_which_type_and_size(self) -> None:
        # "milk" could be toned or full cream, half a litre or one: ask, don't guess.
        res = (await self._add("milk"))["results"][0]
        self.assertEqual(res["status"], "needs_choice")
        self.assertEqual(set(res["ask_about"]), {"type", "size"})
        self.assertEqual({o["product_id"] for o in res["options"]},
                         {"milk_toned_1l", "milk_toned_500ml", "milk_fullcream_1l"})
        self.assertEqual(self.agent._cart, {})
        bread = (await self._add("bread"))["results"][0]
        self.assertEqual(bread["ask_about"], ["type"])

    async def test_choice_is_remembered_for_the_next_call(self) -> None:
        await self._add("2 x milk_toned_500ml")  # the option they picked
        later = GroceryOrderingAgent(room=None)
        res = json.loads(await later.add_items(["milk"]))["results"][0]
        self.assertEqual(res["status"], "added")
        self.assertEqual(res["chosen_by"], "saved_preference")
        self.assertEqual(res["added"]["product_id"], "milk_toned_500ml")
        # A size they name still wins; the remembered type fills in the rest.
        res = json.loads(await GroceryOrderingAgent(room=None).add_items(["1 litre milk"]))["results"][0]
        self.assertEqual(res["added"]["product_id"], "milk_toned_1l")

    async def test_different_size_of_something_in_the_order_asks_first(self) -> None:
        # Reported: 2 x 1 L milk in the order, "no, just 500 ml, 2 packets" added a second milk.
        await self._add("2 x 1 litre toned milk", "white bread")
        res = (await self._add("2 x 500 ml milk"))["results"][0]
        self.assertEqual(res["status"], "already_in_order")
        self.assertEqual(res["in_order"][0]["product_id"], "milk_toned_1l")
        self.assertEqual(res["in_order"][0]["quantity"], 2)
        self.assertEqual(res["options"][0]["product_id"], "milk_toned_500ml")
        self.assertNotIn("milk_toned_500ml", self.agent._cart)
        # "Change it" -> swap with the new count.
        swap = json.loads(await self.agent.swap_item("milk", "milk_toned_500ml", quantity=2))
        self.assertTrue(swap["swapped"])
        self.assertEqual({k: v["qty"] for k, v in self.agent._cart.items()},
                         {"milk_toned_500ml": 2, "bread_white_400g": 1})

    async def test_keep_both_adds_alongside(self) -> None:
        await self._add("full cream milk")
        res = json.loads(await self.agent.add_items(["2 x toned milk"], keep_existing=True))["results"][0]
        self.assertEqual(res["status"], "needs_choice")  # toned comes in two sizes
        self.assertEqual(res["ask_about"], ["size"])
        # The answer comes back without keep_existing; it was already agreed.
        res = (await self._add("2 x milk_toned_500ml"))["results"][0]
        self.assertEqual(res["status"], "added")
        self.assertEqual(set(self.agent._cart), {"milk_fullcream_1l", "milk_toned_500ml"})

    async def test_more_of_the_same_goes_to_the_existing_line(self) -> None:
        await self._add("1 litre toned milk")
        res = (await self._add("milk"))["results"][0]
        self.assertEqual(res["status"], "added_to_existing")
        self.assertEqual(self.agent._cart["milk_toned_1l"]["qty"], 2)

    async def test_whole_aisle_asks_which_items(self) -> None:
        res = (await self._add("vegetables"))["results"][0]
        self.assertEqual(res["status"], "needs_choice")
        self.assertEqual(res["ask_about"], ["which_items"])
        self.assertEqual(self.agent._cart, {})

    async def test_unknown_item_reports_not_in_store(self) -> None:
        res = await self._add("metformin")
        self.assertEqual(res["results"][0]["status"], "not_in_store")
        self.assertEqual(self.agent._cart, {})

    async def test_remove_the_milk_when_cart_has_a_different_milk(self) -> None:
        # Bug: "remove the milk" resolved against the catalog (toned 500 ml) and failed.
        await self._add("full cream milk", "white bread")
        res = json.loads(await self.agent.remove_items(["the milk"]))
        self.assertEqual(res["removed"], ["Amul Gold Full Cream Milk"])
        self.assertNotIn("milk_fullcream_1l", self.agent._cart)
        self.assertIn("bread_white_400g", self.agent._cart)

    async def test_ambiguous_remove_asks_and_size_disambiguates(self) -> None:
        await self.agent.add_items(["500 ml milk", "full cream milk"], keep_existing=True)
        res = json.loads(await self.agent.remove_items(["milk"]))
        self.assertEqual(res["removed"], [])
        self.assertEqual(len(res["unclear"][0]["candidates"]), 2)
        res = json.loads(await self.agent.remove_items(["the 500 ml milk"]))
        self.assertEqual(len(res["removed"]), 1)
        self.assertNotIn("milk_toned_500ml", self.agent._cart)

    async def test_swap_to_a_listed_option_keeps_quantity(self) -> None:
        # "The first one" after hearing the options -> swap_item with that product_id.
        await self._add("2 x white bread")
        res = json.loads(await self.agent.swap_item("bread", "bread_multigrain_400g"))
        self.assertTrue(res["swapped"])
        self.assertEqual(list(self.agent._cart), ["bread_multigrain_400g"])
        self.assertEqual(self.agent._cart["bread_multigrain_400g"]["qty"], 2)

    async def test_set_quantity_by_words(self) -> None:
        await self._add("12 eggs")
        res = json.loads(await self.agent.set_quantity("the eggs", 3))
        self.assertTrue(res["updated"])
        self.assertEqual(self.agent._cart["eggs_12"]["qty"], 3)
        await self.agent.set_quantity("eggs", 0)
        self.assertEqual(self.agent._cart, {})

    async def test_place_order_needs_read_back_then_a_reply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            mock_store, "MOCK_ORDERS_FILE", Path(tmp) / "orders.json"
        ):
            await self._add("1 litre toned milk")
            first = json.loads(await self.agent.place_order())
            self.assertTrue(first["needs_read_back"])
            # No reply from the person yet: still not placed.
            again = json.loads(await self.agent.place_order())
            self.assertFalse(again["placed"])
            await self._user_turn()  # "yes, place it"
            placed = json.loads(await self.agent.place_order())
            self.assertTrue(placed["placed"])
            self.assertTrue(placed["order_id"].startswith("MOCK-"))
            self.assertEqual(self.agent._cart, {})

    async def test_changing_the_order_after_read_back_needs_a_new_read_back(self) -> None:
        await self._add("1 litre toned milk")
        await self.agent.view_order()
        await self._user_turn()
        await self._add("white bread")
        res = json.loads(await self.agent.place_order())
        self.assertFalse(res["placed"])
        self.assertTrue(res["needs_read_back"])
        self.assertEqual(len(res["order"]["items"]), 2)

    async def test_ui_command_with_bad_delta_is_ignored(self) -> None:
        await self._add("1 litre toned milk")
        await self.agent.handle_ui_command({"action": "change_qty", "item_id": "milk_toned_1l", "delta": "x"})
        self.assertEqual(self.agent._cart["milk_toned_1l"]["qty"], 1)


def _product(pid: str, name: str, *, brand: str | None = None, size: str = "1 ltr", price: float = 50.0, in_stock: bool = True) -> NormalizedProduct:
    return NormalizedProduct(product_id=pid, spin_id=f"SPIN_{pid}", name=name, brand=brand, quantity_or_size=size,
                             price_inr=price, discounted_price_inr=price, in_stock=in_stock)


class InstamartAgentActThenTellTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        _isolate_memory(self)

    def _agent(self, *, with_address: bool = True) -> tuple[InstamartGroceryAgent, SwiggyInstamartProvider]:
        provider = SwiggyInstamartProvider(SimpleNamespace(allow_cart_mutations=False))  # type: ignore[arg-type]
        state = CommerceSessionState(provider_name="instamart")
        state.set_available_addresses([NormalizedAddress(address_id="a1", label="Home", area_summary="Kochi", is_default=True)])
        if with_address:
            state.select_address("a1")
        return InstamartGroceryAgent(provider=provider, session_state=state, room=None), provider

    async def test_add_items_searches_and_adds_best_in_stock(self) -> None:
        ag, provider = self._agent()
        provider.search_products_multi = AsyncMock(return_value={  # type: ignore[method-assign]
            "1 litre milk": ([_product("m0", "Milma Milk", in_stock=False), _product("m1", "Amul Milk"),
                              _product("m2", "Nandini Milk")], SimpleNamespace(requested_brand=None), True),
            "brown bread": ([_product("b1", "Brown Bread", size="400 g")], SimpleNamespace(requested_brand=None), True),
        })
        res = json.loads(await ag.add_items(["2 x 1 litre milk", "brown bread"]))
        added = [r["added"]["name"] for r in res["results"]]
        self.assertEqual(added, ["Amul Milk", "Brown Bread"])
        self.assertEqual(res["results"][0]["added"]["quantity_in_list"], 2)
        self.assertEqual([c["name"] for c in res["results"][0]["other_choices"]], ["Nandini Milk"])
        self.assertNotIn("SPIN_", json.dumps(res))

    async def test_missing_brand_is_offered_not_substituted(self) -> None:
        ag, provider = self._agent()
        provider.search_products_multi = AsyncMock(return_value={  # type: ignore[method-assign]
            "amul milk": ([_product("m2", "Nandini Milk")], SimpleNamespace(requested_brand="amul"), False),
        })
        res = json.loads(await ag.add_items(["amul milk"]))
        self.assertEqual(res["results"][0]["status"], "brand_unavailable")
        self.assertEqual(ag.session_state.draft_cart, {})

    async def test_add_without_location_asks_for_it(self) -> None:
        ag, _ = self._agent(with_address=False)
        res = json.loads(await ag.add_items(["milk"]))
        self.assertFalse(res["ok"])
        self.assertTrue(res["needs_delivery_location"])

    async def test_remove_by_spoken_name(self) -> None:
        ag, provider = self._agent()
        provider.search_products_multi = AsyncMock(return_value={  # type: ignore[method-assign]
            "milk": ([_product("m1", "Amul Milk")], SimpleNamespace(requested_brand=None), True),
            "bread": ([_product("b1", "Brown Bread", size="400 g")], SimpleNamespace(requested_brand=None), True),
        })
        await ag.add_items(["milk", "bread"])
        res = json.loads(await ag.remove_from_cart(["the bread"]))
        self.assertEqual(res["removed"], ["Brown Bread"])
        self.assertEqual(res["list_now"], ["Amul Milk"])

    def _milk_shelf(self, provider: SwiggyInstamartProvider) -> None:
        toned_half = _product("t5", "Amul Taaza Toned Milk", size="500 ml", price=29)
        toned_one = _product("t1", "Amul Taaza Toned Milk", size="1 ltr", price=56)
        gold = _product("g1", "Amul Gold Full Cream Milk", size="1 ltr", price=68)
        no_brand = SimpleNamespace(requested_brand=None, keywords=["milk"], target_quantity_base=None)
        half = SimpleNamespace(requested_brand=None, keywords=["milk"], target_quantity_base=500.0)
        one = SimpleNamespace(requested_brand=None, keywords=["toned", "milk"], target_quantity_base=1000.0)
        provider.search_products_multi = AsyncMock(return_value={  # type: ignore[method-assign]
            "milk": ([toned_one, toned_half, gold], no_brand, True),
            "500 ml milk": ([toned_half], half, True),
            "1 litre toned milk": ([toned_one], one, True),
        })

    async def test_open_request_asks_instead_of_guessing(self) -> None:
        ag, provider = self._agent()
        self._milk_shelf(provider)
        res = json.loads(await ag.add_items(["milk"]))["results"][0]
        self.assertEqual(res["status"], "needs_choice")
        self.assertEqual(set(res["ask_about"]), {"type", "size"})
        self.assertEqual(len(res["options"]), 3)
        self.assertEqual(ag.session_state.draft_cart, {})

    async def test_different_size_already_on_the_list_asks_first(self) -> None:
        ag, provider = self._agent()
        self._milk_shelf(provider)
        await ag.add_items(["2 x 1 litre toned milk"])
        res = json.loads(await ag.add_items(["2 x 500 ml milk"]))["results"][0]
        self.assertEqual(res["status"], "already_in_order")
        self.assertEqual(res["in_list"][0]["quantity"], 2)
        self.assertEqual(res["options"][0]["size"], "500 ml")
        self.assertEqual(len(ag.session_state.draft_cart), 1)
        swap = json.loads(await ag.swap_item("milk", res["options"][0]["product_ref"], quantity=2))
        self.assertTrue(swap["ok"], swap)
        [line] = ag.session_state.draft_cart.values()
        self.assertEqual((line.quantity_or_size, line.quantity), ("500 ml", 2))

    async def test_choice_is_remembered_across_calls(self) -> None:
        ag, provider = self._agent()
        self._milk_shelf(provider)
        first = json.loads(await ag.add_items(["milk"]))["results"][0]
        half_ref = next(o["product_ref"] for o in first["options"] if o["size"] == "500 ml")
        await ag.add_items([f"2 x {half_ref}"])  # their answer

        later, later_provider = self._agent()
        self._milk_shelf(later_provider)
        res = json.loads(await later.add_items(["milk"]))["results"][0]
        self.assertEqual(res["status"], "added")
        self.assertEqual(res["chosen_by"], "saved_preference")
        self.assertEqual(res["added"]["size"], "500 ml")

    async def _user_says(self, ag: InstamartGroceryAgent, text: str) -> None:
        ctx = ag.chat_ctx.copy()
        ctx.add_message(role="user", content=text)
        await ag.update_chat_ctx(ctx)

    async def _writable_agent_with_milk(self) -> tuple[InstamartGroceryAgent, SwiggyInstamartProvider]:
        ag, provider = self._agent()
        provider.client.allow_cart_mutations = True
        provider.search_products_multi = AsyncMock(return_value={  # type: ignore[method-assign]
            "milk": ([_product("m1", "Amul Milk")], SimpleNamespace(requested_brand=None), True),
            "bread": ([_product("b1", "Brown Bread", size="400 g")], SimpleNamespace(requested_brand=None), True),
        })
        provider.get_cart = AsyncMock(return_value=NormalizedCartSummary())  # type: ignore[method-assign]
        provider.sync_draft_to_provider = AsyncMock(  # type: ignore[method-assign]
            return_value=NormalizedCartSummary(subtotal_inr=50.0, total_payable_inr=62.0)
        )
        await ag.add_items(["milk"])
        return ag, provider

    async def test_bag_sync_needs_read_back_then_a_reply(self) -> None:
        ag, provider = await self._writable_agent_with_milk()
        first = json.loads(await ag.approve_and_sync_cart(user_confirmed=True))
        self.assertFalse(first["synced"])
        self.assertTrue(first["needs_read_back"])
        self.assertEqual(first["shopping_list_items"][0]["name"], "Amul Milk")
        # Still no reply from the person: nothing reaches Swiggy.
        again = json.loads(await ag.approve_and_sync_cart(user_confirmed=True))
        self.assertFalse(again["synced"])
        provider.sync_draft_to_provider.assert_not_awaited()

        await self._user_says(ag, "yes")
        done = json.loads(await ag.approve_and_sync_cart(user_confirmed=True))
        self.assertTrue(done["synced"], done)
        provider.sync_draft_to_provider.assert_awaited_once()

    async def test_bag_sync_after_summary_and_yes(self) -> None:
        ag, provider = await self._writable_agent_with_milk()
        summary = json.loads(await ag.get_cart_summary())
        self.assertTrue(summary["ok"])
        await self._user_says(ag, "haan, daal do")
        res = json.loads(await ag.approve_and_sync_cart(user_confirmed=True))
        self.assertTrue(res["synced"], res)
        # A second sync needs its own read-back and reply.
        res2 = json.loads(await ag.approve_and_sync_cart(user_confirmed=True))
        self.assertTrue(res2["needs_read_back"])

    async def test_changing_the_list_after_read_back_needs_a_new_one(self) -> None:
        ag, provider = await self._writable_agent_with_milk()
        await ag.get_cart_summary()
        await self._user_says(ag, "add bread too")
        await ag.add_items(["bread"])
        res = json.loads(await ag.approve_and_sync_cart(user_confirmed=True))
        self.assertTrue(res["needs_read_back"])
        self.assertEqual(len(res["shopping_list_items"]), 2)
        provider.sync_draft_to_provider.assert_not_awaited()

    async def test_read_only_mode_is_reported_before_any_read_back(self) -> None:
        ag, _ = self._agent()
        res = json.loads(await ag.approve_and_sync_cart(user_confirmed=True))
        self.assertEqual(res["error"], "ToolPermissionError")

    def test_default_address_is_picked_only_when_unambiguous(self) -> None:
        one = [NormalizedAddress(address_id="a", label="Home")]
        two_one_default = [NormalizedAddress(address_id="a", is_default=True), NormalizedAddress(address_id="b")]
        two_plain = [NormalizedAddress(address_id="a"), NormalizedAddress(address_id="b")]
        self.assertEqual(agent_module.pick_default_address(one).address_id, "a")
        self.assertEqual(agent_module.pick_default_address(two_one_default).address_id, "a")
        self.assertIsNone(agent_module.pick_default_address(two_plain))


class LanguageFollowingTests(unittest.IsolatedAsyncioTestCase):
    def test_script_detection(self) -> None:
        self.assertEqual(voice.detect_script_language("ശരി, പാൽ ചേർത്തു."), "ml-IN")
        self.assertEqual(voice.detect_script_language("Amul പാൽ ചേർത്തു"), "ml-IN")
        self.assertEqual(voice.detect_script_language("ठीक है, दूध जोड़ दिया"), "hi-IN")
        self.assertEqual(voice.detect_script_language("ठीक आहे", user_language="mr-IN"), "mr-IN")
        self.assertEqual(voice.detect_script_language("சரி"), "ta-IN")
        self.assertEqual(voice.detect_script_language("Added the milk."), "en-IN")
        self.assertIsNone(voice.detect_script_language("₹56, 2"))

    def test_stt_language_normalisation(self) -> None:
        self.assertEqual(voice.normalize_language_code("ml-IN"), "ml-IN")
        self.assertEqual(voice.normalize_language_code("hi"), "hi-IN")
        self.assertIsNone(voice.normalize_language_code("unknown"))
        self.assertIsNone(voice.normalize_language_code("fr-FR"))

    async def _speak(self, agent: GroceryOrderingAgent, chunks: list[str]) -> list[str]:
        seen: list[str] = []

        async def fake_default_tts(_agent, text, _settings):
            async for piece in text:
                seen.append(piece)
            yield "frame"

        async def source():
            for c in chunks:
                yield c

        with patch.object(voice.Agent.default, "tts_node", fake_default_tts):
            frames = [f async for f in agent.tts_node(source(), None)]  # type: ignore[arg-type]
        self.assertEqual(frames, ["frame"])
        return seen

    async def test_reply_in_malayalam_switches_voice_without_losing_text(self) -> None:
        agent = GroceryOrderingAgent(room=None)
        chunks = ["Amul ", "പാൽ ", "ചേർത്തു", ". ആകെ 56 രൂപ."]
        self.assertEqual(await self._speak(agent, chunks), chunks)
        self.assertEqual(agent.tts_language, "ml-IN")

    async def test_english_reply_switches_back(self) -> None:
        agent = GroceryOrderingAgent(room=None)
        agent.tts_language = "ml-IN"
        chunks = ["Sure, ", "I added the milk."]
        self.assertEqual(await self._speak(agent, chunks), chunks)
        self.assertEqual(agent.tts_language, "en-IN")

    async def test_reply_without_letters_keeps_current_voice(self) -> None:
        agent = GroceryOrderingAgent(room=None)
        agent.tts_language = "hi-IN"
        await self._speak(agent, ["56"])
        self.assertEqual(agent.tts_language, "hi-IN")


class SessionTuningTests(unittest.IsolatedAsyncioTestCase):
    async def test_session_uses_vad_adaptive_barge_in_and_resume(self) -> None:
        with patch.dict(os.environ, {"SARVAM_API_KEY": "test-key"}):
            session = voice.build_agent_session()
        opts = session.options
        self.assertIsNotNone(session.vad)
        self.assertEqual(opts.interruption["mode"], "adaptive")
        self.assertTrue(opts.interruption["resume_false_interruption"])
        self.assertGreaterEqual(opts.interruption["min_duration"], 0.3)
        self.assertGreaterEqual(opts.endpointing["min_delay"], 0.3)

    def test_default_models_and_simran_voice(self) -> None:
        overrides = ("PARAYU_LLM_MODEL", "PARAYU_TTS_MODEL", "PARAYU_TTS_SPEAKER", "PARAYU_TTS_PACE")
        with patch.dict(os.environ):
            for name in overrides:
                os.environ.pop(name, None)
            session = voice.build_agent_session()
        self.assertEqual(session.llm.model, "gemma4")
        self.assertEqual(session.tts._opts.model, "bulbul:v4-flash")
        self.assertEqual(session.tts._opts.speaker, "simran_hi_conversation")
        self.assertEqual(session.tts._opts.pace, 1.05)
        with patch.dict(os.environ, {"PARAYU_TTS_MODEL": "bulbul:v3", "PARAYU_TTS_SPEAKER": "ritu"}):
            self.assertEqual(voice.build_agent_session().tts._opts.speaker, "ritu")

    def test_background_voices_are_filtered_before_turn_detection(self) -> None:
        # Venue chatter is real speech: unfiltered, it keeps the caller's turn open forever.
        opts = voice.build_room_options()
        self.assertIsNotNone(opts.audio_input.noise_cancellation)
        self.assertIn("modelPath", opts.audio_input.noise_cancellation.options)
        with patch.dict(os.environ, {"PARAYU_NOISE_CANCELLATION": "off"}):
            self.assertIsNone(voice.build_room_options().audio_input.noise_cancellation)

    def test_tuning_is_overridable_from_env(self) -> None:
        with patch.dict(os.environ, {"PARAYU_ENDPOINT_MIN_DELAY": "0.8", "PARAYU_ADAPTIVE_INTERRUPTION": "false"}):
            import config

            tuning = config.voice_tuning()
        self.assertEqual(tuning["endpoint_min_delay"], 0.8)
        self.assertFalse(tuning["adaptive_interruption"])


if __name__ == "__main__":
    unittest.main()
