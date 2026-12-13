"""Real-SDK test with a scripted LLM: proves tool plumbing and turn hooks, not language skill.

The scripted model's exact replies are fixtures. What is under test is that the LiveKit
session runs our tools with the arguments the model sends, and that a later user message
counts as the approval ``place_order`` requires.
"""

from __future__ import annotations

import os

import json
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

from livekit.agents import APIConnectOptions, llm
from livekit.agents.voice import AgentSession

import mock_store
from agents.instamart_agent import InstamartGroceryAgent
from agents.mock_agent import GroceryOrderingAgent
from integrations.swiggy.models import NormalizedAddress, NormalizedCartSummary, NormalizedProduct
from services.commerce import SwiggyInstamartProvider
from services.session_state import CommerceSessionState


os.environ["PARAYU_MEMORY_FILE"] = os.path.join(tempfile.mkdtemp(prefix="parayu-test-"), "memory.json")

class _ScriptedStream(llm.LLMStream):
    def __init__(self, owner: "_ScriptedLLM", step: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(owner, **kwargs)
        self._step = step

    async def _run(self) -> None:
        chunk_id = uuid.uuid4().hex
        if "tool" in self._step:
            call = llm.FunctionToolCall(
                name=self._step["tool"], arguments=json.dumps(self._step.get("args", {})), call_id=chunk_id
            )
            self._event_ch.send_nowait(llm.ChatChunk(id=chunk_id, delta=llm.ChoiceDelta(role="assistant", tool_calls=[call])))
        else:
            self._event_ch.send_nowait(llm.ChatChunk(id=chunk_id, delta=llm.ChoiceDelta(role="assistant", content=self._step["text"])))


class _ScriptedLLM(llm.LLM):
    def __init__(self, steps: list[dict[str, Any]]) -> None:
        super().__init__()
        self.steps = list(steps)

    def chat(self, *, chat_ctx, tools=None, conn_options: APIConnectOptions = APIConnectOptions(), **_: Any) -> llm.LLMStream:  # type: ignore[override]
        step = self.steps.pop(0) if self.steps else {"text": "Okay."}
        return _ScriptedStream(self, step, chat_ctx=chat_ctx, tools=tools or [], conn_options=conn_options)


class SessionWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_full_order_through_a_real_session(self) -> None:
        script = [
            {"tool": "add_items", "args": {"items": ["2 x milk", "brown bread"]}},
            {"text": "Added brown bread. For the milk: toned or full cream, half a litre or one litre?"},
            {"tool": "add_items", "args": {"items": ["2 x milk_toned_1l"]}},
            {"text": "Two one-litre toned milk added. That's 157 rupees."},
            {"tool": "view_order", "args": {}},
            {"text": "Two milk and brown bread, 157 rupees, cash on delivery. Shall I place it?"},
            {"tool": "place_order", "args": {}},
            {"text": "Done, it arrives in about twelve minutes."},
        ]
        with tempfile.TemporaryDirectory() as tmp, patch.object(mock_store, "MOCK_ORDERS_FILE", Path(tmp) / "o.json"), \
                patch.dict(os.environ, {"PARAYU_MEMORY_FILE": str(Path(tmp) / "memory.json")}):
            agent = GroceryOrderingAgent(room=None)
            async with AgentSession(llm=_ScriptedLLM(script)) as session:
                await session.start(agent)

                first = await session.run(user_input="milk two and brown bread")
                first.expect.next_event().is_function_call(name="add_items")
                added = json.loads(first.expect.next_event().is_function_call_output().event().item.output)
                self.assertEqual([r["status"] for r in added["results"]], ["needs_choice", "added"])
                self.assertNotIn("milk_toned_1l", agent._cart)

                answer = await session.run(user_input="one litre toned")
                answer.expect.next_event().is_function_call(name="add_items")
                self.assertEqual(agent._cart["milk_toned_1l"]["qty"], 2)

                second = await session.run(user_input="that's all")
                second.expect.next_event().is_function_call(name="view_order")

                third = await session.run(user_input="yes")
                third.expect.next_event().is_function_call(name="place_order")
                placed = json.loads(third.expect.next_event().is_function_call_output().event().item.output)
                self.assertTrue(placed["placed"], placed)
                self.assertEqual(agent._cart, {})

    async def test_instamart_bag_sync_through_a_real_session(self) -> None:
        provider = SwiggyInstamartProvider(SimpleNamespace(allow_cart_mutations=True))  # type: ignore[arg-type]
        milk = NormalizedProduct(product_id="m1", spin_id="SPIN_m1", name="Amul Milk", quantity_or_size="1 ltr",
                                 price_inr=56.0, discounted_price_inr=56.0, in_stock=True)
        provider.search_products_multi = AsyncMock(  # type: ignore[method-assign]
            return_value={"2 x milk": ([milk], SimpleNamespace(requested_brand=None), True),
                          "milk": ([milk], SimpleNamespace(requested_brand=None), True)}
        )
        provider.get_cart = AsyncMock(return_value=NormalizedCartSummary())  # type: ignore[method-assign]
        provider.sync_draft_to_provider = AsyncMock(  # type: ignore[method-assign]
            return_value=NormalizedCartSummary(subtotal_inr=112.0, total_payable_inr=124.0)
        )
        state = CommerceSessionState(provider_name="instamart")
        state.set_available_addresses([NormalizedAddress(address_id="a1", label="Home", area_summary="Kochi", is_default=True)])
        state.select_address("a1")
        agent = InstamartGroceryAgent(provider=provider, session_state=state, room=None)

        script = [
            {"tool": "add_items", "args": {"items": ["2 x milk"]}},
            {"text": "Added two Amul milk, 112 rupees."},
            # The model jumps straight to syncing without a read-back: the tool must refuse.
            {"tool": "approve_and_sync_cart", "args": {"user_confirmed": True, "existing_bag_action": "ask"}},
            {"text": "Two Amul milk, 112 rupees. Shall I put them in your Swiggy bag?"},
            {"tool": "approve_and_sync_cart", "args": {"user_confirmed": True, "existing_bag_action": "ask"}},
            {"text": "Done. The total to pay is 124 rupees."},
        ]
        async with AgentSession(llm=_ScriptedLLM(script)) as session:
            await session.start(agent)

            first = await session.run(user_input="two milk")
            first.expect.next_event().is_function_call(name="add_items")

            second = await session.run(user_input="that's all, put it in my bag")
            second.expect.next_event().is_function_call(name="approve_and_sync_cart")
            refused = json.loads(second.expect.next_event().is_function_call_output().event().item.output)
            self.assertTrue(refused["needs_read_back"], refused)
            provider.sync_draft_to_provider.assert_not_awaited()

            third = await session.run(user_input="yes")
            third.expect.next_event().is_function_call(name="approve_and_sync_cart")
            synced = json.loads(third.expect.next_event().is_function_call_output().event().item.output)
            self.assertTrue(synced["synced"], synced)
            provider.sync_draft_to_provider.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
