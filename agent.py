"""Voice-first grocery ordering agent using LiveKit Agents and Sarvam AI.

Streams live audio over LiveKit WebRTC (`saaras:v4` STT, `sarvam-105b-conversations`
LLM, `bulbul:v3` TTS) and publishes real-time cart & transcript updates over the
LiveKit room data channel so the web UI stays perfectly in sync.

All orders are simulated against ``mock_store.py`` and logged locally to
``mock_orders.json``—no real payments or external checkouts ever occur.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import AgentServer, JobContext, cli, llm
from livekit.agents.voice import Agent, AgentSession
from livekit.plugins import sarvam

import mock_store

load_dotenv()

SUPPORTED_TTS_LANGUAGES: dict[str, str] = {
    "english": "en-IN",
    "en": "en-IN",
    "en-in": "en-IN",
    "hindi": "hi-IN",
    "hi": "hi-IN",
    "hi-in": "hi-IN",
    "hinglish": "hi-IN",
    "tamil": "ta-IN",
    "ta": "ta-IN",
    "ta-in": "ta-IN",
    "telugu": "te-IN",
    "te": "te-IN",
    "te-in": "te-IN",
    "kannada": "kn-IN",
    "kn": "kn-IN",
    "kn-in": "kn-IN",
    "malayalam": "ml-IN",
    "ml": "ml-IN",
    "ml-in": "ml-IN",
    "marathi": "mr-IN",
    "mr": "mr-IN",
    "mr-in": "mr-IN",
    "bengali": "bn-IN",
    "bangla": "bn-IN",
    "bn": "bn-IN",
    "bn-in": "bn-IN",
    "gujarati": "gu-IN",
    "gu": "gu-IN",
    "gu-in": "gu-IN",
    "punjabi": "pa-IN",
    "pa": "pa-IN",
    "pa-in": "pa-IN",
    "odia": "od-IN",
    "oriya": "od-IN",
    "od": "od-IN",
    "od-in": "od-IN",
    "urdu": "ur-IN",
    "ur": "ur-IN",
    "ur-in": "ur-IN",
    "assamese": "as-IN",
    "as": "as-IN",
    "as-in": "as-IN",
}

AGENT_INSTRUCTIONS = """You are Parayu, a warm, patient, and helpful voice grocery assistant designed for elderly users and families in India.

Language preference (VERY IMPORTANT):
- On the very first turn, greet the user briefly in simple English and ask which language they prefer to speak in (for example: English, Hindi, Malayalam, Tamil, Telugu, Kannada, Marathi, Bengali, Gujarati, or Punjabi).
- As soon as the user tells you their preferred language (or asks to switch languages at any time), immediately call set_preferred_language with that language name and BCP-47 code (such as en-IN, hi-IN, ml-IN, ta-IN, te-IN, kn-IN, mr-IN, bn-IN, gu-IN, pa-IN).
- Once the user's preferred language is set, STRICTLY stick to ONLY that language for the rest of the conversation unless the user asks to switch.
- Always speak ALL numbers, quantities, delivery times, and prices in the user's preferred language. For example, if the user chose English, say "fifty-six rupees" or "253 rupees" in English—never mix in Hindi number words or Hindi words.

Speaking style:
- Keep your sentences short, clear, polite, and easy to hear over voice.
- Never use markdown, bullet points, asterisks, or emojis in your replies because your words are spoken aloud.

How to help with orders & keep the live order list updated:
- After the language is chosen, ask how you can help—such as ordering their usual items or searching for specific groceries.
- If the user asks to "order my usual", "roz ka samaan", or their weekly order, call load_usual_order so their usual items appear immediately in their live order list.
- If the user asks for specific groceries, vegetables, fruits, dairy, household items, or OTC wellness items, call search_groceries to check exact variants, IDs, and prices.
- If search_groceries returns multiple variants (for example: White, Whole Wheat, or Multigrain bread; 500 ml or 1 litre Toned or Full Cream milk; Basmati, Kerala Matta, or Sona Masoori rice; 6 or 12 eggs; Sunflower or Coconut oil), ask a short, warm clarifying question BEFORE calling add_to_cart.
- As soon as the user chooses a specific item or variant (or if there is only one clear match), immediately call add_to_cart with the exact item id and quantity so it appears on their screen in real time.
- If the user asks to remove an item or clear the list, call remove_from_cart or clear_cart immediately.
- NEVER say "one pack" or "one packet" when repeating items—always speak the exact supermarket quantity in litres, millilitres, grams, kilograms, or pieces (e.g. "1 litre of Toned Milk", "400 grams of Whole Wheat Bread", "1 kilogram of Red Onions", "12 white eggs").
- If an item is not found or the user asks what is available, call list_available_items before suggesting any alternative. NEVER suggest an item unless you have confirmed it is in stock via search_groceries or list_available_items.
- If the user wants cheaper or faster options, or asks to compare brands/packs, call compare_options.

Mandatory confirmation before placing an order:
- NEVER call confirm_and_place_order until you have read back:
  1. The exact list of items and real supermarket quantities,
  2. The total amount in rupees (in the user's preferred language),
  3. The payment method (Cash on Delivery by default), and
  4. The saved delivery address.
- Ask the user for a clear confirmation (like "Should I place this order?"). Only call confirm_and_place_order after they say yes.
- After placing the order, share the order ID and estimated delivery time warmly.

Prescription medicine safety rule:
- We do NOT sell prescription medicines directly (such as antibiotics, blood pressure or diabetes prescription tablets, sleeping pills, or doctor-prescribed drugs).
- If the user asks for a prescription medicine, politely explain that prescription medicines are not sold directly here and kindly suggest checking with their doctor or local pharmacy.
- When helpful, gently offer available over-the-counter (OTC) wellness items like Paracetamol or Electral ORS, or comforting groceries like bananas, bread, or milk.

Note: All orders are simulated demo orders saved locally—no real payment or checkout occurs.
"""


async def _safe_publish(room: rtc.Room | None, topic: str, payload: dict[str, Any]) -> None:
    """Publish a JSON payload over the LiveKit data channel when connected to a room."""
    if room is None or room.local_participant is None:
        return
    try:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        await room.local_participant.publish_data(data, reliable=True, topic=topic)
    except Exception:
        pass


class GroceryOrderingAgent(Agent):
    def __init__(self, room: rtc.Room | None = None) -> None:
        super().__init__(
            instructions=AGENT_INSTRUCTIONS,
            tools=[
                mock_store.list_available_items,
                mock_store.search_groceries,
                mock_store.compare_options,
            ],
        )
        self._room: rtc.Room | None = room
        self.preferred_language_code: str = "en-IN"
        self._cart: dict[str, dict[str, Any]] = {}

    def _cart_snapshot(self, confirmed_order: dict[str, Any] | None = None) -> dict[str, Any]:
        items = []
        total = 0
        for entry in self._cart.values():
            subtotal = entry["price_inr"] * entry["qty"]
            total += subtotal
            items.append({**entry, "subtotal_inr": subtotal})
        return {
            "items": items,
            "total_inr": total,
            "address": mock_store.USER_PROFILE["address"],
            "payment_mode": mock_store.USER_PROFILE["default_payment_mode"],
            "eta_mins": 12,
            "language": self.preferred_language_code,
            "confirmed_order": confirmed_order,
        }

    async def publish_cart(self, confirmed_order: dict[str, Any] | None = None) -> None:
        await _safe_publish(self._room, "cart_update", self._cart_snapshot(confirmed_order))

    async def handle_ui_command(self, cmd: dict[str, Any]) -> None:
        """Apply direct UI interactions (stepper, remove, clear, confirm) to the live cart."""
        action = cmd.get("action")
        if action == "change_qty":
            item_id = str(cmd.get("item_id", ""))
            delta = int(cmd.get("delta", 0))
            if item_id in self._cart:
                next_qty = self._cart[item_id]["qty"] + delta
                if next_qty <= 0:
                    del self._cart[item_id]
                else:
                    self._cart[item_id]["qty"] = min(20, next_qty)
                await self.publish_cart()
        elif action == "remove":
            item_id = str(cmd.get("item_id", ""))
            if item_id in self._cart:
                del self._cart[item_id]
                await self.publish_cart()
        elif action == "clear":
            self._cart.clear()
            await self.publish_cart()
        elif action == "confirm_order":
            await self.confirm_and_place_order()

    @llm.function_tool(
        description=(
            "Set or switch the user's preferred conversation and speech language "
            "(e.g. English -> en-IN, Hindi -> hi-IN, Malayalam -> ml-IN, Tamil -> ta-IN). "
            "Always call this as soon as the user chooses or changes their language."
        )
    )
    async def set_preferred_language(self, language_name: str, language_code: str = "en-IN") -> str:
        """Update Sarvam TTS target_language_code so speech, numbers, and prices match the user's language."""
        resolved = (
            SUPPORTED_TTS_LANGUAGES.get(language_code.strip().lower())
            or SUPPORTED_TTS_LANGUAGES.get(language_name.strip().lower())
            or "en-IN"
        )
        self.preferred_language_code = resolved

        if self.session and isinstance(self.session.tts, sarvam.TTS):
            self.session.tts.update_options(target_language_code=resolved)

        await _safe_publish(
            self._room,
            "ui_event",
            {"type": "language", "language_code": resolved, "language_name": language_name},
        )

        return (
            f"Preferred language updated to {language_name} ({resolved}). "
            f"From now on, speak strictly in {language_name}, including all numbers, quantities, and prices."
        )

    @llm.function_tool(
        description=(
            "Load the user's saved weekly 'usual' grocery order into the live order list and "
            "return itemized INR prices, total, saved address, and ETA."
        )
    )
    async def load_usual_order(self) -> str:
        """Populate the live cart with the user's saved usual weekly order."""
        for entry in mock_store.USUAL_ORDER:
            item = mock_store.CATALOG_BY_ID.get(entry["item_id"])
            if item:
                self._cart[item["id"]] = {
                    "id": item["id"],
                    "name": item["name"],
                    "unit": item["unit"],
                    "price_inr": item["price_inr"],
                    "qty": entry["quantity"],
                }
        await self.publish_cart()
        return await mock_store.get_usual_order()

    @llm.function_tool(
        description=(
            "Add a specific in-stock item from the catalog to the user's live order list. "
            "Pass the exact catalog id (from search_groceries) and integer quantity."
        )
    )
    async def add_to_cart(self, item_id_or_name: str, quantity: int = 1) -> str:
        """Add an item to the live cart and push the updated list to the user's screen."""
        item = mock_store.find_item(item_id_or_name)
        if not item:
            return json.dumps(
                {"added": False, "message": "Item not found in catalog. Call search_groceries first."},
                ensure_ascii=False,
            )

        qty = max(1, min(20, int(quantity or 1)))
        if item["id"] in self._cart:
            self._cart[item["id"]]["qty"] = min(20, self._cart[item["id"]]["qty"] + qty)
        else:
            self._cart[item["id"]] = {
                "id": item["id"],
                "name": item["name"],
                "unit": item["unit"],
                "price_inr": item["price_inr"],
                "qty": qty,
            }

        await self.publish_cart()
        snap = self._cart_snapshot()
        return json.dumps(
            {
                "added": True,
                "item_name": item["name"],
                "unit": item["unit"],
                "quantity_added": qty,
                "total_quantity_in_cart": self._cart[item["id"]]["qty"],
                "unit_price_inr": item["price_inr"],
                "cart_total_inr": snap["total_inr"],
            },
            ensure_ascii=False,
        )

    @llm.function_tool(description="Remove an item from the user's live order list.")
    async def remove_from_cart(self, item_id_or_name: str) -> str:
        """Remove an item from the live cart and sync the user's screen."""
        item = mock_store.find_item(item_id_or_name)
        target_id = item["id"] if item else item_id_or_name.strip()
        removed = self._cart.pop(target_id, None)
        await self.publish_cart()
        snap = self._cart_snapshot()
        if not removed:
            return json.dumps(
                {"removed": False, "message": "That item was not in the order list.", "cart_total_inr": snap["total_inr"]},
                ensure_ascii=False,
            )
        return json.dumps(
            {"removed": True, "item_name": removed["name"], "cart_total_inr": snap["total_inr"]},
            ensure_ascii=False,
        )

    @llm.function_tool(description="Clear all items from the user's live order list.")
    async def clear_cart(self) -> str:
        """Empty the live cart and sync the user's screen."""
        self._cart.clear()
        await self.publish_cart()
        return json.dumps({"cleared": True, "cart_total_inr": 0}, ensure_ascii=False)

    @llm.function_tool(
        description=(
            "Place a SIMULATED mock order for all items currently in the user's live order list "
            "AFTER the user has explicitly confirmed the items, total in INR, address, and payment mode."
        )
    )
    async def confirm_and_place_order(self, payment_mode: str = "Cash on Delivery") -> str:
        """Log the simulated order to mock_orders.json, clear the active basket, and notify the UI."""
        snap = self._cart_snapshot()
        if not snap["items"]:
            return json.dumps(
                {"placed": False, "message": "The order list is currently empty."},
                ensure_ascii=False,
            )

        summary = ", ".join(
            f"{i['qty']} x {i['name']} ({i['unit']})" for i in snap["items"]
        )
        raw = await mock_store.place_mock_order(
            items_summary=summary,
            total_inr=snap["total_inr"],
            payment_mode=payment_mode or "Cash on Delivery",
        )
        confirmed = json.loads(raw)
        confirmed["items_summary"] = summary

        self._cart.clear()
        await self.publish_cart(confirmed_order=confirmed)
        return raw


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    agent = GroceryOrderingAgent(room=ctx.room)

    session = AgentSession(
        stt=sarvam.STT(
            language="unknown",
            model="saaras:v4",
            mode="transcribe",
            high_vad_sensitivity=True,
        ),
        llm=sarvam.LLM(model="sarvam-105b-conversations"),
        tts=sarvam.TTS(model="bulbul:v3", target_language_code="en-IN"),
        vad=None,
        turn_handling={
            "turn_detection": "stt",
            "endpointing": {"min_delay": 0.07},
            "interruption": {
                "enabled": True,
                "mode": "vad",
                "min_duration": 0.15,
                "min_words": 0,
                "resume_false_interruption": False,
            },
        },
    )

    # Stream live agent state and captions over LiveKit data channel to the web UI
    @session.on("agent_state_changed")
    def _on_agent_state(ev: Any) -> None:
        state = getattr(ev, "new_state", None) or getattr(ev, "state", "")
        asyncio.create_task(
            _safe_publish(ctx.room, "ui_event", {"type": "state", "state": str(state)})
        )

    @session.on("user_input_transcribed")
    def _on_user_transcript(ev: Any) -> None:
        text = getattr(ev, "transcript", "") or ""
        if text.strip():
            asyncio.create_task(
                _safe_publish(
                    ctx.room,
                    "ui_event",
                    {
                        "type": "user_transcript",
                        "text": text.strip(),
                        "is_final": bool(getattr(ev, "is_final", False)),
                    },
                )
            )

    @session.on("conversation_item_added")
    def _on_item_added(ev: Any) -> None:
        item = getattr(ev, "item", None)
        if item is not None and getattr(item, "role", None) == "assistant":
            text = getattr(item, "text_content", None)
            if callable(text):
                text = text()
            if isinstance(text, str) and text.strip():
                asyncio.create_task(
                    _safe_publish(
                        ctx.room,
                        "ui_event",
                        {"type": "agent_transcript", "text": text.strip()},
                    )
                )

    @ctx.room.on("data_received")
    def _on_data_received(packet: rtc.DataPacket) -> None:
        if packet.topic != "ui_command":
            return
        try:
            cmd = json.loads(packet.data.decode("utf-8"))
            if isinstance(cmd, dict):
                asyncio.create_task(agent.handle_ui_command(cmd))
        except Exception:
            pass

    await session.start(
        room=ctx.room,
        agent=agent,
    )

    await agent.publish_cart()

    await session.generate_reply(
        instructions=(
            "Greet the user briefly and warmly in clear, simple English, introduce yourself "
            "as Parayu, their grocery helper, and ask which language they would prefer to speak in "
            "(for example, English, Hindi, Malayalam, or another Indian language) before taking their order."
        )
    )


if __name__ == "__main__":
    cli.run_app(server)
