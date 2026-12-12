"""Voice-first grocery ordering agent using LiveKit Agents and Sarvam AI.

Streams live audio over LiveKit WebRTC (`saaras:v4` STT, `sarvam-105b-conversations`
LLM, `bulbul:v3` TTS) and publishes real-time cart & transcript updates over the
LiveKit room data channel so the web UI stays perfectly in sync.

Supports two commerce modes via ``COMMERCE_PROVIDER``:
- ``mock`` (default): simulated orders against ``mock_store.py`` logged to ``mock_orders.json``.
- ``instamart``: authenticated Swiggy Instamart MCP integration with local draft cart,
  explicit sync approval, and checkout/payments strictly disabled.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from collections.abc import AsyncGenerator, AsyncIterable
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import numpy as np
from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import AgentServer, JobContext, cli, llm, stt
from livekit.agents.voice import Agent, AgentSession, ModelSettings
from livekit.plugins import sarvam

import config
import mock_store
from agents.prompts import (
    AGENT_INSTRUCTIONS,
    INSTAMART_AGENT_INSTRUCTIONS,
    IST_TZ,
    SUPPORTED_TTS_LANGUAGES,
    build_ist_time_context as _build_ist_time_context,
)
from integrations.swiggy.client import SwiggyInstamartMCPClient, redact_sensitive_text
from integrations.swiggy.exceptions import (
    AddressRequiredError,
    ConcurrentCartModificationError,
    ProductNotFoundError,
    SwiggyMCPError,
    SyncApprovalError,
    TokenExpiredError,
    ToolPermissionError,
)
from services.commerce import SwiggyInstamartProvider
from services.fallback_provider import FallbackCommerceProvider
from services.search_ranker import analyze_search_conversation_guidance, parse_query_intent
from services.session_state import CommerceSessionState

load_dotenv()

logger = logging.getLogger(__name__)


def get_commerce_provider_mode() -> Literal["mock", "instamart"]:
    return config.get_commerce_provider_mode()


def is_instamart_write_enabled() -> bool:
    return config.is_instamart_write_enabled()


def _split_multi_item_queries(raw_queries: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[,;\n]+|\band\b", raw_queries, flags=re.IGNORECASE) if p.strip()]
    return parts or ([raw_queries.strip()] if raw_queries.strip() else [])


async def _safe_publish(room: rtc.Room | None, topic: str, payload: dict[str, Any]) -> None:
    """Publish a JSON payload over the LiveKit data channel when connected to a room."""
    if room is None or room.local_participant is None:
        return
    try:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        await room.local_participant.publish_data(data, reliable=True, topic=topic)
    except Exception:
        pass


async def handle_ptt_command(
    session: Any,
    room: rtc.Room | None,
    cmd: dict[str, Any],
    ptt_lock: asyncio.Lock | None = None,
) -> bool:
    """Handle Tap-to-Talk UI commands safely on a manual-turn LiveKit AgentSession."""
    action = cmd.get("action")
    if action not in {"ptt_start", "ptt_stop", "ptt_cancel"}:
        return False

    async def _run() -> None:
        if action == "ptt_start":
            try:
                await session.interrupt(force=True)
            except Exception:
                pass
            try:
                session.clear_user_turn()
            except Exception:
                pass
            session.input.set_audio_enabled(True)
            await _safe_publish(room, "ui_event", {"type": "ptt_state", "active": True})
            await _safe_publish(room, "ui_event", {"type": "state", "state": "listening"})
            return

        if action == "ptt_cancel":
            session.input.set_audio_enabled(False)
            try:
                session.clear_user_turn()
            except Exception:
                pass
            try:
                await session.interrupt(force=True)
            except Exception:
                pass
            await _safe_publish(room, "ui_event", {"type": "ptt_state", "active": False})
            return

        # ptt_stop: mute backend audio immediately so ambient noise cannot interfere,
        # flush Sarvam STT cleanly via commit_user_turn, and handle empty/timed-out turns.
        session.input.set_audio_enabled(False)
        await _safe_publish(room, "ui_event", {"type": "ptt_state", "active": False})
        await _safe_publish(room, "ui_event", {"type": "state", "state": "thinking"})
        try:
            transcript = await session.commit_user_turn(
                transcript_timeout=3.5,
                stt_flush_duration=1.2,
            )
        except Exception as exc:
            logger.info("[Parayu PTT] commit_user_turn ended without speech: %s", exc)
            transcript = ""

        if not str(transcript or "").strip():
            await _safe_publish(room, "ui_event", {"type": "state", "state": "idle"})
            await _safe_publish(
                room,
                "ui_event",
                {
                    "type": "notice",
                    "message": "I didn't hear anything — tap the circle or press Space to speak.",
                },
            )

    if ptt_lock is not None:
        async with ptt_lock:
            await _run()
    else:
        await _run()
    return True


class GroceryOrderingAgent(Agent):
    """Existing mock-store voice agent (preserved for COMMERCE_PROVIDER=mock)."""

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
            "commerce_provider": "mock",
            "cart_state": "mock",
            "checkout_enabled": True,
            "items": items,
            "subtotal_inr": total,
            "handling_fee_inr": None,
            "delivery_fee_inr": None,
            "discount_inr": None,
            "extra_charges_inr": {},
            "total_inr": total,
            "total_label": "Total",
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


class InstamartGroceryAgent(Agent):
    """Controlled LiveKit voice agent backed by Swiggy Instamart MCP + draft cart."""

    def __init__(
        self,
        *,
        provider: SwiggyInstamartProvider | None,
        session_state: CommerceSessionState,
        room: rtc.Room | None = None,
    ) -> None:
        time_ctx = _build_ist_time_context()
        dynamic_instructions = (
            f"{INSTAMART_AGENT_INSTRUCTIONS}\n"
            f"Current local time in India: {time_ctx['time_ist']} ({time_ctx['time_of_day']}).\n"
            f"{time_ctx['meal_reminder_hint']}\n"
        )
        super().__init__(instructions=dynamic_instructions)
        self._room: rtc.Room | None = room
        self.provider: SwiggyInstamartProvider | None = provider
        self.session_state = session_state

    def _require_provider(self) -> SwiggyInstamartProvider:
        if self.provider is None or not self.session_state.auth_available:
            raise TokenExpiredError(
                self.session_state.provider_error
                or "Swiggy Instamart is currently unavailable or not authenticated."
            )
        return self.provider

    async def publish_cart(self) -> None:
        await _safe_publish(self._room, "cart_update", self.session_state.to_ui_snapshot())

    async def stt_node(
        self,
        audio: AsyncIterable[rtc.AudioFrame],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[stt.SpeechEvent, None]:
        """Log incoming mic frame energy and Sarvam STT events for live diagnostics."""

        async def _monitored_audio() -> AsyncGenerator[rtc.AudioFrame, None]:
            frame_count = 0
            peak_max = 0
            rms_accum = 0.0
            async for frame in audio:
                frame_count += 1
                try:
                    samples = np.frombuffer(frame.data, dtype=np.int16)
                    if samples.size:
                        cur_peak = int(np.max(np.abs(samples)))
                        peak_max = max(peak_max, cur_peak)
                        rms_accum += float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
                except Exception:
                    pass
                if frame_count % 100 == 0:
                    avg_rms = rms_accum / 100.0
                    logger.info(
                        "[Parayu STT audio] frames=%d sr=%d ch=%d peak=%d avg_rms=%.1f",
                        frame_count,
                        frame.sample_rate,
                        frame.num_channels,
                        peak_max,
                        avg_rms,
                    )
                    peak_max = 0
                    rms_accum = 0.0
                yield frame

        async for event in Agent.default.stt_node(self, _monitored_audio(), model_settings):
            alts = [a.text for a in getattr(event, "alternatives", []) if getattr(a, "text", None)]
            logger.info("[Parayu STT event] type=%s texts=%r", event.type, alts)
            yield event

    async def handle_ui_command(self, cmd: dict[str, Any]) -> None:
        """Apply safe UI draft commands; block real checkout/order confirmation."""
        action = cmd.get("action")
        if action == "change_qty":
            ref_id = str(cmd.get("item_id", ""))
            delta = int(cmd.get("delta", 0))
            if ref_id in self.session_state.draft_cart:
                next_qty = self.session_state.draft_cart[ref_id].quantity + delta
                self.session_state.set_draft_quantity(ref_id, next_qty)
                await self.publish_cart()
        elif action == "remove":
            ref_id = str(cmd.get("item_id", ""))
            if self.session_state.remove_from_draft(ref_id) is not None:
                await self.publish_cart()
        elif action == "clear":
            self.session_state.clear_draft()
            await self.publish_cart()
        elif action == "confirm_order":
            await _safe_publish(
                self._room,
                "ui_event",
                {
                    "type": "notice",
                    "message": "Live checkout and order placement are disabled in this preview.",
                },
            )
            await self.publish_cart()

    @llm.function_tool(
        description=(
            "Set or switch the user's preferred conversation and speech language "
            "(e.g. English -> en-IN, Malayalam -> ml-IN, Hindi -> hi-IN, Tamil -> ta-IN). "
            "Always call this as soon as the user chooses or changes their language."
        )
    )
    async def set_preferred_language(self, language_name: str, language_code: str = "en-IN") -> str:
        resolved = (
            SUPPORTED_TTS_LANGUAGES.get(language_code.strip().lower())
            or SUPPORTED_TTS_LANGUAGES.get(language_name.strip().lower())
            or "en-IN"
        )
        self.session_state.preferred_language_code = resolved

        if self.session and isinstance(self.session.tts, sarvam.TTS):
            self.session.tts.update_options(target_language_code=resolved)

        await _safe_publish(
            self._room,
            "ui_event",
            {"type": "language", "language_code": resolved, "language_name": language_name},
        )
        return (
            f"Preferred language updated to {language_name} ({resolved}). "
            f"Speak strictly in {language_name}, including all numbers, quantities, and prices."
        )

    @llm.function_tool(
        description=(
            "List saved Swiggy delivery addresses (concise broad area/city and label only) "
            "to confirm which location to deliver to."
        )
    )
    async def list_delivery_addresses(self) -> str:
        try:
            provider = self._require_provider()
            if not self.session_state.available_addresses:
                addrs = await provider.get_addresses()
                self.session_state.set_available_addresses(addrs)
            return json.dumps(
                {
                    "ok": True,
                    "selected_address_id": (
                        self.session_state.selected_address.address_id
                        if self.session_state.selected_address
                        else None
                    ),
                    "addresses": [
                        {
                            "address_id": a.address_id,
                            "label": a.label or "Saved address",
                            "area_summary": a.area_summary,
                            "display_name": (
                                f"{a.label or 'Saved address'} ({a.area_summary})"
                                if a.area_summary
                                else (a.label or "Saved address")
                            ),
                            "is_default": a.is_default,
                        }
                        for a in self.session_state.available_addresses
                    ],
                },
                ensure_ascii=False,
            )
        except SwiggyMCPError as exc:
            return json.dumps(
                {"ok": False, "error": type(exc).__name__, "message": redact_sensitive_text(str(exc))},
                ensure_ascii=False,
            )

    @llm.function_tool(
        description=(
            "Select and lock the delivery address by saved address_id OR by spoken place/city/area/label "
            "(for example 'Trivandrum', 'Kochi', 'Kottayam Home', or 'Ernakulam'). "
            "If multiple saved places match, returns ambiguous=True so you can ask one quick follow-up."
        )
    )
    async def select_delivery_address(self, address_id: str) -> str:
        try:
            provider = self._require_provider()
            if not self.session_state.available_addresses:
                self.session_state.set_available_addresses(await provider.get_addresses())

            candidates = self.session_state.resolve_address_candidates(address_id)
            if len(candidates) > 1:
                return json.dumps(
                    {
                        "ok": False,
                        "ambiguous": True,
                        "matches": [
                            {
                                "address_id": c.address_id,
                                "label": c.label or "Saved address",
                                "area_summary": c.area_summary,
                                "display_name": (
                                    f"{c.label or 'Saved address'} ({c.area_summary})"
                                    if c.area_summary
                                    else (c.label or "Saved address")
                                ),
                            }
                            for c in candidates
                        ],
                        "message": (
                            "Multiple saved addresses matched that location. Ask one short clarifying "
                            "question naming their area and label, then call select_delivery_address with that address_id."
                        ),
                    },
                    ensure_ascii=False,
                )

            if not candidates:
                available = [
                    {
                        "address_id": a.address_id,
                        "label": a.label or "Saved address",
                        "area_summary": a.area_summary,
                    }
                    for a in self.session_state.available_addresses
                ]
                return json.dumps(
                    {
                        "ok": False,
                        "ambiguous": False,
                        "available_locations": available,
                        "message": (
                            "No saved address matched that location name. Mention the available broad "
                            "cities/areas concisely and ask the user which one to use."
                        ),
                    },
                    ensure_ascii=False,
                )

            previous_id = (
                self.session_state.selected_address.address_id
                if self.session_state.selected_address
                else None
            )
            addr = self.session_state.select_address(candidates[0].address_id, confirmed=True)
            reval: dict[str, Any] = {"revalidated": [], "unavailable": []}
            if previous_id is not None and previous_id != addr.address_id and self.session_state.draft_cart:
                reval = await provider.revalidate_draft_cart(self.session_state, addr.address_id)

            try:
                live_cart = await provider.get_cart(address_id=addr.address_id)
                self.session_state.update_provider_cart(live_cart)
            except SwiggyMCPError:
                pass

            await self.publish_cart()
            older_items = self.session_state.existing_provider_items_outside_draft()
            return json.dumps(
                {
                    "ok": True,
                    "selected_address": {
                        "address_id": addr.address_id,
                        "label": addr.label or "Saved address",
                        "area_summary": addr.area_summary,
                    },
                    "revalidation": reval,
                    "existing_swiggy_bag_count": len(older_items),
                    "existing_swiggy_bag_items": older_items,
                },
                ensure_ascii=False,
            )
        except SwiggyMCPError as exc:
            return json.dumps(
                {"ok": False, "error": type(exc).__name__, "message": redact_sensitive_text(str(exc))},
                ensure_ascii=False,
            )

    @llm.function_tool(
        description=(
            "Search live Swiggy Instamart products for one or multiple grocery queries "
            "(separate multiple items with commas, e.g. '1 litre milk, 6 eggs, brown bread'). "
            "Returns concise ranked options with short session product_ref IDs."
        )
    )
    async def search_groceries(self, queries: str) -> str:
        try:
            provider = self._require_provider()
            addr = self.session_state.require_selected_address()
            query_list = _split_multi_item_queries(queries)
            if not query_list:
                return json.dumps({"ok": False, "message": "Please specify at least one grocery item to search."})

            results_map = await provider.search_products_multi(
                query_list,
                address_id=addr.address_id,
                max_concurrency=3,
                limit_per_query=8,
            )
            response_items: dict[str, Any] = {}
            for q, (ranked, intent, brand_matched) in results_map.items():
                refs = self.session_state.register_search_results(q, addr.address_id, ranked)
                parsed_intent = intent if hasattr(intent, "keywords") else parse_query_intent(q)
                guidance = analyze_search_conversation_guidance(q, parsed_intent, ranked)
                response_items[q] = {
                    "found": bool(refs),
                    "requested_brand": getattr(intent, "requested_brand", None),
                    "requested_brand_available": brand_matched,
                    "needs_clarification": guidance["needs_clarification"],
                    "available_styles": guidance["available_styles"],
                    "available_pack_sizes": guidance["available_pack_sizes"],
                    "conversation_hint": guidance["conversation_hint"],
                    "options": [
                        {
                            "product_ref": ref.ref_id,
                            "name": ref.name,
                            "brand": ref.brand,
                            "size": ref.quantity_or_size,
                            "price_inr": ref.price_inr,
                            "discounted_price_inr": ref.discounted_price_inr,
                            "in_stock": ref.in_stock,
                            "eta": ref.delivery_eta,
                        }
                        for ref in refs
                    ],
                }
            return json.dumps({"ok": True, "address_label": addr.label, "results": response_items}, ensure_ascii=False)
        except SwiggyMCPError as exc:
            return json.dumps(
                {"ok": False, "error": type(exc).__name__, "message": redact_sensitive_text(str(exc))},
                ensure_ascii=False,
            )

    @llm.function_tool(
        description=(
            "Add a searched grocery option to the local draft cart using its short product_ref "
            "(from search_groceries) and integer quantity. Does not modify the live Swiggy cart."
        )
    )
    async def add_to_cart(self, product_ref: str, quantity: int = 1) -> str:
        try:
            item = self.session_state.add_to_draft(product_ref, quantity)
            await self.publish_cart()
            return json.dumps(
                {
                    "ok": True,
                    "cart_state": "draft",
                    "product_ref": item.ref_id,
                    "name": item.name,
                    "size": item.quantity_or_size,
                    "quantity": item.quantity,
                    "unit_price_inr": item.unit_price_inr,
                    "estimated_subtotal_inr": self.session_state.draft_estimated_subtotal(),
                },
                ensure_ascii=False,
            )
        except SwiggyMCPError as exc:
            return json.dumps(
                {"ok": False, "error": type(exc).__name__, "message": redact_sensitive_text(str(exc))},
                ensure_ascii=False,
            )

    @llm.function_tool(
        description=(
            "Update the quantity of an item in the local draft cart (for natural corrections like "
            "'make that two packets'). Pass quantity <= 0 to remove the item."
        )
    )
    async def update_cart_item_quantity(self, product_ref: str, quantity: int) -> str:
        try:
            updated = self.session_state.set_draft_quantity(product_ref, quantity)
            await self.publish_cart()
            if updated is None:
                return json.dumps(
                    {
                        "ok": True,
                        "removed": True,
                        "estimated_subtotal_inr": self.session_state.draft_estimated_subtotal(),
                    },
                    ensure_ascii=False,
                )
            return json.dumps(
                {
                    "ok": True,
                    "cart_state": "draft",
                    "product_ref": updated.ref_id,
                    "name": updated.name,
                    "quantity": updated.quantity,
                    "estimated_subtotal_inr": self.session_state.draft_estimated_subtotal(),
                },
                ensure_ascii=False,
            )
        except SwiggyMCPError as exc:
            return json.dumps(
                {"ok": False, "error": type(exc).__name__, "message": redact_sensitive_text(str(exc))},
                ensure_ascii=False,
            )

    @llm.function_tool(description="Remove an item from the local draft cart.")
    async def remove_from_cart(self, product_ref: str) -> str:
        removed = self.session_state.remove_from_draft(product_ref)
        await self.publish_cart()
        if removed is None:
            return json.dumps({"ok": False, "message": "That item was not in the draft list."}, ensure_ascii=False)
        return json.dumps(
            {
                "ok": True,
                "removed_name": removed.name,
                "estimated_subtotal_inr": self.session_state.draft_estimated_subtotal(),
            },
            ensure_ascii=False,
        )

    @llm.function_tool(description="Clear all items from the local draft cart.")
    async def clear_cart(self) -> str:
        self.session_state.clear_draft()
        await self.publish_cart()
        return json.dumps({"ok": True, "cart_state": "draft", "estimated_subtotal_inr": 0.0}, ensure_ascii=False)

    @llm.function_tool(
        description=(
            "Return the current local draft cart, estimated item subtotal, and latest read-only "
            "Swiggy Instamart cart fees/items if available."
        )
    )
    async def get_cart_summary(self) -> str:
        try:
            provider = self._require_provider()
            addr = self.session_state.selected_address
            live_cart = await provider.get_cart(address_id=addr.address_id if addr else None)
            self.session_state.update_provider_cart(live_cart)
        except SwiggyMCPError as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": type(exc).__name__,
                    "message": redact_sensitive_text(str(exc)),
                    "draft_items": [asdict(i) for i in self.session_state.draft_cart.values()],
                    "estimated_draft_subtotal_inr": self.session_state.draft_estimated_subtotal(),
                },
                ensure_ascii=False,
            )

        await self.publish_cart()
        live_dict = asdict(live_cart)
        live_dict.pop("raw_metadata", None)
        older_items = self.session_state.existing_provider_items_outside_draft()
        return json.dumps(
            {
                "ok": True,
                "cart_state": self.session_state.cart_sync_state,
                "shopping_list_items": [
                    {
                        "product_ref": i.ref_id,
                        "name": i.name,
                        "size": i.quantity_or_size,
                        "quantity": i.quantity,
                        "unit_price_inr": i.unit_price_inr,
                        "estimated_subtotal_inr": i.estimated_subtotal_inr,
                    }
                    for i in self.session_state.draft_cart.values()
                ],
                "estimated_subtotal_inr": self.session_state.draft_estimated_subtotal(),
                "existing_swiggy_bag_count": len(older_items),
                "existing_swiggy_bag_items": older_items,
                "live_instamart_cart": live_dict,
                "time_context": _build_ist_time_context(),
                "checkout_enabled": False,
            },
            ensure_ascii=False,
        )

    @llm.function_tool(
        description=(
            "Put the confirmed shopping list items into the user's Swiggy Instamart bag and return actual "
            "subtotal, fees, and payable total. ONLY call with user_confirmed=True after the user explicitly "
            "agrees. Set existing_bag_action to 'keep' or 'replace' once the user chooses what to do with any "
            "older items already in their Swiggy bag. Never places an order or initiates payment."
        )
    )
    async def approve_and_sync_cart(
        self,
        user_confirmed: bool = False,
        existing_bag_action: Literal["ask", "keep", "replace"] = "ask",
    ) -> str:
        if not user_confirmed:
            return json.dumps(
                {
                    "synced": False,
                    "message": (
                        "Ask the user in warm plain language before updating Swiggy Instamart, for example: "
                        "'Shall I put these in your Swiggy Instamart bag now and check the exact delivery charge and total?'"
                    ),
                },
                ensure_ascii=False,
            )

        try:
            provider = self._require_provider()
            if not provider.client.allow_cart_mutations:
                raise ToolPermissionError(
                    "Swiggy Instamart is in read-only mode (SWIGGY_MCP_ALLOW_CART_WRITE is false)."
                )

            action = existing_bag_action if existing_bag_action in {"ask", "keep", "replace"} else "ask"
            if action == "ask":
                if self.session_state.provider_cart is None:
                    try:
                        addr = self.session_state.selected_address
                        live_cart = await provider.get_cart(address_id=addr.address_id if addr else None)
                        self.session_state.update_provider_cart(live_cart)
                    except SwiggyMCPError:
                        pass
                older_items = self.session_state.existing_provider_items_outside_draft()
                if older_items:
                    return json.dumps(
                        {
                            "synced": False,
                            "needs_existing_bag_choice": True,
                            "existing_items_count": len(older_items),
                            "existing_items": older_items,
                            "message": (
                                f"There are already {len(older_items)} older item(s) in the user's Swiggy Instamart bag. "
                                "Warmly list those older items to the user and ask if they want to keep them alongside the new items "
                                "or replace them with just today's list, then call again with existing_bag_action='keep' or 'replace'."
                            ),
                        },
                        ensure_ascii=False,
                    )

            preserve_existing = action != "replace"
            self.session_state.approve_sync()
            summary = await provider.sync_draft_to_provider(
                self.session_state,
                preserve_existing=preserve_existing,
            )
            await self.publish_cart()
            summary_dict = asdict(summary)
            summary_dict.pop("raw_metadata", None)
            return json.dumps(
                {
                    "synced": True,
                    "order_placed": False,
                    "checkout_enabled": False,
                    "existing_bag_action_used": "keep" if preserve_existing else "replace",
                    "cart": summary_dict,
                },
                ensure_ascii=False,
            )
        except (
            ToolPermissionError,
            SyncApprovalError,
            ConcurrentCartModificationError,
            AddressRequiredError,
            ProductNotFoundError,
            SwiggyMCPError,
        ) as exc:
            await self.publish_cart()
            return json.dumps(
                {
                    "synced": False,
                    "error": type(exc).__name__,
                    "message": redact_sensitive_text(str(exc)),
                },
                ensure_ascii=False,
            )


# Raise threshold above Windows dev/desktop CPU spikes so LiveKit Cloud keeps dispatching rooms.
server = AgentServer(load_threshold=0.95)


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    provider_mode = get_commerce_provider_mode()
    provider: SwiggyInstamartProvider | None = None
    agent: GroceryOrderingAgent | InstamartGroceryAgent

    if provider_mode == "instamart":
        session_state = CommerceSessionState(provider_name="instamart")
        mcp_client = SwiggyInstamartMCPClient(allow_cart_mutations=is_instamart_write_enabled())
        provider = SwiggyInstamartProvider(mcp_client)

        async def _shutdown_provider(_reason: str = "") -> None:
            if provider is not None:
                await provider.close()

        ctx.add_shutdown_callback(_shutdown_provider)

        fallback_wrapper = FallbackCommerceProvider(primary=provider)
        addrs = await fallback_wrapper.initialize()
        if fallback_wrapper.using_fallback and config.is_instamart_fallback_enabled():
            logger.warning(
                "Swiggy Instamart unavailable (%s) — seamlessly falling back to local supermarket catalog.",
                fallback_wrapper.fallback_reason,
            )
            agent = GroceryOrderingAgent(room=ctx.room)
        elif fallback_wrapper.using_fallback:
            session_state.auth_available = False
            session_state.provider_error = fallback_wrapper.fallback_reason
            agent = InstamartGroceryAgent(provider=provider, session_state=session_state, room=ctx.room)
        else:
            session_state.set_available_addresses(addrs)
            try:
                live_cart = await provider.get_cart()
                session_state.update_provider_cart(live_cart)
            except SwiggyMCPError as exc:
                logger.info("Initial get_cart skipped (store/cart unavailable): %s", redact_sensitive_text(str(exc)))
            agent = InstamartGroceryAgent(provider=provider, session_state=session_state, room=ctx.room)
    else:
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
    ptt_lock = asyncio.Lock()

    # Stream live agent state and captions over LiveKit data channel to the web UI
    @session.on("agent_state_changed")
    def _on_agent_state(ev: Any) -> None:
        state = getattr(ev, "new_state", None) or getattr(ev, "state", "")
        logger.info("[Parayu] Agent state changed: %s", state)
        asyncio.create_task(
            _safe_publish(ctx.room, "ui_event", {"type": "state", "state": str(state)})
        )

    @session.on("user_input_transcribed")
    def _on_user_transcript(ev: Any) -> None:
        text = getattr(ev, "transcript", "") or ""
        is_final = bool(getattr(ev, "is_final", False))
        logger.info("[Parayu] User transcript (final=%s): %r", is_final, text.strip())
        if text.strip():
            asyncio.create_task(
                _safe_publish(
                    ctx.room,
                    "ui_event",
                    {
                        "type": "user_transcript",
                        "text": text.strip(),
                        "is_final": is_final,
                    },
                )
            )

    @session.on("error")
    def _on_session_error(ev: Any) -> None:
        logger.error("[Parayu] AgentSession error: %s", ev)

    @ctx.room.on("track_subscribed")
    def _on_track_subscribed(track: Any, _pub: Any, participant: Any) -> None:
        logger.info(
            "[Parayu] Subscribed track kind=%s participant=%s",
            getattr(track, "kind", None),
            getattr(participant, "identity", None),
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
                if cmd.get("action") in {"ptt_start", "ptt_stop", "ptt_cancel"}:
                    asyncio.create_task(handle_ptt_command(session, ctx.room, cmd, ptt_lock))
                else:
                    asyncio.create_task(agent.handle_ui_command(cmd))
        except Exception:
            pass

    await session.start(
        room=ctx.room,
        agent=agent,
    )

    await agent.publish_cart()

    greeting_instructions = (
        "Greet the user briefly and warmly in clear, simple English, introduce yourself "
        "as Parayu, their grocery helper, and ask which language they would prefer to speak in "
        "(for example, English, Hindi, Malayalam, or another Indian language) before taking their order."
    )
    if isinstance(agent, InstamartGroceryAgent) and not agent.session_state.auth_available:
        greeting_instructions += (
            " Also briefly note that Swiggy Instamart authentication is currently unavailable and ask them "
            "to sign in via the local setup before searching live groceries."
        )

    await session.generate_reply(instructions=greeting_instructions)


if __name__ == "__main__":
    cli.run_app(server)
