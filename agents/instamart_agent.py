"""Voice agent backed by Swiggy Instamart MCP (``COMMERCE_PROVIDER=instamart``).

Edits go to a local draft list; ``approve_and_sync_cart`` copies it into the person's
Swiggy bag only after they agree. Checkout and payment are never reachable from here.
Like the mock agent, ``add_items`` handles a whole spoken order in one call: specific
requests are added, open ones ("milk" when the store has several types or pack sizes) come
back as ``needs_choice`` unless a remembered choice settles them, and a different size or
type of something already on the list comes back as ``already_in_order``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from typing import Any, Literal

from livekit import rtc
from livekit.agents import llm

from agents.mock_agent import parse_item_request
from agents.prompts import INSTAMART_AGENT_INSTRUCTIONS, build_ist_time_context
from agents.voice import LanguageAwareAgent, safe_publish
from integrations.swiggy.client import redact_sensitive_text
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
from services.order_clarity import open_questions, request_kind
from services.preferences import PreferenceMemory
from services.session_state import CommerceSessionState, DraftCartItem, SessionProductRef

_WORD_RE = re.compile(r"[^\s,.;:!?()/&+\-\"']+")
_NAME_FILLER = frozenset({"the", "a", "an", "one", "that", "this", "please", "remove", "of", "pack", "packet"})


def split_multi_item_queries(raw_queries: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[,;\n]+|\band\b", raw_queries, flags=re.IGNORECASE) if p.strip()]
    return parts or ([raw_queries.strip()] if raw_queries.strip() else [])


def _error(exc: Exception, **extra: Any) -> str:
    return json.dumps(
        {"ok": False, "error": type(exc).__name__, "message": redact_sensitive_text(str(exc)), **extra},
        ensure_ascii=False,
    )


def _ref_brief(ref: SessionProductRef) -> dict[str, Any]:
    return {
        "product_ref": ref.ref_id,
        "name": ref.name,
        "brand": ref.brand,
        "size": ref.quantity_or_size,
        "price_inr": ref.effective_price_inr,
        "in_stock": ref.in_stock,
    }


class InstamartGroceryAgent(LanguageAwareAgent):
    """Controlled LiveKit voice agent backed by Swiggy Instamart MCP + draft cart."""

    def __init__(
        self,
        *,
        provider: SwiggyInstamartProvider | None,
        session_state: CommerceSessionState,
        room: rtc.Room | None = None,
        memory: PreferenceMemory | None = None,
    ) -> None:
        super().__init__(instructions=INSTAMART_AGENT_INSTRUCTIONS, room=room)
        self.provider: SwiggyInstamartProvider | None = provider
        self.session_state = session_state
        self._memory = memory or PreferenceMemory("instamart")
        # kind of item ("milk") per product_ref, from the request whose search found it
        self._ref_kind: dict[str, str] = {}
        # options offered after the person said to keep what is already on the list
        self._ok_alongside: set[str] = set()
        # (list fingerprint, user messages so far) when the list was last read back
        self._readback: tuple[str, int] | None = None

    def _list_fingerprint(self) -> str:
        """The exact list the person is approving: delivery address plus each item and quantity."""
        addr = self.session_state.selected_address
        canonical = json.dumps(
            {
                "address": addr.address_id if addr else None,
                "items": sorted((i.ref_id, int(i.quantity)) for i in self.session_state.draft_cart.values()),
            },
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _list_for_read_back(self) -> dict[str, Any]:
        return {
            "shopping_list_items": [
                {"name": i.name, "size": i.quantity_or_size, "quantity": i.quantity,
                 "estimated_subtotal_inr": i.estimated_subtotal_inr}
                for i in self.session_state.draft_cart.values()
            ],
            "estimated_subtotal_inr": self.session_state.draft_estimated_subtotal(),
            "delivery_area": self.session_state.selected_address.area_summary
            if self.session_state.selected_address
            else None,
        }

    def _record_read_back(self) -> None:
        self._readback = (self._list_fingerprint(), self.user_turn_count())

    def _require_provider(self) -> SwiggyInstamartProvider:
        if self.provider is None or not self.session_state.auth_available:
            raise TokenExpiredError(
                self.session_state.provider_error
                or "Swiggy Instamart is currently unavailable or not authenticated."
            )
        return self.provider

    async def publish_cart(self) -> None:
        snapshot = self.session_state.to_ui_snapshot()
        snapshot["language"] = self.tts_language
        await safe_publish(self._room, "cart_update", snapshot)

    def resolve_draft_ref(self, text: str) -> list[str]:
        """Match a product_ref or the person's words ("the bread") against the draft list."""
        key = (text or "").strip()
        if key in self.session_state.draft_cart:
            return [key]
        words = {w for w in _WORD_RE.findall(key.lower()) if w not in _NAME_FILLER}
        if not words:
            return []
        scored: list[tuple[int, str]] = []
        for ref_id, item in self.session_state.draft_cart.items():
            hay = set(_WORD_RE.findall(f"{item.name} {item.brand or ''} {item.quantity_or_size or ''}".lower()))
            hay |= {w[:-1] for w in hay if len(w) > 3 and w.endswith("s")}
            hits = sum(1 for w in words if w in hay or (len(w) > 3 and w.endswith("s") and w[:-1] in hay))
            if hits:
                scored.append((hits, ref_id))
        if not scored:
            return []
        best = max(h for h, _ in scored)
        return [ref_id for h, ref_id in scored if h == best]

    async def handle_ui_command(self, cmd: dict[str, Any]) -> None:
        """Apply safe UI draft commands; block real checkout/order confirmation."""
        action = cmd.get("action")
        ref_id = str(cmd.get("item_id", ""))
        if action == "change_qty" and ref_id in self.session_state.draft_cart:
            try:
                delta = int(cmd.get("delta", 0))
            except (TypeError, ValueError):
                return
            next_qty = self.session_state.draft_cart[ref_id].quantity + delta
            self.session_state.set_draft_quantity(ref_id, next_qty)
            await self.publish_cart()
        elif action == "remove":
            if self.session_state.remove_from_draft(ref_id) is not None:
                await self.publish_cart()
        elif action == "clear":
            self.session_state.clear_draft()
            await self.publish_cart()
        elif action == "confirm_order":
            await safe_publish(
                self._room,
                "ui_event",
                {"type": "notice", "message": "Live checkout and order placement are disabled in this preview."},
            )
            await self.publish_cart()


    # ----- choosing products ------------------------------------------------------------

    def _kind_of(self, ref_id: str, name: str | None) -> str | None:
        return self._ref_kind.get(ref_id) or request_kind(name or "")

    def _lines_of_kind(self, kind: str | None) -> list[DraftCartItem]:
        if not kind:
            return []
        return [i for i in self.session_state.draft_cart.values() if self._kind_of(i.ref_id, i.name) == kind]

    @staticmethod
    def _line_brief(item: DraftCartItem) -> dict[str, Any]:
        return {"product_ref": item.ref_id, "name": item.name, "size": item.quantity_or_size, "quantity": item.quantity}

    def _remembered(self, kind: str | None, refs: list[SessionProductRef]) -> SessionProductRef | None:
        """The option the person chose for this kind of item before: same product, else same name."""
        saved = self._memory.get(kind)
        if not saved:
            return None
        for ref in refs:
            if ref.product_id == saved.get("product_id") and (ref.spin_id or None) == (saved.get("spin_id") or None):
                return ref
        for ref in refs:
            if ref.name == saved.get("name"):
                return ref
        return None

    def _remember(self, ref: SessionProductRef) -> None:
        self._memory.remember(
            self._kind_of(ref.ref_id, ref.name),
            {"product_id": ref.product_id, "spin_id": ref.spin_id, "name": ref.name, "size": ref.quantity_or_size},
        )

    def _add(self, ref: SessionProductRef, count: int, asked: str, *, chosen_by: str,
             others: list[SessionProductRef] | None = None, status: str = "added") -> dict[str, Any]:
        try:
            item = self.session_state.add_to_draft(ref.ref_id, count)
        except SwiggyMCPError as exc:
            return {"asked": asked, "status": "unavailable", "message": redact_sensitive_text(str(exc))}
        result: dict[str, Any] = {"asked": asked, "status": status, "chosen_by": chosen_by,
                                  "added": {**_ref_brief(ref), "quantity_in_list": item.quantity}}
        if others:
            result["other_choices"] = [_ref_brief(r) for r in others]
        return result

    def _resolve_one(self, count: int, asked: str, refs: list[SessionProductRef], ask: list[str],
                     types: list[str], keep_existing: bool) -> dict[str, Any]:
        """Decide what one request becomes: added, a question, or a conflict with the list."""
        in_stock = [r for r in refs if r.in_stock is not False]
        if not in_stock:
            return {"asked": asked, "status": "not_available"}
        kind = self._kind_of(in_stock[0].ref_id, asked)
        if "which_items" in ask:
            return {"asked": asked, "status": "needs_choice", "ask_about": ask,
                    "options": [_ref_brief(r) for r in in_stock[:6]]}
        if keep_existing:
            self._ok_alongside.update(r.ref_id for r in in_stock)
        keep_existing = keep_existing or (not ask and in_stock[0].ref_id in self._ok_alongside)

        existing = self._lines_of_kind(kind)
        if existing and not keep_existing:
            if ask:
                # An open request for something already on the list: more of the same.
                if len(existing) == 1:
                    ref = self.session_state.product_refs.get(existing[0].ref_id)
                    if ref is not None:
                        return self._add(ref, count, asked, chosen_by="already_in_list", status="added_to_existing")
            else:
                same = [i for i in existing if i.ref_id == in_stock[0].ref_id]
                if same:
                    return self._add(in_stock[0], count, asked, chosen_by="already_in_list", status="added_to_existing")
            return {"asked": asked, "requested_count": count, "status": "already_in_order",
                    "in_list": [self._line_brief(i) for i in existing],
                    "options": [_ref_brief(r) for r in in_stock[:4]]}

        if ask:
            saved = self._remembered(kind, in_stock)
            if saved is None:
                return {"asked": asked, "requested_count": count, "status": "needs_choice", "ask_about": ask,
                        "available_types": types, "options": [_ref_brief(r) for r in in_stock[:4]]}
            return self._add(saved, count, asked, chosen_by="saved_preference")
        self._remember(in_stock[0])
        return self._add(in_stock[0], count, asked, chosen_by="named", others=in_stock[1:3])

    # ----- tools ------------------------------------------------------------------------

    @llm.function_tool(
        description=(
            "Add groceries to the shopping list. Pass every item the person mentioned in one call. "
            "Each entry is '<count> x <item as they described it, in English, with any size, type "
            "or brand they said>', e.g. '2 x 500 ml milk', '1 x brown bread', or a product_ref they "
            "chose from options. Per item the result is one of: added (chosen_by saved_preference "
            "means it is what they picked last time: mention it); added_to_existing (more of "
            "something already on the list); needs_choice (several types or pack sizes fit: ask "
            "one short question naming the options, then call again with the chosen product_ref); "
            "already_in_order (a different size or type of something already on the list: ask "
            "whether to replace it, using swap_item, or have both, calling again with "
            "keep_existing=true); brand_unavailable; not_available. Needs a delivery location first."
        )
    )
    async def add_items(self, items: list[str], keep_existing: bool = False) -> str:
        try:
            provider = self._require_provider()
            addr = self.session_state.require_selected_address()
        except SwiggyMCPError as exc:
            return _error(exc, needs_delivery_location=isinstance(exc, AddressRequiredError))

        parsed = [parse_item_request(raw) for raw in items or []]
        to_search = [desc for _, desc in parsed if desc not in self.session_state.product_refs]
        found: dict[str, Any] = {}
        if to_search:
            try:
                found = await provider.search_products_multi(
                    to_search, address_id=addr.address_id, max_concurrency=3, limit_per_query=5
                )
            except SwiggyMCPError as exc:
                return _error(exc)

        results: list[dict[str, Any]] = []
        for count, desc in parsed:
            if desc in self.session_state.product_refs:
                ref = self.session_state.product_refs[desc]
                results.append(self._resolve_one(count, desc, [ref], [], [], keep_existing))
                continue
            ranked, intent, brand_matched = found.get(desc, ([], None, True))
            refs = self.session_state.register_search_results(desc, addr.address_id, ranked)
            kind = request_kind(desc)
            if kind:
                for ref in refs:
                    self._ref_kind.setdefault(ref.ref_id, kind)
            requested_brand = getattr(intent, "requested_brand", None)
            if requested_brand and not brand_matched:
                # Never swap brands silently: offer what there is and let them choose.
                results.append({"asked": desc, "status": "brand_unavailable", "requested_brand": requested_brand,
                                "other_choices": [_ref_brief(r) for r in refs if r.in_stock is not False][:3]})
                continue
            in_stock_products = [p for p in ranked if p.in_stock is not False]
            open_q = open_questions(desc, intent, in_stock_products)
            results.append(self._resolve_one(count, desc, refs, open_q["ask_about"], open_q["available_types"],
                                             keep_existing))

        await self.publish_cart()
        return json.dumps(
            {"ok": True, "results": results, "estimated_item_total_inr": self.session_state.draft_estimated_subtotal()},
            ensure_ascii=False,
        )

    @llm.function_tool(
        description=(
            "Replace an item in the shopping list with another option, keeping its quantity: for "
            "'the first one', 'the brown one instead'. current is the product_ref or the person's "
            "words for the item in the list; replacement is a product_ref from earlier results. "
            "quantity sets the new pack count; leave it out to keep the old one."
        )
    )
    async def swap_item(self, current: str, replacement: str, quantity: int | None = None) -> str:
        matches = self.resolve_draft_ref(current)
        if len(matches) != 1:
            return json.dumps({"ok": False, "reason": "unclear_which_item" if matches else "not_in_list",
                               "candidates": [self.session_state.draft_cart[m].name for m in matches]},
                              ensure_ascii=False)
        try:
            new_ref = self.session_state.resolve_product_ref(replacement)
            old = self.session_state.remove_from_draft(matches[0])
            new_qty = int(quantity) if quantity and int(quantity) > 0 else (old.quantity if old else 1)
            item = self.session_state.add_to_draft(replacement, new_qty)
            if old is not None and old.ref_id in self._ref_kind:
                self._ref_kind.setdefault(new_ref.ref_id, self._ref_kind[old.ref_id])
            self._remember(new_ref)
        except SwiggyMCPError as exc:
            return _error(exc)
        await self.publish_cart()
        return json.dumps({"ok": True, "removed": old.name if old else None, "added": {
            "product_ref": item.ref_id, "name": item.name, "size": item.quantity_or_size,
            "quantity_in_list": item.quantity}, "estimated_item_total_inr": self.session_state.draft_estimated_subtotal()},
            ensure_ascii=False)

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
            "Look up Swiggy Instamart products for questions like 'what bread do they have?'. "
            "Pass one or more items separated by commas. Returns up to five options per item with "
            "product_ref, size and price. To buy something, call add_items directly."
        )
    )
    async def search_groceries(self, queries: str) -> str:
        try:
            provider = self._require_provider()
            addr = self.session_state.require_selected_address()
            query_list = split_multi_item_queries(queries)
            if not query_list:
                return json.dumps({"ok": False, "message": "Say which grocery item to look up."})
            results_map = await provider.search_products_multi(
                query_list, address_id=addr.address_id, max_concurrency=3, limit_per_query=5
            )
        except SwiggyMCPError as exc:
            return _error(exc)

        response_items: dict[str, Any] = {}
        for q, (ranked, intent, brand_matched) in results_map.items():
            refs = self.session_state.register_search_results(q, addr.address_id, ranked)
            response_items[q] = {
                "found": bool(refs),
                "requested_brand": getattr(intent, "requested_brand", None),
                "requested_brand_available": brand_matched,
                "options": [_ref_brief(ref) for ref in refs],
            }
        return json.dumps({"ok": True, "results": response_items}, ensure_ascii=False)

    @llm.function_tool(
        description=(
            "Set how many packs of an item are in the shopping list ('make the milk two'). item is "
            "a product_ref or the person's words for it; quantity 0 removes it."
        )
    )
    async def update_cart_item_quantity(self, item: str, quantity: int) -> str:
        matches = self.resolve_draft_ref(item)
        if len(matches) > 1:
            return json.dumps({"ok": False, "reason": "unclear_which_item",
                               "candidates": [self.session_state.draft_cart[m].name for m in matches]},
                              ensure_ascii=False)
        target = matches[0] if matches else item.strip()
        try:
            updated = self.session_state.set_draft_quantity(target, int(quantity))
        except SwiggyMCPError as exc:
            return _error(exc)
        await self.publish_cart()
        subtotal = self.session_state.draft_estimated_subtotal()
        if updated is None:
            return json.dumps({"ok": True, "removed": True, "estimated_subtotal_inr": subtotal}, ensure_ascii=False)
        return json.dumps(
            {"ok": True, "product_ref": updated.ref_id, "name": updated.name, "quantity": updated.quantity,
             "estimated_subtotal_inr": subtotal},
            ensure_ascii=False,
        )

    @llm.function_tool(
        description=(
            "Remove items from the shopping list. Each entry is a product_ref or the person's words "
            "for it ('the bread'). Matching is against what is in the list."
        )
    )
    async def remove_from_cart(self, items: list[str]) -> str:
        removed: list[str] = []
        unclear: list[dict[str, Any]] = []
        missing: list[str] = []
        for ref in items or []:
            matches = self.resolve_draft_ref(ref)
            if len(matches) == 1:
                item = self.session_state.remove_from_draft(matches[0])
                if item is not None:
                    removed.append(item.name)
            elif matches:
                unclear.append({"asked": ref, "candidates": [self.session_state.draft_cart[m].name for m in matches]})
            else:
                missing.append(ref)
        await self.publish_cart()
        return json.dumps(
            {
                "ok": bool(removed) or not (unclear or missing),
                "removed": removed,
                "unclear": unclear,
                "not_in_list": missing,
                "list_now": [i.name for i in self.session_state.draft_cart.values()],
                "estimated_subtotal_inr": self.session_state.draft_estimated_subtotal(),
            },
            ensure_ascii=False,
        )

    @llm.function_tool(description="Remove everything from the shopping list, when the person wants to start over.")
    async def clear_cart(self) -> str:
        self.session_state.clear_draft()
        await self.publish_cart()
        return json.dumps({"ok": True, "cart_state": "draft", "estimated_subtotal_inr": 0.0}, ensure_ascii=False)

    @llm.function_tool(
        description=(
            "Get the shopping list to read it back, with the estimated item total and anything "
            "already sitting in the person's Swiggy Instamart bag. Call this when the person says "
            "they are done, before asking to put the list in their bag."
        )
    )
    async def get_cart_summary(self) -> str:
        try:
            provider = self._require_provider()
            addr = self.session_state.selected_address
            live_cart = await provider.get_cart(address_id=addr.address_id if addr else None)
            self.session_state.update_provider_cart(live_cart)
        except SwiggyMCPError as exc:
            self._record_read_back()
            return json.dumps(
                {
                    "ok": False,
                    "error": type(exc).__name__,
                    "message": redact_sensitive_text(str(exc)),
                    **self._list_for_read_back(),
                },
                ensure_ascii=False,
            )

        self._record_read_back()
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
                "time_context": build_ist_time_context(),
                "checkout_enabled": False,
            },
            ensure_ascii=False,
        )

    @llm.function_tool(
        description=(
            "Put the shopping list into the person's Swiggy Instamart bag and return the actual "
            "subtotal, fees and amount to pay. Call with user_confirmed=true after you read the list "
            "back (get_cart_summary) and they agreed. If it reports needs_read_back, read the returned "
            "list back and ask again. Set existing_bag_action to 'keep' or 'replace' once they choose "
            "what to do with older items already in the bag. Never places an order or takes payment."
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

            if not self.session_state.draft_cart:
                return json.dumps({"synced": False, "reason": "list_is_empty"}, ensure_ascii=False)

            current = self._list_fingerprint()
            turns = self.user_turn_count()
            if self._readback is None or self._readback[0] != current or turns <= self._readback[1]:
                # Approval must be a reply that came after the read-back of this exact list.
                self._readback = (current, turns)
                return json.dumps(
                    {"synced": False, "needs_read_back": True, **self._list_for_read_back()},
                    ensure_ascii=False,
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
            self._readback = None  # a further sync needs a fresh read-back and reply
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
