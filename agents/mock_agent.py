"""Voice agent for the local demo supermarket (``COMMERCE_PROVIDER=mock``, and the fallback).

``add_items`` handles a whole spoken order in one call. Code decides, from the catalog, what
each request leaves open: a specific request ("500 ml toned milk") is added at once; an open
one ("milk") comes back as ``needs_choice`` with the real options, unless the person chose
that kind of item before (``PreferenceMemory``); a request for something already in the
order in a different size or type comes back as ``already_in_order`` so the agent asks
whether to replace it. Cart edits resolve names against the cart itself, and
``place_order`` checks in code that the order was read back and the caller answered after.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from livekit import rtc
from livekit.agents import llm

import mock_store
from agents.prompts import MOCK_AGENT_INSTRUCTIONS
from agents.voice import LanguageAwareAgent, safe_publish
from services.preferences import PreferenceMemory

MAX_QTY = 20
_COUNT_PREFIX = re.compile(r"^\s*(\d{1,2})\s*(?:x|×|\*)\s*(.+)$", re.IGNORECASE)


def parse_item_request(entry: str) -> tuple[int, str]:
    """Split ``"2 x 1 litre milk"`` into ``(2, "1 litre milk")``; no prefix means one pack."""
    text = (entry or "").strip()
    match = _COUNT_PREFIX.match(text)
    if match:
        return max(1, min(MAX_QTY, int(match.group(1)))), match.group(2).strip()
    return 1, text


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


class GroceryOrderingAgent(LanguageAwareAgent):
    """Mock-store grocery agent; the cart lives in ``self._cart`` keyed by product id."""

    def __init__(self, room: rtc.Room | None = None, *, memory: PreferenceMemory | None = None) -> None:
        super().__init__(instructions=MOCK_AGENT_INSTRUCTIONS, room=room)
        self._cart: dict[str, dict[str, Any]] = {}
        self._memory = memory or PreferenceMemory("mock")
        # options offered after the person said to keep what is already in the order
        self._ok_alongside: set[str] = set()
        # (cart fingerprint, user messages so far) when the order was last read back
        self._readback: tuple[str, int] | None = None

    # ----- cart state -------------------------------------------------------------------

    def _fingerprint(self) -> str:
        canonical = json.dumps(sorted((k, v["qty"]) for k, v in self._cart.items()))
        return hashlib.sha256(canonical.encode()).hexdigest()

    def _total(self) -> int:
        return sum(v["price_inr"] * v["qty"] for v in self._cart.values())

    def _cart_snapshot(self, confirmed_order: dict[str, Any] | None = None) -> dict[str, Any]:
        items = [{**entry, "subtotal_inr": entry["price_inr"] * entry["qty"]} for entry in self._cart.values()]
        total = self._total()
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
            "eta_mins": mock_store.DEFAULT_ETA_MINS,
            "language": self.tts_language,
            "confirmed_order": confirmed_order,
        }

    def _order_summary(self) -> dict[str, Any]:
        return {
            "items": [
                {
                    "product_id": v["id"],
                    "name": v["name"],
                    "size": v["unit"],
                    "quantity": v["qty"],
                    "line_total_inr": v["price_inr"] * v["qty"],
                }
                for v in self._cart.values()
            ],
            "total_inr": self._total(),
            "payment": mock_store.USER_PROFILE["default_payment_mode"],
            "deliver_to": "saved home address",
            "eta_mins": mock_store.DEFAULT_ETA_MINS,
        }

    async def publish_cart(self, confirmed_order: dict[str, Any] | None = None) -> None:
        await safe_publish(self._room, "cart_update", self._cart_snapshot(confirmed_order))

    def _put(self, item: dict[str, Any], qty: int, *, replace: bool = False) -> dict[str, Any]:
        entry = self._cart.get(item["id"])
        if entry is None:
            entry = {
                "id": item["id"],
                "name": item["name"],
                "unit": item["unit"],
                "price_inr": item["price_inr"],
                "qty": 0,
            }
            self._cart[item["id"]] = entry
        entry["qty"] = max(1, min(MAX_QTY, qty if replace else entry["qty"] + qty))
        return entry

    def _match_in_cart(self, text: str) -> list[str]:
        """Resolve a spoken reference against what is in the cart, best first.

        Returns one id when the match is clear, several when the words fit more than one
        cart line equally well (the agent then asks which), and none when nothing fits.
        """
        key = (text or "").strip()
        if key in self._cart:
            return [key]
        items = [mock_store.CATALOG_BY_ID[i] for i in self._cart if i in mock_store.CATALOG_BY_ID]
        scored = mock_store.score_items(key, items)
        if not scored:
            return []
        best = scored[0][1]
        close = [item for item, score in scored if best - score < 1.0]
        if len(close) > 1:
            # "the 500 ml milk": a size the person said narrows equally good name matches
            intent = mock_store.parse_query_intent(key)
            if intent.target_quantity_base is not None:
                sized = [
                    item
                    for item in close
                    if mock_store.parse_pack_measure(item["unit"])
                    == (intent.target_quantity_base, intent.target_dimension)
                ]
                close = sized or close
        return [item["id"] for item in close]

    def _pick_product(self, description: str) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Best product for a description (exact product_id first) and up to two alternatives."""
        exact = mock_store.CATALOG_BY_ID.get(description.strip())
        ranked = mock_store.search_catalog(description, limit=6)
        if exact is not None:
            chosen = exact
            pool = mock_store.search_catalog(exact["name"], limit=6)
        else:
            chosen = next((i for i in ranked if i.get("in_stock", True)), ranked[0] if ranked else None)
            pool = ranked
        if chosen is None:
            return None, []
        alternatives = [
            i
            for i in pool
            if i["id"] != chosen["id"] and i["category"] == chosen["category"] and i.get("in_stock", True)
        ][:2]
        return chosen, alternatives

    def _lines_of_kind(self, kind: str | None) -> list[dict[str, Any]]:
        if not kind:
            return []
        return [
            line
            for pid, line in self._cart.items()
            if pid in mock_store.CATALOG_BY_ID and mock_store.item_kind(mock_store.CATALOG_BY_ID[pid]) == kind
        ]

    def _remembered(self, kind: str | None, candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
        """The candidate the person chose for this kind of item before: same product, else same type."""
        saved = self._memory.get(kind)
        if not saved:
            return None
        for item in candidates:
            if item["id"] == saved.get("product_id"):
                return item
        for item in candidates:
            if item["name"] == saved.get("name"):
                return item
        return None

    def _remember(self, item: dict[str, Any]) -> None:
        kind = mock_store.item_kind(item)
        same_kind = [i for i in mock_store.CATALOG if mock_store.item_kind(i) == kind]
        if len(same_kind) > 1:  # only worth remembering when there was a choice to make
            self._memory.remember(kind, {"product_id": item["id"], "name": item["name"], "size": item["unit"]})

    def _line_brief(self, line: dict[str, Any]) -> dict[str, Any]:
        return {"product_id": line["id"], "name": line["name"], "size": line["unit"], "quantity": line["qty"]}

    def _resolve_one(self, count: int, description: str, keep_existing: bool) -> dict[str, Any]:
        """Decide what one spoken request becomes: added, a question, or a cart conflict."""
        exact = mock_store.CATALOG_BY_ID.get(description.strip())
        if exact is not None:
            kind, candidates, ask, chosen_by = mock_store.item_kind(exact), [exact], [], "named"
            if not exact.get("in_stock", True):
                _, alternatives = self._pick_product(exact["id"])
                return {"asked": description, "status": "out_of_stock", "product": mock_store.item_brief(exact),
                        "other_choices": [mock_store.item_brief(i) for i in alternatives]}
        else:
            found = mock_store.resolve_request(description)
            if found is None:
                return {"asked": description, "status": "not_in_store"}
            if not found["candidates"]:
                _, alternatives = self._pick_product(description)
                return {"asked": description, "status": "out_of_stock", "product": mock_store.item_brief(found["top"]),
                        "other_choices": [mock_store.item_brief(i) for i in alternatives]}
            kind, candidates, ask, chosen_by = found["kind"], found["candidates"], found["ask_about"], "named"
            if "which_items" in ask:
                return {"asked": description, "status": "needs_choice", "ask_about": ["which_items"],
                        "options": [mock_store.item_brief(i) for i in candidates[:6]]}

        if keep_existing:
            self._ok_alongside.update(i["id"] for i in candidates)
        keep_existing = keep_existing or (not ask and candidates[0]["id"] in self._ok_alongside)

        # Same kind already in the order: more of it if the request fits, otherwise ask first.
        existing = self._lines_of_kind(kind)
        if existing and not keep_existing:
            fitting = [line for line in existing if any(c["id"] == line["id"] for c in candidates)]
            if len(fitting) == 1:
                item = mock_store.CATALOG_BY_ID[fitting[0]["id"]]
                entry = self._put(item, count)
                return {"asked": description, "status": "added_to_existing",
                        "added": {**mock_store.item_brief(item), "quantity_in_order": entry["qty"]}}
            if not fitting:
                return {"asked": description, "requested_count": count, "status": "already_in_order",
                        "in_order": [self._line_brief(line) for line in existing],
                        "options": [mock_store.item_brief(i) for i in candidates[:4]]}

        if ask:
            saved = self._remembered(kind, candidates)
            if saved is None:
                return {"asked": description, "requested_count": count, "status": "needs_choice",
                        "ask_about": ask, "options": [mock_store.item_brief(i) for i in candidates[:4]]}
            chosen, chosen_by = saved, "saved_preference"
        else:
            chosen = candidates[0]
            self._remember(chosen)

        entry = self._put(chosen, count)
        return {"asked": description, "status": "added", "chosen_by": chosen_by,
                "added": {**mock_store.item_brief(chosen), "quantity_in_order": entry["qty"]}}

    # ----- UI buttons -------------------------------------------------------------------

    async def handle_ui_command(self, cmd: dict[str, Any]) -> None:
        """Apply the order slip's buttons (stepper, remove, clear, confirm) to the cart."""
        action = cmd.get("action")
        item_id = str(cmd.get("item_id", ""))
        if action == "change_qty" and item_id in self._cart:
            try:
                delta = int(cmd.get("delta", 0))
            except (TypeError, ValueError):
                return
            next_qty = self._cart[item_id]["qty"] + delta
            if next_qty <= 0:
                del self._cart[item_id]
            else:
                self._cart[item_id]["qty"] = min(MAX_QTY, next_qty)
            await self.publish_cart()
        elif action == "remove" and item_id in self._cart:
            del self._cart[item_id]
            await self.publish_cart()
        elif action == "clear":
            self._cart.clear()
            await self.publish_cart()
        elif action == "confirm_order" and self._cart:
            # Pressing Confirm on the slip is the person's explicit approval.
            await self._place()

    # ----- tools ------------------------------------------------------------------------

    @llm.function_tool(
        description=(
            "Add groceries to the order. Pass every item the person mentioned in one call. Each "
            "entry is '<count> x <item as they described it, in English, with any size, type or "
            "brand they said>', for example '2 x 500 ml milk', '1 x brown bread', or a product_id "
            "they chose from options. Per item the result is one of: added (chosen_by "
            "saved_preference means it is what they picked last time: mention it); "
            "added_to_existing (more of something already in the order); needs_choice (the "
            "request fits several types or pack sizes: ask one short question naming the options, "
            "then call again with the chosen product_id); already_in_order (a different size or "
            "type of something already in the order: ask whether to replace it, using swap_item, "
            "or have both, calling again with keep_existing=true); not_in_store or out_of_stock."
        )
    )
    async def add_items(self, items: list[str], keep_existing: bool = False) -> str:
        results = [self._resolve_one(*parse_item_request(raw), keep_existing) for raw in items or []]
        await self.publish_cart()
        return _dumps({"results": results, "order_total_inr": self._total(), "lines_in_order": len(self._cart)})

    @llm.function_tool(
        description=(
            "Replace a product already in the order with another, keeping its quantity: for "
            "'the first one', 'the brown one instead', 'not that, the other'. current is the "
            "product_id or name of what is in the order now; replacement is a product_id from "
            "earlier results or a short English description. quantity sets the new pack count; "
            "leave it out to keep the old one."
        )
    )
    async def swap_item(self, current: str, replacement: str, quantity: int | None = None) -> str:
        matches = self._match_in_cart(current)
        if len(matches) != 1:
            return _dumps(
                {
                    "swapped": False,
                    "reason": "unclear_which_item" if matches else "not_in_order",
                    "candidates": [self._cart[i]["name"] for i in matches],
                    "order": self._order_summary(),
                }
            )
        chosen, _ = self._pick_product(replacement)
        if chosen is None or not chosen.get("in_stock", True):
            return _dumps({"swapped": False, "reason": "replacement_unavailable", "asked": replacement})
        old = self._cart.pop(matches[0])
        if quantity is not None and int(quantity) > 0:
            entry = self._put(chosen, int(quantity), replace=True)
        elif chosen["id"] in self._cart:
            entry = self._put(chosen, old["qty"])
        else:
            entry = self._put(chosen, old["qty"], replace=True)
        self._remember(chosen)
        await self.publish_cart()
        return _dumps(
            {
                "swapped": True,
                "removed": old["name"],
                "added": {**mock_store.item_brief(chosen), "quantity_in_order": entry["qty"]},
                "order_total_inr": self._total(),
            }
        )

    @llm.function_tool(
        description=(
            "Remove one or more items from the order. Each entry is a product_id or the words the "
            "person used ('the bread', 'milk'). Matching is against what is in the order."
        )
    )
    async def remove_items(self, items: list[str]) -> str:
        removed: list[str] = []
        unclear: list[dict[str, Any]] = []
        missing: list[str] = []
        for ref in items or []:
            matches = self._match_in_cart(ref)
            if len(matches) == 1:
                removed.append(self._cart.pop(matches[0])["name"])
            elif matches:
                unclear.append({"asked": ref, "candidates": [self._cart[i]["name"] for i in matches]})
            else:
                missing.append(ref)
        await self.publish_cart()
        return _dumps(
            {
                "removed": removed,
                "unclear": unclear,
                "not_in_order": missing,
                "order": self._order_summary(),
            }
        )

    @llm.function_tool(
        description=(
            "Set how many packs of an item are in the order ('make the milk two'). item is a "
            "product_id or the person's words; quantity 0 removes it."
        )
    )
    async def set_quantity(self, item: str, quantity: int) -> str:
        matches = self._match_in_cart(item)
        if len(matches) != 1:
            return _dumps(
                {
                    "updated": False,
                    "reason": "unclear_which_item" if matches else "not_in_order",
                    "candidates": [self._cart[i]["name"] for i in matches],
                    "order": self._order_summary(),
                }
            )
        product_id = matches[0]
        name = self._cart[product_id]["name"]
        if int(quantity) <= 0:
            del self._cart[product_id]
            new_qty = 0
        else:
            new_qty = self._put(mock_store.CATALOG_BY_ID[product_id], int(quantity), replace=True)["qty"]
        await self.publish_cart()
        return _dumps({"updated": True, "name": name, "quantity": new_qty, "order_total_inr": self._total()})

    @llm.function_tool(
        description=(
            "Look up what the store has, for questions like 'what rice do you have?' or 'which "
            "fruits are there?'. Returns up to five products with product_id, size and price. "
            "To buy something, call add_items directly."
        )
    )
    async def search_products(self, query: str) -> str:
        found = mock_store.search_catalog(query, limit=5)
        return _dumps({"query": query, "products": [mock_store.item_brief(i) for i in found]})

    @llm.function_tool(description="Add the person's saved usual weekly order, only when they ask for it.")
    async def add_usual_order(self) -> str:
        added = []
        for entry in mock_store.USUAL_ORDER:
            item = mock_store.CATALOG_BY_ID.get(entry["item_id"])
            if item and item.get("in_stock", True):
                self._put(item, int(entry["quantity"]))
                added.append({"name": item["name"], "size": item["unit"], "quantity": int(entry["quantity"])})
        await self.publish_cart()
        return _dumps({"added": added, "order_total_inr": self._total()})

    @llm.function_tool(description="Remove everything from the order, when the person wants to start over.")
    async def clear_order(self) -> str:
        self._cart.clear()
        self._readback = None
        await self.publish_cart()
        return _dumps({"cleared": True})

    @llm.function_tool(
        description=(
            "Get the current order to read it back: items, quantities, total, payment and "
            "delivery. Call this when the person says they are done."
        )
    )
    async def view_order(self) -> str:
        self._readback = (self._fingerprint(), self.user_turn_count())
        return _dumps(self._order_summary())

    @llm.function_tool(
        description=(
            "Place the simulated order after you have read it back and the person agreed. "
            "If it reports needs_read_back, read the returned order back and ask again."
        )
    )
    async def place_order(self) -> str:
        if not self._cart:
            return _dumps({"placed": False, "reason": "order_is_empty"})
        current = self._fingerprint()
        turns = self.user_turn_count()
        if self._readback is None or self._readback[0] != current or turns <= self._readback[1]:
            # Approval must be a reply that came after the read-back of this exact order.
            self._readback = (current, turns)
            return _dumps({"placed": False, "needs_read_back": True, "order": self._order_summary()})
        receipt = await self._place()
        return _dumps({"placed": True, **receipt})

    async def _place(self) -> dict[str, Any]:
        summary = ", ".join(f"{v['qty']} x {v['name']} ({v['unit']})" for v in self._cart.values())
        receipt = mock_store.place_mock_order(
            items_summary=summary,
            total_inr=self._total(),
            payment_mode=mock_store.USER_PROFILE["default_payment_mode"],
        )
        receipt["items_summary"] = summary
        self._cart.clear()
        self._readback = None
        await self.publish_cart(confirmed_order=receipt)
        return receipt
