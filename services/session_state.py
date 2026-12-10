"""Lightweight per-session state for voice grocery ordering.

Tracks preferred language, confirmed delivery address, cached search results,
short session-scoped product references (hiding provider SPIN/SKU IDs from the
LLM), the local draft cart, the last observed provider cart + fingerprint, and
explicit user approval bound to a specific sync proposal.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from integrations.swiggy.exceptions import (
    AddressRequiredError,
    ProductNotFoundError,
    ToolExecutionError,
)
from integrations.swiggy.models import (
    NormalizedAddress,
    NormalizedCartSummary,
    NormalizedProduct,
)

CartSyncState = Literal["mock", "draft", "synced"]


@dataclass(frozen=True)
class SessionProductRef:
    """Internal mapping from a short session ref (e.g. ``milk_1``) to provider IDs."""

    ref_id: str
    address_id: str
    product_id: str
    spin_id: str | None
    sku_id: str | None
    name: str
    brand: str | None
    quantity_or_size: str | None
    price_inr: float | None
    discounted_price_inr: float | None
    in_stock: bool | None
    delivery_eta: str | None
    max_quantity: int | None

    @property
    def effective_price_inr(self) -> float | None:
        if self.discounted_price_inr is not None:
            return self.discounted_price_inr
        return self.price_inr


@dataclass
class DraftCartItem:
    """Item stored in the local Parayu draft cart prior to Instamart sync."""

    ref_id: str
    address_id: str
    product_id: str
    spin_id: str | None
    sku_id: str | None
    name: str
    brand: str | None
    quantity_or_size: str | None
    unit_price_inr: float | None
    quantity: int = 1
    needs_revalidation: bool = False

    @property
    def estimated_subtotal_inr(self) -> float | None:
        if self.unit_price_inr is None:
            return None
        return round(self.unit_price_inr * self.quantity, 2)


@dataclass(frozen=True)
class SyncApprovalState:
    """User approval bound to an exact draft + provider baseline."""

    proposal_hash: str
    base_provider_fingerprint: str
    approved_at_utc: str


def compute_cart_fingerprint(cart: NormalizedCartSummary | None) -> str:
    """Compute a deterministic fingerprint of provider cart items for conflict detection."""
    if cart is None or not cart.items:
        return "empty"
    canonical = sorted(
        (
            item.product_id,
            item.name,
            item.quantity_or_size or "",
            int(item.quantity),
        )
        for item in cart.items
    )
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


_CITY_ALIAS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"trivandrum", "thiruvananthapuram", "tvm"}),
    frozenset({"kochi", "cochin", "ernakulam"}),
    frozenset({"bengaluru", "bangalore", "blr"}),
    frozenset({"thrissur", "trichur"}),
    frozenset({"kozhikode", "calicut"}),
    frozenset({"kollam", "quilon"}),
    frozenset({"alappuzha", "alleppey"}),
    frozenset({"kannur", "cannanore"}),
    frozenset({"palakkad", "palghat"}),
    frozenset({"mumbai", "bombay"}),
    frozenset({"chennai", "madras"}),
    frozenset({"kolkata", "calcutta"}),
)
_LOCATION_FILLER_WORDS = {
    "a", "an", "the", "in", "at", "to", "for", "of", "on", "my", "our",
    "address", "location", "place", "deliver", "delivery", "one", "saved",
}


def _expand_token_aliases(token: str) -> set[str]:
    low = token.lower()
    for group in _CITY_ALIAS_GROUPS:
        if low in group:
            return set(group)
    return {low}


def _slug_prefix(query: str) -> str:
    tokens = re.findall(r"[a-zA-Z]+", query.lower())
    stopwords = {"a", "an", "the", "of", "for", "get", "me", "need", "want", "find", "cheapest", "kg", "g", "ml", "l", "ltr", "litre", "liter", "pack", "packet", "packets", "pieces"}
    meaningful = [t for t in tokens if t not in stopwords and len(t) >= 2]
    if meaningful:
        return meaningful[-1][:12]
    return "item"


class CommerceSessionState:
    """Single-session state container keeping draft and provider carts distinct."""

    def __init__(self, *, provider_name: Literal["mock", "instamart"] = "mock") -> None:
        self.provider_name: Literal["mock", "instamart"] = provider_name
        self.preferred_language_code: str = "en-IN"
        self.available_addresses: list[NormalizedAddress] = []
        self.selected_address: NormalizedAddress | None = None
        self.address_confirmed: bool = False

        self.search_results: dict[str, list[SessionProductRef]] = {}
        self.product_refs: dict[str, SessionProductRef] = {}
        self._ref_counters: dict[str, int] = {}

        self.draft_cart: dict[str, DraftCartItem] = {}
        self.provider_cart: NormalizedCartSummary | None = None
        self.provider_cart_fingerprint: str = "empty"

        self.pending_clarification: str | None = None
        self.sync_approval: SyncApprovalState | None = None
        self.cart_sync_state: CartSyncState = "mock" if provider_name == "mock" else "draft"

        self.auth_available: bool = True
        self.provider_error: str | None = None

    def set_available_addresses(self, addresses: list[NormalizedAddress]) -> None:
        self.available_addresses = list(addresses)

    def resolve_address_candidates(self, query_or_id: str) -> list[NormalizedAddress]:
        """Match a saved address by exact ID or spoken city/area/category query."""
        raw = (query_or_id or "").strip()
        if not raw:
            return []

        exact = [a for a in self.available_addresses if a.address_id == raw]
        if exact:
            return exact

        tokens = [
            t for t in re.findall(r"[a-z0-9]+", raw.lower()) if t not in _LOCATION_FILLER_WORDS
        ]
        if not tokens:
            return []

        token_groups = [_expand_token_aliases(t) for t in tokens]
        matches: list[NormalizedAddress] = []
        for addr in self.available_addresses:
            haystack = f"{addr.label or ''} {addr.area_summary or ''}".lower()
            words = set(re.findall(r"[a-z0-9]+", haystack))
            if all(
                any(alias in words or alias in haystack for alias in group)
                for group in token_groups
            ):
                matches.append(addr)
        return matches

    def select_address(self, address_id: str, *, confirmed: bool = True) -> NormalizedAddress:
        """Select a delivery address and invalidate address-bound caches if changed."""
        match = next((a for a in self.available_addresses if a.address_id == address_id), None)
        if match is None:
            raise AddressRequiredError("The requested delivery address was not found in your saved addresses.")

        changed = self.selected_address is None or self.selected_address.address_id != match.address_id
        self.selected_address = match
        self.address_confirmed = confirmed

        if changed:
            self.search_results.clear()
            self.product_refs.clear()
            self._ref_counters.clear()
            self.sync_approval = None
            for item in self.draft_cart.values():
                item.needs_revalidation = True
            if self.provider_name == "instamart":
                self.cart_sync_state = "draft"

        return match

    def require_selected_address(self) -> NormalizedAddress:
        if self.selected_address is None:
            raise AddressRequiredError("Please select and confirm a delivery address first.")
        return self.selected_address

    def update_provider_cart(self, cart: NormalizedCartSummary) -> None:
        self.provider_cart = cart
        self.provider_cart_fingerprint = compute_cart_fingerprint(cart)

    def register_search_results(
        self,
        query: str,
        address_id: str,
        products: list[NormalizedProduct],
    ) -> list[SessionProductRef]:
        """Assign short session-scoped refs (e.g. ``milk_1``) to normalized products."""
        prefix = _slug_prefix(query)
        refs: list[SessionProductRef] = []

        for product in products:
            # Reuse existing ref if identical provider variant is already registered at this address.
            existing = next(
                (
                    r
                    for r in self.product_refs.values()
                    if r.address_id == address_id
                    and r.product_id == product.product_id
                    and r.spin_id == product.spin_id
                    and r.sku_id == product.sku_id
                ),
                None,
            )
            if existing is not None:
                refs.append(existing)
                continue

            next_idx = self._ref_counters.get(prefix, 0) + 1
            self._ref_counters[prefix] = next_idx
            ref_id = f"{prefix}_{next_idx}"

            ref = SessionProductRef(
                ref_id=ref_id,
                address_id=address_id,
                product_id=product.product_id,
                spin_id=product.spin_id,
                sku_id=product.sku_id,
                name=product.name,
                brand=product.brand,
                quantity_or_size=product.quantity_or_size,
                price_inr=product.price_inr,
                discounted_price_inr=product.discounted_price_inr,
                in_stock=product.in_stock,
                delivery_eta=product.delivery_eta,
                max_quantity=product.max_quantity,
            )
            self.product_refs[ref_id] = ref
            refs.append(ref)

        self.search_results[query] = refs
        return refs

    def resolve_product_ref(self, ref_id: str) -> SessionProductRef:
        """Validate a session ref against current address and stock state."""
        key = ref_id.strip()
        ref = self.product_refs.get(key)
        if ref is None:
            raise ProductNotFoundError(
                f"Unknown or expired product reference '{key}'. Search for the product again first."
            )
        if self.selected_address is not None and ref.address_id != self.selected_address.address_id:
            raise ProductNotFoundError(
                f"Product reference '{key}' belongs to a different delivery address. Search again for the current address."
            )
        if ref.in_stock is False:
            raise ToolExecutionError(f"'{ref.name}' is currently out of stock at this address.")
        return ref

    def _invalidate_sync_approval(self) -> None:
        self.sync_approval = None
        if self.provider_name == "instamart":
            self.cart_sync_state = "draft"

    def add_to_draft(self, ref_id: str, quantity: int = 1) -> DraftCartItem:
        ref = self.resolve_product_ref(ref_id)
        qty = max(1, min(ref.max_quantity or 20, int(quantity or 1)))

        if ref.ref_id in self.draft_cart:
            current = self.draft_cart[ref.ref_id]
            next_qty = min(ref.max_quantity or 20, current.quantity + qty)
            current.quantity = next_qty
            current.needs_revalidation = False
        else:
            self.draft_cart[ref.ref_id] = DraftCartItem(
                ref_id=ref.ref_id,
                address_id=ref.address_id,
                product_id=ref.product_id,
                spin_id=ref.spin_id,
                sku_id=ref.sku_id,
                name=ref.name,
                brand=ref.brand,
                quantity_or_size=ref.quantity_or_size,
                unit_price_inr=ref.effective_price_inr,
                quantity=qty,
                needs_revalidation=False,
            )

        self._invalidate_sync_approval()
        return self.draft_cart[ref.ref_id]

    def set_draft_quantity(self, ref_id: str, quantity: int) -> DraftCartItem | None:
        key = ref_id.strip()
        if key not in self.draft_cart:
            # Allow correcting via newly searched ref_id if not yet in draft
            if quantity > 0 and key in self.product_refs:
                return self.add_to_draft(key, quantity)
            raise ProductNotFoundError(f"Item '{key}' is not in your draft order list.")

        if quantity <= 0:
            del self.draft_cart[key]
            self._invalidate_sync_approval()
            return None

        ref = self.product_refs.get(key)
        cap = ref.max_quantity if (ref and ref.max_quantity) else 20
        self.draft_cart[key].quantity = max(1, min(cap, int(quantity)))
        self._invalidate_sync_approval()
        return self.draft_cart[key]

    def remove_from_draft(self, ref_id: str) -> DraftCartItem | None:
        removed = self.draft_cart.pop(ref_id.strip(), None)
        if removed is not None:
            self._invalidate_sync_approval()
        return removed

    def clear_draft(self) -> None:
        if self.draft_cart:
            self.draft_cart.clear()
            self._invalidate_sync_approval()

    def draft_estimated_subtotal(self) -> float | None:
        if not self.draft_cart:
            return 0.0
        total = 0.0
        for item in self.draft_cart.values():
            if item.unit_price_inr is None:
                return None
            total += item.unit_price_inr * item.quantity
        return round(total, 2)

    def existing_provider_items_outside_draft(self) -> list[dict[str, Any]]:
        """Return older items already in the provider cart that aren't part of the current list."""
        if self.provider_cart is None or not self.provider_cart.items:
            return []
        draft_pids = {item.product_id for item in self.draft_cart.values()}
        older: list[dict[str, Any]] = []
        for item in self.provider_cart.items:
            if item.product_id in draft_pids:
                continue
            older.append(
                {
                    "name": item.name,
                    "size": item.quantity_or_size,
                    "quantity": item.quantity,
                    "price_inr": item.unit_price_inr,
                }
            )
        return older

    def compute_sync_proposal_hash(self) -> str:
        addr_id = self.selected_address.address_id if self.selected_address else ""
        items_canonical = sorted(
            (
                item.ref_id,
                item.spin_id or item.product_id,
                item.sku_id or "",
                int(item.quantity),
            )
            for item in self.draft_cart.values()
        )
        payload = json.dumps(
            {
                "address_id": addr_id,
                "base_fp": self.provider_cart_fingerprint,
                "items": items_canonical,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def approve_sync(self) -> SyncApprovalState:
        """Bind explicit user approval to the exact current draft + baseline cart."""
        proposal_hash = self.compute_sync_proposal_hash()
        state = SyncApprovalState(
            proposal_hash=proposal_hash,
            base_provider_fingerprint=self.provider_cart_fingerprint,
            approved_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.sync_approval = state
        return state

    def is_sync_approved(self) -> bool:
        if self.sync_approval is None:
            return False
        return self.sync_approval.proposal_hash == self.compute_sync_proposal_hash()

    def to_ui_snapshot(self, *, confirmed_order: dict[str, Any] | None = None) -> dict[str, Any]:
        """Build a UI-safe ``cart_update`` payload for ``static/index.html``."""
        is_instamart = self.provider_name == "instamart"
        addr_label = None
        if self.selected_address is not None:
            parts = [p for p in (self.selected_address.label, self.selected_address.area_summary) if p]
            addr_label = " · ".join(parts) if parts else "Selected delivery address"

        if is_instamart and self.cart_sync_state == "synced" and self.provider_cart is not None:
            cart = self.provider_cart
            items = [
                {
                    "id": item.product_id,
                    "name": item.name,
                    "unit": item.quantity_or_size or "",
                    "price_inr": item.unit_price_inr,
                    "qty": item.quantity,
                    "subtotal_inr": item.line_total_inr,
                }
                for item in cart.items
            ]
            return {
                "commerce_provider": "instamart",
                "cart_state": "synced",
                "checkout_enabled": False,
                "items": items,
                "subtotal_inr": cart.subtotal_inr,
                "handling_fee_inr": cart.handling_fee_inr,
                "delivery_fee_inr": cart.delivery_fee_inr,
                "discount_inr": cart.discount_inr,
                "extra_charges_inr": cart.extra_charges_inr,
                "total_inr": cart.total_payable_inr,
                "total_label": "Actual Payable Total",
                "address": addr_label or "Swiggy delivery address",
                "payment_mode": "Live checkout disabled (Instamart cart synced)",
                "eta_mins": cart.estimated_delivery_time,
                "language": self.preferred_language_code,
                "confirmed_order": None,
                "provider_error": self.provider_error,
            }

        draft_items = [
            {
                "id": item.ref_id,
                "name": item.name,
                "unit": item.quantity_or_size or "",
                "price_inr": item.unit_price_inr,
                "qty": item.quantity,
                "subtotal_inr": item.estimated_subtotal_inr,
                "needs_revalidation": item.needs_revalidation,
            }
            for item in self.draft_cart.values()
        ]
        est_subtotal = self.draft_estimated_subtotal()
        return {
            "commerce_provider": self.provider_name,
            "cart_state": "mock" if not is_instamart else "draft",
            "checkout_enabled": not is_instamart,
            "items": draft_items,
            "subtotal_inr": est_subtotal,
            "handling_fee_inr": None,
            "delivery_fee_inr": None,
            "discount_inr": None,
            "extra_charges_inr": {},
            "total_inr": est_subtotal,
            "total_label": "Total" if not is_instamart else "Estimated Item Subtotal",
            "address": addr_label or ("No delivery address selected yet" if is_instamart else ""),
            "payment_mode": (
                "Cash on Delivery"
                if not is_instamart
                else "Draft list only — approve to sync with Swiggy Instamart"
            ),
            "eta_mins": None if is_instamart else 12,
            "language": self.preferred_language_code,
            "confirmed_order": confirmed_order if not is_instamart else None,
            "provider_cart_item_count": len(self.provider_cart.items) if self.provider_cart else 0,
            "provider_error": self.provider_error,
        }
