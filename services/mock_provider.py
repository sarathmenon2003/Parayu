"""Local MockGroceryProvider implementing the same CommerceProvider contract as SwiggyInstamartProvider.

Used both in standalone demo mode and as an automatic, zero-downtime fallback
when Swiggy Instamart MCP is unauthenticated or unreachable.
"""

from __future__ import annotations

from typing import Any

import mock_store
from integrations.swiggy.models import (
    NormalizedAddress,
    NormalizedCartItem,
    NormalizedCartSummary,
    NormalizedProduct,
)
from services.search_ranker import filter_and_rank_products, parse_query_intent


def _to_normalized_product(item: dict[str, Any]) -> NormalizedProduct:
    return NormalizedProduct(
        product_id=item["id"],
        spin_id=item["id"],
        sku_id=item["id"],
        name=item["name"],
        brand=None,
        quantity_or_size=item["unit"],
        price_inr=float(item["price_inr"]),
        discounted_price_inr=float(item["price_inr"]),
        in_stock=bool(item.get("in_stock", True)),
        delivery_eta=f"{item.get('eta_mins', 12)} mins",
        max_quantity=20,
    )


class MockGroceryProvider:
    """In-memory Indian supermarket provider backed by ``data/mock_catalog.json``."""

    provider_name = "mock"

    def __init__(self) -> None:
        self._cart: dict[str, int] = {}

    async def get_addresses(self) -> list[NormalizedAddress]:
        return [
            NormalizedAddress(
                address_id="mock_home",
                label="Home",
                display_area="Indiranagar, Bengaluru",
                city="Bengaluru",
                pincode="560038",
                is_default=True,
            )
        ]

    async def search_products(
        self,
        query: str,
        *,
        address_id: str | None = None,
    ) -> list[NormalizedProduct]:
        _ = address_id
        intent = parse_query_intent(query)
        search_term = intent.search_query or query
        raw_matches = mock_store._find_matching_items(search_term)
        if not raw_matches and search_term != query:
            raw_matches = mock_store._find_matching_items(query)
        normalized = [_to_normalized_product(item) for item in raw_matches]
        ranked, *_ = filter_and_rank_products(query, normalized)
        return ranked

    async def get_cart(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        _ = address_id
        items: list[NormalizedCartItem] = []
        subtotal = 0.0
        for item_id, qty in self._cart.items():
            raw = mock_store.CATALOG_BY_ID.get(item_id)
            if not raw or qty <= 0:
                continue
            unit_price = float(raw["price_inr"])
            line_total = round(unit_price * qty, 2)
            subtotal += line_total
            items.append(
                NormalizedCartItem(
                    product_id=raw["id"],
                    spin_id=raw["id"],
                    name=raw["name"],
                    quantity=qty,
                    quantity_or_size=raw["unit"],
                    unit_price_inr=unit_price,
                    line_total_inr=line_total,
                )
            )
        return NormalizedCartSummary(
            items=items,
            item_count=sum(i.quantity for i in items),
            subtotal_inr=round(subtotal, 2) if items else 0.0,
            handling_fee_inr=0.0 if items else None,
            delivery_fee_inr=0.0 if items else None,
            discount_inr=None,
            total_inr=round(subtotal, 2) if items else 0.0,
            delivery_eta="12 mins",
            address_id="mock_home",
            cart_state="mock",
            checkout_enabled=True,
        )

    async def get_cart_summary(self, *, address_id: str | None = None) -> NormalizedCartSummary:
        return await self.get_cart(address_id=address_id)

    async def close(self) -> None:
        return None
