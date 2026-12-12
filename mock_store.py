"""Mock grocery & OTC wellness store backed by ``data/mock_catalog.json``.

All orders are strictly simulated and logged locally to ``mock_orders.json``.
No real payments, checkouts, or external API calls are ever performed.
"""

from __future__ import annotations

import json
import random
import string
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from livekit.agents import llm

BASE_DIR = Path(__file__).resolve().parent
MOCK_CATALOG_FILE = BASE_DIR / "data" / "mock_catalog.json"
MOCK_ORDERS_FILE = BASE_DIR / "mock_orders.json"


def _load_catalog_bundle() -> dict[str, Any]:
    return json.loads(MOCK_CATALOG_FILE.read_text(encoding="utf-8"))


_BUNDLE = _load_catalog_bundle()

USER_PROFILE: dict[str, Any] = _BUNDLE["user_profile"]
USUAL_ORDER: list[dict[str, Any]] = _BUNDLE["usual_order"]
CATALOG: list[dict[str, Any]] = _BUNDLE["catalog"]
CATALOG_BY_ID: dict[str, dict[str, Any]] = {item["id"]: item for item in CATALOG}


def find_item(item_id_or_name: str) -> dict[str, Any] | None:
    """Resolve an exact catalog ID or best-matching item name."""
    key = item_id_or_name.strip()
    if key in CATALOG_BY_ID:
        return CATALOG_BY_ID[key]
    low = key.lower()
    for item in CATALOG:
        if item["id"].lower() == low or item["name"].lower() == low:
            return item
    matches = _find_matching_items(low)
    return matches[0] if matches else None


def _find_matching_items(query: str) -> list[dict[str, Any]]:
    normalized = query.strip().lower()
    if not normalized:
        return CATALOG

    tokens = [tok for tok in normalized.replace(",", " ").split() if tok]
    matches: list[dict[str, Any]] = []
    for item in CATALOG:
        haystack = " ".join(
            [item["name"].lower(), item["category"].lower(), item["unit"].lower(), *item["aliases"]]
        )
        if normalized in haystack or any(tok in haystack for tok in tokens):
            matches.append(item)
    return matches


def _generate_mock_order_id() -> str:
    suffix = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    return f"MOCK-{suffix}"


def _append_order_log(order_record: dict[str, Any]) -> None:
    existing: list[dict[str, Any]] = []
    if MOCK_ORDERS_FILE.exists():
        try:
            data = json.loads(MOCK_ORDERS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                existing = data
        except json.JSONDecodeError:
            existing = []
    existing.append(order_record)
    MOCK_ORDERS_FILE.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


@llm.function_tool(
    description="Get the user's saved weekly 'usual' grocery order with itemized INR prices, total, saved address, and delivery ETA."
)
async def get_usual_order() -> str:
    """Return the user's saved weekly order and prices."""
    lines: list[str] = []
    total = 0
    for entry in USUAL_ORDER:
        subtotal = entry["quantity"] * entry["unit_price_inr"]
        total += subtotal
        lines.append(f"{entry['quantity']} x {entry['name']} = Rs. {subtotal}")

    return json.dumps(
        {
            "customer_name": USER_PROFILE["name"],
            "address": USER_PROFILE["address"],
            "default_payment_mode": USER_PROFILE["default_payment_mode"],
            "items": lines,
            "total_inr": total,
            "eta_mins": 12,
        },
        ensure_ascii=False,
    )


@llm.function_tool(
    description=(
        "List available in-stock items in the mock store, optionally filtered by category "
        "(vegetables, fruits, dairy, bakery, staples, beverages, household, otc_wellness)."
    )
)
async def list_available_items(category: str = "") -> str:
    """Return available in-stock items, optionally filtered by category."""
    cat = category.strip().lower()
    items = [item for item in CATALOG if not cat or item["category"] == cat]
    if not items:
        categories = sorted({item["category"] for item in CATALOG})
        return json.dumps(
            {
                "found": False,
                "available_categories": categories,
                "message": "Category not found. Use one of the available categories.",
            },
            ensure_ascii=False,
        )

    return json.dumps(
        {
            "found": True,
            "category": cat or "all",
            "items": [
                {
                    "id": item["id"],
                    "name": item["name"],
                    "unit": item["unit"],
                    "price_inr": item["price_inr"],
                    "eta_mins": item["eta_mins"],
                }
                for item in items
            ],
        },
        ensure_ascii=False,
    )


@llm.function_tool(
    description="Search the mock grocery and OTC wellness catalog by item name, Hindi/English keyword, or category."
)
async def search_groceries(query: str) -> str:
    """Search matching grocery or OTC wellness items and return prices, stock status, and ETA."""
    matches = _find_matching_items(query)
    if not matches:
        categories = sorted({item["category"] for item in CATALOG})
        return json.dumps(
            {
                "query": query,
                "found": False,
                "message": "No matching items found in the mock store catalog.",
                "available_categories": categories,
                "hint": "Call list_available_items to see what is actually in stock before suggesting alternatives.",
            },
            ensure_ascii=False,
        )

    results = [
        {
            "id": item["id"],
            "name": item["name"],
            "unit": item["unit"],
            "price_inr": item["price_inr"],
            "in_stock": item["in_stock"],
            "eta_mins": item["eta_mins"],
            "category": item["category"],
        }
        for item in matches[:8]
    ]
    return json.dumps({"query": query, "found": True, "items": results}, ensure_ascii=False)


@llm.function_tool(
    description="Compare 2 mock platform or pack options for a grocery or OTC item by price in INR and delivery time."
)
async def compare_options(item_name: str) -> str:
    """Compare two mock platform/pack options for the given item by price and delivery time."""
    matches = _find_matching_items(item_name)
    if not matches:
        return json.dumps(
            {
                "item_name": item_name,
                "found": False,
                "message": "No comparison options found for that item.",
            },
            ensure_ascii=False,
        )

    item = matches[0]
    return json.dumps(
        {
            "item_name": item["name"],
            "found": True,
            "options": item["options"],
        },
        ensure_ascii=False,
    )


@llm.function_tool(
    description=(
        "Place a SIMULATED mock grocery order after the user has explicitly confirmed the items, "
        "total in INR, and payment mode. Logs locally to mock_orders.json without making any real order or charge."
    )
)
async def place_mock_order(
    items_summary: str,
    total_inr: int,
    payment_mode: str = "Cash on Delivery",
) -> str:
    """Log a simulated order to mock_orders.json and return a fake order ID and ETA."""
    order_id = _generate_mock_order_id()
    eta_mins = 12
    order_record = {
        "order_id": order_id,
        "simulated": True,
        "status": "MOCK_CONFIRMED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "customer_name": USER_PROFILE["name"],
        "delivery_address": USER_PROFILE["address"],
        "items_summary": items_summary,
        "total_inr": int(total_inr),
        "payment_mode": payment_mode,
        "eta_mins": eta_mins,
    }
    _append_order_log(order_record)

    return json.dumps(
        {
            "simulated": True,
            "order_id": order_id,
            "eta_mins": eta_mins,
            "total_inr": int(total_inr),
            "payment_mode": payment_mode,
            "delivery_address": USER_PROFILE["address"],
            "note": "Demo order logged locally to mock_orders.json. No real order or payment was made.",
        },
        ensure_ascii=False,
    )


MOCK_STORE_TOOLS = [
    get_usual_order,
    list_available_items,
    search_groceries,
    compare_options,
    place_mock_order,
]
