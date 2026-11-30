"""Web UI & local demo API for Parayu (voice-first grocery ordering for elderly users).

Starts cleanly on port 3000 with ZERO API keys and NO ``.env`` file required.
If LiveKit and Sarvam API keys are configured, live voice status is reported as
ready; otherwise, the UI clearly shows a "key not set" notice while keeping the
entire interactive grocery ordering and browser voice demo fully functional.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from aiohttp import web
from dotenv import load_dotenv

import mock_store

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

PRESCRIPTION_KEYWORDS = {
    "antibiotic",
    "antibiotics",
    "amoxicillin",
    "azithromycin",
    "insulin",
    "metformin",
    "blood pressure",
    "bp tablet",
    "bp medicine",
    "diabetes",
    "sleeping pill",
    "sleeping pills",
    "prescription",
    "atorvastatin",
    "statin",
    "steroid",
    "thyroid",
}


def _keys_status() -> dict[str, Any]:
    sarvam_set = bool(os.environ.get("SARVAM_API_KEY", "").strip())
    livekit_set = all(
        bool(os.environ.get(k, "").strip())
        for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
    )
    return {
        "sarvam_key_set": sarvam_set,
        "livekit_keys_set": livekit_set,
        "live_voice_ready": sarvam_set and livekit_set,
        "message": (
            "LiveKit + Sarvam AI voice keys are configured."
            if (sarvam_set and livekit_set)
            else "LiveKit / Sarvam API keys not set — running in Demo Mode (browser voice & mock store active)."
        ),
    }


def _is_prescription_query(text: str) -> bool:
    low = text.lower()
    return any(kw in low for kw in PRESCRIPTION_KEYWORDS)


def _read_mock_orders() -> list[dict[str, Any]]:
    if not mock_store.MOCK_ORDERS_FILE.exists():
        return []
    try:
        data = json.loads(mock_store.MOCK_ORDERS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return list(reversed(data[-10:]))
    except json.JSONDecodeError:
        return []
    return []


async def handle_index(_request: web.Request) -> web.StreamResponse:
    return web.FileResponse(STATIC_DIR / "index.html")


async def handle_status(_request: web.Request) -> web.Response:
    usual_items = []
    usual_total = 0
    for entry in mock_store.USUAL_ORDER:
        subtotal = entry["quantity"] * entry["unit_price_inr"]
        usual_total += subtotal
        usual_items.append({**entry, "subtotal_inr": subtotal})

    categories = sorted({item["category"] for item in mock_store.CATALOG})
    return web.json_response(
        {
            "app": "Parayu",
            "keys": _keys_status(),
            "user_profile": mock_store.USER_PROFILE,
            "usual_order": {
                "items": usual_items,
                "total_inr": usual_total,
                "eta_mins": 12,
            },
            "categories": categories,
            "catalog_count": len(mock_store.CATALOG),
        }
    )


async def handle_catalog(request: web.Request) -> web.Response:
    query = request.query.get("q", "").strip()
    category = request.query.get("category", "").strip().lower()

    if query and _is_prescription_query(query):
        otc_items = [i for i in mock_store.CATALOG if i["category"] == "otc_wellness"]
        return web.json_response(
            {
                "prescription_warning": (
                    "Prescription medicines are not sold directly here. "
                    "Please check with your doctor or local pharmacy. "
                    "Here are our available over-the-counter wellness items:"
                ),
                "items": otc_items,
            }
        )

    items = mock_store._find_matching_items(query) if query else list(mock_store.CATALOG)
    if category and category != "all":
        items = [i for i in items if i["category"] == category]

    return web.json_response({"items": items, "prescription_warning": None})


async def handle_compare(request: web.Request) -> web.Response:
    item_name = request.query.get("item", "").strip()
    raw = await mock_store.compare_options(item_name)
    return web.json_response(json.loads(raw))


async def handle_list_orders(_request: web.Request) -> web.Response:
    return web.json_response({"orders": _read_mock_orders()})


async def handle_place_order(request: web.Request) -> web.Response:
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    items_summary = str(payload.get("items_summary", "")).strip()
    total_inr = int(payload.get("total_inr", 0))
    payment_mode = str(payload.get("payment_mode", "Cash on Delivery")).strip() or "Cash on Delivery"

    if not items_summary or total_inr <= 0:
        return web.json_response(
            {"error": "Please add at least one item before placing a demo order."},
            status=400,
        )

    raw = await mock_store.place_mock_order(
        items_summary=items_summary,
        total_inr=total_inr,
        payment_mode=payment_mode,
    )
    return web.json_response(json.loads(raw))


async def handle_assistant(request: web.Request) -> web.Response:
    """Process a voice or text utterance against the mock store without needing API keys."""
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    text = str(payload.get("text", "")).strip()
    low = text.lower()
    if not text:
        return web.json_response(
            {"reply": "Please tell me what groceries you would like today.", "action": None}
        )

    if _is_prescription_query(low):
        otc = [i for i in mock_store.CATALOG if i["category"] == "otc_wellness"]
        return web.json_response(
            {
                "reply": (
                    "We do not sell prescription medicines directly. Please check with your doctor "
                    "or local pharmacy. If you need over-the-counter wellness items, we have "
                    "Paracetamol for 34 rupees and Electral ORS for 110 rupees."
                ),
                "action": "show_items",
                "items": otc,
            }
        )

    if any(phrase in low for phrase in ("usual", "weekly", "roz ka", "regular", "same as last")):
        usual_raw = json.loads(await mock_store.get_usual_order())
        return web.json_response(
            {
                "reply": (
                    f"I have added your usual order: 2 litres of Amul Milk, 1 dozen eggs, and "
                    f"1 pack of bananas. The total is {usual_raw['total_inr']} rupees with Cash on "
                    f"Delivery in 12 minutes. Tap Review Order whenever you are ready."
                ),
                "action": "add_usual",
                "usual": mock_store.USUAL_ORDER,
            }
        )

    # Try matching items mentioned in the utterance
    matched_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    words = re.findall(r"[a-zA-Z]+", low)
    for item in mock_store.CATALOG:
        aliases = [a.lower() for a in item["aliases"]]
        name_low = item["name"].lower()
        if any(a in low for a in aliases) or any(w in name_low for w in words if len(w) >= 3):
            if item["id"] not in seen_ids:
                seen_ids.add(item["id"])
                matched_items.append(item)

    if matched_items:
        if "compare" in low or "cheaper" in low or "option" in low:
            first = matched_items[0]
            opts = first["options"]
            reply = (
                f"For {first['name']}, {opts[0]['platform']} has {opts[0]['pack']} for "
                f"{opts[0]['price_inr']} rupees in {opts[0]['eta_mins']} minutes, while "
                f"{opts[1]['platform']} has {opts[1]['pack']} for {opts[1]['price_inr']} rupees "
                f"in {opts[1]['eta_mins']} minutes."
            )
            return web.json_response(
                {"reply": reply, "action": "compare", "item": first}
            )

        summary = ", ".join(
            f"{i['name']} ({i['price_inr']} rupees)" for i in matched_items[:4]
        )
        return web.json_response(
            {
                "reply": f"I found {summary}. I have highlighted them below—tap Add to put them in your basket.",
                "action": "show_items",
                "items": matched_items[:6],
            }
        )

    return web.json_response(
        {
            "reply": (
                "I could not find that exact item in our demo store. You can ask for vegetables "
                "like onions, potatoes, or tomatoes, fruits, milk, eggs, bread, rice, atta, dal, "
                "or say order my usual."
            ),
            "action": None,
        }
    )


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/status", handle_status)
    app.router.add_get("/api/catalog", handle_catalog)
    app.router.add_get("/api/compare", handle_compare)
    app.router.add_get("/api/orders", handle_list_orders)
    app.router.add_post("/api/order", handle_place_order)
    app.router.add_post("/api/assistant", handle_assistant)
    return app


def main() -> None:
    port = int(os.environ.get("PORT", "3000"))
    status = _keys_status()
    print(f"[Parayu] Starting web storefront on http://0.0.0.0:{port}")
    print(f"[Parayu] {status['message']}")
    web.run_app(create_app(), host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
