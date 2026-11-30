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

import aiohttp
from aiohttp import web
from dotenv import load_dotenv

import mock_store

load_dotenv()

SARVAM_LLM_URL = "https://api.sarvam.ai/v1/chat/completions"
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"

LANGUAGE_NAMES: dict[str, str] = {
    "en-IN": "English",
    "hi-IN": "Hindi",
    "ml-IN": "Malayalam",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
    "kn-IN": "Kannada",
}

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


WORD_NUMBERS: dict[str, int] = {
    "one": 1,
    "a": 1,
    "an": 1,
    "ek": 1,
    "two": 2,
    "do": 2,
    "three": 3,
    "teen": 3,
    "four": 4,
    "char": 4,
    "five": 5,
    "paanch": 5,
    "six": 6,
}


def _extract_quantity_for_match(text_low: str, keyword: str) -> int:
    """Look just before a matched item keyword for a spoken quantity (e.g. '2 onions', 'two milk')."""
    pattern = rf"(\b\d+\b|\b(?:{'|'.join(WORD_NUMBERS.keys())})\b)\s*(?:kg|kilo|kilos|litre|litres|liter|liters|l|pack|packs|packet|packets|dozen|loaf|bottle|strip|of)?\s*{re.escape(keyword)}"
    m = re.search(pattern, text_low)
    if not m:
        return 1
    token = m.group(1)
    if token.isdigit():
        return max(1, min(20, int(token)))
    return WORD_NUMBERS.get(token, 1)


CATALOG_BY_ID: dict[str, dict[str, Any]] = {item["id"]: item for item in mock_store.CATALOG}


def _compact_catalog_prompt() -> str:
    lines = [
        f"- id={item['id']} | {item['name']} ({item['unit']}) | Rs.{item['price_inr']} | {item['category']}"
        for item in mock_store.CATALOG
    ]
    return "\n".join(lines)


async def _call_sarvam_tts(text: str, language_code: str, api_key: str) -> str | None:
    """Synthesize speech with Sarvam Bulbul v3 and return base64 WAV audio, or None on failure."""
    clean_text = text.strip()[:480]
    if not clean_text:
        return None
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as session:
            async with session.post(
                SARVAM_TTS_URL,
                headers={"api-subscription-key": api_key, "Content-Type": "application/json"},
                json={
                    "text": clean_text,
                    "target_language_code": language_code if language_code in LANGUAGE_NAMES else "en-IN",
                    "model": "bulbul:v3",
                    "speaker": "shubh",
                },
            ) as resp:
                if resp.status != 200:
                    return None
                data = await resp.json()
                audios = data.get("audios") or []
                return audios[0] if audios else None
    except Exception:
        return None


async def _call_sarvam_assistant(
    text: str,
    language_code: str,
    history: list[dict[str, str]],
    cart_items: list[dict[str, Any]],
    api_key: str,
) -> dict[str, Any] | None:
    """Call Sarvam sarvam-105b-conversations to reply warmly and emit real-time cart actions."""
    lang_name = LANGUAGE_NAMES.get(language_code, "English")
    cart_desc = (
        ", ".join(f"{c.get('qty', 1)} x {c.get('name', c.get('id'))}" for c in cart_items)
        if cart_items
        else "empty"
    )

    system_prompt = f"""You are Parayu, a warm, patient voice grocery helper for elderly users in India.
Preferred language: {lang_name} ({language_code}).
CRITICAL LANGUAGE RULE: Write your "reply" STRICTLY in {lang_name}, including ALL numbers, quantities, and prices in {lang_name}. Never mix languages.
Keep "reply" short (1-2 simple sentences), warm, and easy to hear aloud (no markdown, bullets, or emojis).

Available in-stock store catalog (ONLY suggest or add items from this list):
{_compact_catalog_prompt()}

Saved usual weekly order (total Rs. 253, Cash on Delivery, 12 mins):
- 2 x Amul Taaza Toned Milk (milk_toned_1l)
- 1 x Farm Fresh White Eggs (eggs_12)
- 1 x Fresh Robusta Bananas (bananas_pack)

User's current basket: {cart_desc}

Rules:
- If the user tells you their preferred language (e.g. "English", "Hindi", "Malayalam", "Tamil", "Telugu", "Kannada"), set "set_language" to its BCP-47 code (en-IN, hi-IN, ml-IN, ta-IN, te-IN, kn-IN) and write your "reply" strictly in that newly chosen language, asking what groceries they need today.
- SUPERMARKET CLARIFICATION RULE: If the user asks for an item that has multiple variants WITHOUT specifying which one, DO NOT add it yet—ask a brief, friendly clarifying question listing the exact options:
  * Bread -> ask whether they want White Bread (400 g), Whole Wheat Bread (400 g), or Multigrain Bread (400 g).
  * Milk -> ask whether they want 500 ml Toned Milk, 1 litre Toned Milk, or 1 litre Full Cream Milk.
  * Eggs -> ask whether they want 6 white eggs, 12 white eggs, or 6 brown eggs.
  * Rice -> ask whether they want 1 kg Basmati, 5 kg Kerala Matta, or 5 kg Sona Masoori.
  * Cooking oil -> ask whether they want 1 litre Sunflower Oil or 1 litre Coconut Oil.
  Once they specify (or if they already specified, e.g. "wheat bread" or "1 litre toned milk"), add the exact catalog "id" immediately.
- EXACT UNITS RULE: NEVER say "one pack" or "one packet" when reading back items! Always speak the real supermarket weight, volume, or count—for example: "500 millilitres of Toned Milk", "1 litre of Full Cream Milk", "400 grams of Whole Wheat Bread", "1 kilogram of Red Onions", "6 bananas", or "12 white eggs".
- If the user asks for groceries/vegetables/fruits/dairy/staples/OTC items with a clear single match or specified variant, put them in "add" with their exact catalog "id" and integer "qty".
- If the user asks for "my usual" / weekly order, set "add_usual": true.
- If the user asks to remove an item, put its exact catalog "id" in "remove".
- If the user asks to clear/empty the basket, set "clear_cart": true.
- If the user explicitly confirms placing the order (e.g. "yes confirm", "place my order"), set "confirm_order": true.
- If the user asks for prescription medicines (antibiotics, BP/diabetes prescription tablets, sleeping pills, insulin), do NOT add them; politely explain prescription medicines are not sold directly, suggest checking with a doctor/pharmacy, and mention OTC Paracetamol or Electral ORS if helpful.
- NEVER invent or suggest items that are not in the catalog above.

Respond with ONLY valid JSON in this exact shape:
{{"reply": "...", "set_language": null, "add": [{{"id": "item_id", "qty": 1}}], "remove": [], "add_usual": false, "clear_cart": false, "confirm_order": false}}"""

    messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    # Sanitize history so it starts with 'user' and strictly alternates user/assistant
    cleaned_history: list[dict[str, str]] = []
    for turn in history[-6:]:
        role = turn.get("role")
        content = str(turn.get("content", "")).strip()
        if role not in ("user", "assistant") or not content:
            continue
        if not cleaned_history and role != "user":
            continue
        if cleaned_history and cleaned_history[-1]["role"] == role:
            cleaned_history[-1]["content"] += " " + content
        else:
            cleaned_history.append({"role": role, "content": content})
    if cleaned_history and cleaned_history[-1]["role"] == "user":
        cleaned_history.pop()
    messages.extend(cleaned_history)
    messages.append({"role": "user", "content": text})

    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=25)) as session:
            async with session.post(
                SARVAM_LLM_URL,
                headers={"api-subscription-key": api_key, "Content-Type": "application/json"},
                json={
                    "model": "sarvam-105b-conversations",
                    "messages": messages,
                    "temperature": 0.2,
                },
            ) as resp:
                if resp.status != 200:
                    err_body = await resp.text()
                    print(f"[Parayu] Sarvam LLM HTTP {resp.status}: {err_body[:300]}")
                    return None
                raw = await resp.json()
                content = raw["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        print(f"[Parayu] Sarvam LLM exception: {exc}")
        return None

    # Extract JSON object from model output
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        return {"reply": content, "action": None}
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {"reply": content, "action": None}

    reply = str(parsed.get("reply") or "Okay, updated your list.").strip()
    new_lang = parsed.get("set_language")
    if isinstance(new_lang, str) and new_lang in LANGUAGE_NAMES:
        language_code = new_lang
    else:
        new_lang = None
    add_list = parsed.get("add") or []
    remove_list = parsed.get("remove") or []
    add_usual = bool(parsed.get("add_usual"))
    clear_cart = bool(parsed.get("clear_cart"))
    confirm_order = bool(parsed.get("confirm_order"))

    resolved_adds: list[dict[str, Any]] = []
    for entry in add_list:
        if isinstance(entry, dict):
            item = CATALOG_BY_ID.get(str(entry.get("id", "")))
            if item:
                qty = max(1, min(20, int(entry.get("qty", 1) or 1)))
                resolved_adds.append({"item": item, "qty": qty})

    resolved_removes = [str(i) for i in remove_list if str(i) in CATALOG_BY_ID]

    result: dict[str, Any] = {
        "reply": reply,
        "action": None,
        "set_language": new_lang,
        "powered_by": "sarvam",
    }
    if clear_cart:
        result["action"] = "clear_cart"
    elif confirm_order:
        result["action"] = "confirm_order"
    elif add_usual:
        result["action"] = "add_usual"
        result["usual"] = mock_store.USUAL_ORDER
    elif resolved_removes:
        result["action"] = "remove_items"
        result["item_ids"] = resolved_removes
    elif resolved_adds:
        result["action"] = "add_items"
        result["items"] = resolved_adds

    audio_b64 = await _call_sarvam_tts(reply, language_code, api_key)
    if audio_b64:
        result["audio_base64"] = audio_b64

    return result


async def handle_assistant(request: web.Request) -> web.Response:
    """Process a voice or text utterance using Sarvam AI when configured, or local Demo Mode otherwise."""
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({"error": "Invalid JSON body"}, status=400)

    text = str(payload.get("text", "")).strip()
    language = str(payload.get("language", "en-IN")).strip() or "en-IN"
    history = payload.get("history") if isinstance(payload.get("history"), list) else []
    cart_items = payload.get("cart") if isinstance(payload.get("cart"), list) else []
    low = text.lower()
    if not text:
        return web.json_response(
            {"reply": "Tap Speak and tell me what you would like to order.", "action": None}
        )

    # Use live Sarvam AI (sarvam-105b-conversations + bulbul:v3 TTS) whenever SARVAM_API_KEY is set
    sarvam_key = os.environ.get("SARVAM_API_KEY", "").strip()
    if sarvam_key:
        sarvam_result = await _call_sarvam_assistant(text, language, history, cart_items, sarvam_key)
        if sarvam_result is not None:
            return web.json_response(sarvam_result)

    if _is_prescription_query(low):
        return web.json_response(
            {
                "reply": (
                    "We do not sell prescription medicines directly. Please check with your doctor "
                    "or local pharmacy. If you need over-the-counter items, you can ask for "
                    "Paracetamol (34 rupees) or Electral ORS (110 rupees)."
                ),
                "action": None,
            }
        )

    if any(phrase in low for phrase in ("clear list", "clear cart", "clear basket", "start over", "remove all", "empty")):
        return web.json_response(
            {
                "reply": "I have cleared your list. Tell me what you would like to add.",
                "action": "clear_cart",
            }
        )

    if any(phrase in low for phrase in ("confirm order", "place order", "place my order", "yes confirm", "confirm it")):
        return web.json_response(
            {
                "reply": "Opening your order confirmation now.",
                "action": "confirm_order",
            }
        )

    if any(phrase in low for phrase in ("usual", "weekly", "roz ka", "regular", "same as last")):
        usual_raw = json.loads(await mock_store.get_usual_order())
        return web.json_response(
            {
                "reply": (
                    f"Added your usual order to the list: 2 litres of Milk, 1 dozen Eggs, and "
                    f"1 pack of Bananas. Total is {usual_raw['total_inr']} rupees with Cash on Delivery."
                ),
                "action": "add_usual",
                "usual": mock_store.USUAL_ORDER,
            }
        )

    # Match all catalog items mentioned in the spoken sentence
    matched: list[tuple[dict[str, Any], int]] = []
    seen_ids: set[str] = set()
    for item in mock_store.CATALOG:
        # Prefer specific aliases (skip broad category aliases like 'vegetable', 'fruit', 'dairy', 'staples')
        specific_aliases = [
            a.lower()
            for a in item["aliases"]
            if a.lower() not in {"vegetable", "vegetables", "sabzi", "fruit", "fruits", "dairy", "staples", "beverages", "household", "otc", "bakery", "snacks"}
        ]
        hit_kw = None
        for alias in sorted(specific_aliases, key=len, reverse=True):
            matched_alias = (
                bool(re.search(rf"\b{re.escape(alias)}\b", low))
                if alias.isascii()
                else (alias in low)
            )
            if matched_alias:
                hit_kw = alias
                break
        if hit_kw and item["id"] not in seen_ids:
            seen_ids.add(item["id"])
            qty = _extract_quantity_for_match(low, hit_kw)
            matched.append((item, qty))

    is_remove = any(word in low for word in ("remove ", "delete ", "cancel ", "take off ", "drop "))

    if matched:
        if is_remove:
            names = ", ".join(item["name"] for item, _ in matched)
            return web.json_response(
                {
                    "reply": f"Removed {names} from your list.",
                    "action": "remove_items",
                    "item_ids": [item["id"] for item, _ in matched],
                }
            )

        if "compare" in low or "cheaper" in low or "option" in low:
            first, _ = matched[0]
            opts = first["options"]
            reply = (
                f"For {first['name']}, {opts[0]['platform']} has {opts[0]['pack']} for "
                f"{opts[0]['price_inr']} rupees in {opts[0]['eta_mins']} minutes, while "
                f"{opts[1]['platform']} has {opts[1]['pack']} for {opts[1]['price_inr']} rupees "
                f"in {opts[1]['eta_mins']} minutes."
            )
            return web.json_response({"reply": reply, "action": None})

        added_summary = ", ".join(f"{qty} {item['name']}" for item, qty in matched)
        return web.json_response(
            {
                "reply": f"Added {added_summary} to your list. Anything else, or tap Confirm Order when ready.",
                "action": "add_items",
                "items": [{"item": item, "qty": qty} for item, qty in matched],
            }
        )

    return web.json_response(
        {
            "reply": (
                "I did not catch a store item there. Try saying something like: "
                "Add onions and potatoes, 2 milk and bread, or Order my usual."
            ),
            "action": None,
        }
    )


async def handle_greet(request: web.Request) -> web.Response:
    """Return the opening greeting (with Sarvam Bulbul v3 audio when SARVAM_API_KEY is set)."""
    language = request.query.get("language", "en-IN").strip() or "en-IN"
    greeting = (
        "Hello! Welcome to Parayu, your grocery helper. "
        "Which language would you prefer to speak in—English, Hindi, Malayalam, or another language?"
    )
    sarvam_key = os.environ.get("SARVAM_API_KEY", "").strip()
    audio_b64 = await _call_sarvam_tts(greeting, language, sarvam_key) if sarvam_key else None
    return web.json_response(
        {
            "reply": greeting,
            "audio_base64": audio_b64,
            "powered_by": "sarvam" if audio_b64 else "demo",
        }
    )


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/status", handle_status)
    app.router.add_get("/api/greet", handle_greet)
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
