"""Local demo supermarket backed by ``data/mock_catalog.json``.

Pure data + matching helpers: the voice agent's tools live in ``agent.py``.
All orders are simulated and logged locally to ``mock_orders.json``; nothing
here makes a real payment, checkout, or network call.
"""

from __future__ import annotations

import json
import random
import re
import string
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from services.search_ranker import STOPWORDS, normalize_multilingual_query, parse_pack_measure, parse_query_intent

BASE_DIR = Path(__file__).resolve().parent
MOCK_CATALOG_FILE = BASE_DIR / "data" / "mock_catalog.json"
MOCK_ORDERS_FILE = BASE_DIR / "mock_orders.json"
DEFAULT_ETA_MINS = 12


def _load_catalog_bundle() -> dict[str, Any]:
    return json.loads(MOCK_CATALOG_FILE.read_text(encoding="utf-8"))


_BUNDLE = _load_catalog_bundle()

USER_PROFILE: dict[str, Any] = _BUNDLE["user_profile"]
USUAL_ORDER: list[dict[str, Any]] = _BUNDLE["usual_order"]
CATALOG: list[dict[str, Any]] = _BUNDLE["catalog"]
CATALOG_BY_ID: dict[str, dict[str, Any]] = {item["id"]: item for item in CATALOG}
CATEGORIES: tuple[str, ...] = tuple(dict.fromkeys(item["category"] for item in CATALOG))

_USUAL_IDS = {entry["item_id"] for entry in USUAL_ORDER}
_CATALOG_INDEX = {item["id"]: idx for idx, item in enumerate(CATALOG)}

# Words that describe a whole aisle rather than a product: they count, but weakly, so
# "fresh tomatoes" ranks by "tomatoes" and "vegetables" alone browses the aisle.
_GENERIC_WORDS = frozenset(
    {
        "vegetable", "vegetables", "veggies", "fruit", "fruits", "dairy", "bakery",
        "staples", "beverages", "household", "otc", "wellness", "snacks", "fresh",
        "groceries", "grocery", "items", "item", "things",
    }
)

# Words that carry no product meaning in a spoken request.
_FILLER_WORDS = STOPWORDS | frozenset(
    {
        "one", "two", "three", "four", "five", "six", "ten", "some", "any", "more", "also",
        "add", "buy", "order", "give", "send", "put", "remove", "delete", "cancel", "take",
        "for", "with", "to", "my", "in", "it", "that", "this", "is", "those", "these", "them",
        "x", "kg", "g", "gm", "gms", "grams", "gram", "ml", "litre", "liter", "litres", "liters",
        "ltr", "l", "pieces", "piece", "pcs", "loaf", "pouch", "bag", "jar", "bottle", "strip",
        "kind", "type", "good", "nice", "usual", "regular", "normal", "just", "only", "ok", "okay",
    }
)

_SPLIT_RE = re.compile(r"[\s,.;:!?()/&+\-\"']+")


def _tokens(text: str) -> list[str]:
    # Split on whitespace/punctuation only: ``\w`` would cut Indic words at vowel signs.
    return [t for t in _SPLIT_RE.split(text.lower()) if t]


def _variants(token: str) -> set[str]:
    out = {token}
    if len(token) > 3 and token.endswith("es"):
        out.add(token[:-2])
    if len(token) > 3 and token.endswith("s"):
        out.add(token[:-1])
    else:
        out.add(token + "s")
        out.add(token + "es")
    return out


def _item_words(item: dict[str, Any]) -> tuple[set[str], set[str]]:
    """Words naming the product (strong) vs words only inside a multi-word alias (weak).

    "milk bread" is an alias of white bread, but "milk" alone should not point at bread.
    """
    single = [a for a in item.get("aliases", []) if " " not in a.strip()]
    strong = {w for part in [item["name"], item["category"], item["unit"], *single] for w in _tokens(part)}
    phrases = [a for a in item.get("aliases", []) if " " in a.strip()]
    weak = {w for part in phrases for w in _tokens(part)} - strong
    return strong, weak


_ITEM_WORDS = {item["id"]: _item_words(item) for item in CATALOG}
_NAME_WORDS = {item["id"]: set(_tokens(item["name"])) for item in CATALOG}
# Multi-word aliases score as phrases; ones with a number ("6 eggs") encode a pack size,
# which the size logic handles, so they would otherwise pre-empt the type question.
_ITEM_PHRASES = {
    item["id"]: [
        a.lower() for a in item.get("aliases", []) if " " in a.strip() and not any(c.isdigit() for c in a)
    ]
    for item in CATALOG
}


def _score_item(item: dict[str, Any], query_tokens: list[str], padded_query: str) -> tuple[float, bool]:
    """Return ``(score, matched_a_product_word)`` for one catalog item."""
    words, weak_words = _ITEM_WORDS[item["id"]]
    name_words = _NAME_WORDS[item["id"]]
    score = 0.0
    core_hit = False
    for tok in query_tokens:
        generic = tok in _GENERIC_WORDS
        if _variants(tok) & words:
            score += 0.5 if generic else 2.0
            if not generic and _variants(tok) & name_words:
                # "atta" names the flour itself, not the bread that merely mentions it
                score += 0.5
            core_hit = core_hit or not generic
        elif _variants(tok) & weak_words:
            score += 0.25 if generic else 1.0
            core_hit = core_hit or not generic
        elif len(tok) >= 4 and any(
            w.startswith(tok) or (len(w) >= 4 and tok.startswith(w)) for w in words
        ):
            score += 0.25 if generic else 1.0
            core_hit = core_hit or not generic
        elif not generic:
            # An unmatched specific word ("cream", "brown") pulls the item down a little,
            # so the variant that matches everything the person said wins.
            score -= 0.5
    for phrase in _ITEM_PHRASES[item["id"]]:
        if f" {phrase} " in padded_query:
            score += 2.0
            core_hit = True
    return score, core_hit


def _query_tokens(query: str) -> tuple[list[str], str]:
    normalized = normalize_multilingual_query(query or "")
    combined = f"{(query or '').lower()} {normalized}"
    tokens = [t for t in dict.fromkeys(_tokens(combined)) if t not in _FILLER_WORDS and not t.isdigit()]
    return tokens, f" {' '.join(_tokens(combined))} "


def score_items(query: str, items: list[dict[str, Any]]) -> list[tuple[dict[str, Any], float]]:
    """Score only the given items against a request, best first; non-matches are dropped."""
    tokens, padded = _query_tokens(query)
    if not tokens:
        return []
    scored = []
    for item in items:
        score, core_hit = _score_item(item, tokens, padded)
        if score > 0 and (core_hit or all(t in _GENERIC_WORDS for t in tokens)):
            scored.append((item, score))
    scored.sort(key=lambda pair: -pair[1])
    return scored


def search_catalog(query: str, *, limit: int = 8, in_stock_only: bool = False) -> list[dict[str, Any]]:
    """Rank catalog items for a spoken grocery request ("1 litre paal", "brown bread").

    Matches whole words (with plural variants), aliases in English / Malayalam / Hindi,
    and multi-word alias phrases. Filler words ("the", "one", "please") never match, so
    "the first one" returns nothing rather than a random product. Ties prefer the size
    the person asked for, then items from their usual order.
    """
    query_tokens, padded = _query_tokens(query)
    if not query_tokens:
        return []
    normalized = normalize_multilingual_query(query or "")

    only_generic = all(t in _GENERIC_WORDS for t in query_tokens)
    if only_generic:
        category = next((c for t in query_tokens for c in CATEGORIES if t.rstrip("s") == c.rstrip("s")), None)
        hits = [i for i in CATALOG if category is None or i["category"] == category]
        if category is not None:
            return [i for i in hits if i.get("in_stock", True) or not in_stock_only][:limit]

    intent = parse_query_intent(normalized or query)

    scored: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    for item in CATALOG:
        if in_stock_only and not item.get("in_stock", True):
            continue
        score, core_hit = _score_item(item, query_tokens, padded)
        if score <= 0 or not (core_hit or only_generic):
            continue
        size_penalty = 1.0
        if intent.target_quantity_base is not None:
            val, dim = parse_pack_measure(item["unit"])
            if val is not None and dim == intent.target_dimension:
                size_penalty = abs(val - intent.target_quantity_base) / max(intent.target_quantity_base, 1.0)
            else:
                size_penalty = 5.0
        key = (
            0 if item.get("in_stock", True) else 1,
            -round(score, 2),
            round(size_penalty, 2),
            0 if item["id"] in _USUAL_IDS else 1,
            _CATALOG_INDEX[item["id"]],
        )
        scored.append((key, item))

    scored.sort(key=lambda pair: pair[0])
    return [item for _, item in scored[:limit]]


def item_kind(item: dict[str, Any]) -> str:
    """The kind of product ("milk" for every milk variant); OTC items are each their own kind."""
    prefix = item["id"].split("_")[0]
    return item["id"] if prefix == "otc" else prefix


def resolve_request(query: str) -> dict[str, Any] | None:
    """Work out which in-stock products a request could mean and what it leaves open.

    Returns ``None`` when nothing matches. Otherwise ``kind``, ``top`` (best match),
    ``candidates`` (in-stock products of that kind that fit the request equally well) and
    ``ask_about``: ``"type"`` when the candidates are different products, ``"size"`` when
    they come in different pack sizes and the request named none. Empty ``ask_about``
    means ``candidates[0]`` is what they asked for.
    """
    ranked = search_catalog(query, limit=10)
    if not ranked:
        return None
    tokens, _ = _query_tokens(query)
    if tokens and all(t in _GENERIC_WORDS for t in tokens):
        # "vegetables", "some fruits": a whole aisle, not one product
        aisle = [i for i in ranked if i.get("in_stock", True)]
        return {"kind": None, "top": aisle[0] if aisle else ranked[0], "candidates": aisle,
                "same_kind": aisle, "ask_about": ["which_items"]}
    in_stock = [i for i in ranked if i.get("in_stock", True)]
    top = in_stock[0] if in_stock else ranked[0]
    kind = item_kind(top)
    same_kind = [i for i in in_stock if item_kind(i) == kind]
    scores = {item["id"]: score for item, score in score_items(query, same_kind)}
    best = max(scores.values(), default=0.0)
    candidates = [i for i in same_kind if best - scores.get(i["id"], -99.0) < 0.5]

    intent = parse_query_intent(normalize_multilingual_query(query) or query)
    size_given = False
    if intent.target_quantity_base is not None:
        sized = [
            i
            for i in candidates
            if parse_pack_measure(i["unit"]) == (intent.target_quantity_base, intent.target_dimension)
        ]
        # A size with no matching pack ("2 litres") stays open: the agent offers the real packs.
        size_given = bool(sized)
        candidates = sized or candidates

    ask: list[str] = []
    if len({i["name"] for i in candidates}) > 1:
        ask.append("type")
    if not size_given and len({i["unit"] for i in candidates}) > 1:
        ask.append("size")
    return {"kind": kind, "top": top, "candidates": candidates, "same_kind": same_kind, "ask_about": ask}


def find_item(item_id_or_name: str) -> dict[str, Any] | None:
    """Resolve an exact catalog id or name, else the best ``search_catalog`` match."""
    key = (item_id_or_name or "").strip()
    if not key:
        return None
    if key in CATALOG_BY_ID:
        return CATALOG_BY_ID[key]
    low = key.lower()
    for item in CATALOG:
        if item["id"].lower() == low or item["name"].lower() == low:
            return item
    matches = search_catalog(key, limit=1)
    return matches[0] if matches else None


def item_brief(item: dict[str, Any]) -> dict[str, Any]:
    """Compact, speakable facts about one product for a tool result."""
    return {
        "product_id": item["id"],
        "name": item["name"],
        "size": item["unit"],
        "price_inr": item["price_inr"],
        "in_stock": bool(item.get("in_stock", True)),
    }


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


def place_mock_order(*, items_summary: str, total_inr: int, payment_mode: str = "Cash on Delivery") -> dict[str, Any]:
    """Log a simulated order to ``mock_orders.json`` and return its receipt."""
    order_id = _generate_mock_order_id()
    record = {
        "order_id": order_id,
        "simulated": True,
        "status": "MOCK_CONFIRMED",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "customer_name": USER_PROFILE["name"],
        "delivery_address": USER_PROFILE["address"],
        "items_summary": items_summary,
        "total_inr": int(total_inr),
        "payment_mode": payment_mode,
        "eta_mins": DEFAULT_ETA_MINS,
    }
    _append_order_log(record)
    return {
        "simulated": True,
        "order_id": order_id,
        "eta_mins": DEFAULT_ETA_MINS,
        "total_inr": int(total_inr),
        "payment_mode": payment_mode,
        "delivery_address": USER_PROFILE["address"],
    }
