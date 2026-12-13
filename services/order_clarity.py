"""Deciding, from structure alone, whether a grocery request is specific enough to add.

The model interprets what the person meant; this module only answers a structural
question about the options a search returned: do they differ in type or pack size in
ways the request left open? If so the agent asks, unless a remembered choice settles it.
"""

from __future__ import annotations

from typing import Any

from integrations.swiggy.models import NormalizedProduct
from services.search_ranker import (
    _STYLE_SPECIFIER_WORDS,
    ParsedQueryIntent,
    analyze_search_conversation_guidance,
    parse_query_intent,
)

_NOT_A_KIND = frozenset({"x", "fresh", "pack", "packet", "packets", "pouch", "loaf", "bottle"})


def request_kind(text: str) -> str | None:
    """The kind of item a request is for: its head noun ("1 litre full cream milk" -> "milk")."""
    intent = parse_query_intent(text or "")
    brand_words = set((intent.requested_brand or "").split())
    candidates = [
        kw
        for kw in intent.keywords
        if kw not in _STYLE_SPECIFIER_WORDS and kw not in brand_words and kw not in _NOT_A_KIND
    ]
    if not candidates:
        # "atta" is both a style word ("atta bread") and a product: fall back to the last keyword
        candidates = [kw for kw in intent.keywords if kw not in brand_words and kw not in _NOT_A_KIND]
    if not candidates:
        return None
    kind = candidates[-1]
    if kind.endswith("oe"):  # "tomatoe" from singularising "tomatoes"
        kind = kind[:-1]
    return kind


def open_questions(
    request: str,
    intent: ParsedQueryIntent | Any,
    products: list[NormalizedProduct],
) -> dict[str, Any]:
    """What a request leaves open among in-stock options: ``type``, ``size``, or which items.

    Returns ``{"ask_about": [...], "available_types": [...], "available_sizes": [...]}``;
    an empty ``ask_about`` means the request is specific enough to add the best match.
    """
    parsed = intent if hasattr(intent, "keywords") else parse_query_intent(request)
    guidance = analyze_search_conversation_guidance(request, parsed, products)
    ask: list[str] = []
    if guidance["is_generic_vegetables_query"]:
        ask.append("which_items")
    has_style = any(k in _STYLE_SPECIFIER_WORDS for k in parsed.keywords) or bool(parsed.requested_brand)
    if not has_style and len(guidance["available_styles"]) >= 2:
        ask.append("type")
    if parsed.target_quantity_base is None and len(guidance["available_pack_sizes"]) >= 2:
        ask.append("size")
    return {
        "ask_about": ask,
        "available_types": guidance["available_styles"],
        "available_sizes": guidance["available_pack_sizes"],
    }
