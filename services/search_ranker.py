"""Deterministic multilingual query normalization, filtering, and ranking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from integrations.swiggy.models import NormalizedProduct

# Common Malayalam, Hindi, and Tamil grocery keywords mapped to English search tokens.
MULTILINGUAL_TERM_MAP: dict[str, str] = {
    # Milk
    "paal": "milk",
    "paalu": "milk",
    "paalum": "milk",
    "പാൽ": "milk",
    "പാലും": "milk",
    "doodh": "milk",
    "dudh": "milk",
    "दूध": "milk",
    # Eggs
    "mutta": "eggs",
    "muttayum": "eggs",
    "muttai": "eggs",
    "മുട്ട": "eggs",
    "മുട്ടയും": "eggs",
    "anda": "eggs",
    "ande": "eggs",
    "अंडा": "eggs",
    "अंडे": "eggs",
    # Bread
    "rotti": "bread",
    "ബ്രെഡ്": "bread",
    "ब्रेड": "bread",
    # Rice
    "ari": "rice",
    "arisi": "rice",
    "അരി": "rice",
    "chawal": "rice",
    "चावल": "rice",
    # Banana
    "pazham": "banana",
    "vazhapazham": "banana",
    "cherupazham": "banana",
    "പഴം": "banana",
    "kela": "banana",
    "केला": "banana",
    # Onion / Potato / Tomato / Sugar / Tea / Oil
    "ulli": "onion",
    "savala": "onion",
    "pyaaz": "onion",
    "pyaz": "onion",
    "aloo": "potato",
    "thakkali": "tomato",
    "tamatar": "tomato",
    "pachakari": "vegetables",
    "pachakkarikal": "vegetables",
    "sabzi": "vegetables",
    "tarkari": "vegetables",
    "vellarikka": "cucumber",
    "vendakka": "okra",
    "bhindi": "okra",
    "muringakka": "drumstick",
    "kariveppila": "curry leaves",
    "ethapazham": "nendran banana",
    "cheera": "spinach",
    "panchasara": "sugar",
    "cheeni": "sugar",
    "chaya": "tea",
    "chai": "tea",
    "enna": "oil",
    "tel": "oil",
    # Quantities & modifiers
    "oru": "1",
    "ek": "1",
    "onnu": "1",
    "randu": "2",
    "do": "2",
    "moonnu": "3",
    "teen": "3",
    "naalu": "4",
    "chaar": "4",
    "anju": "5",
    "paanch": "5",
    "aaru": "6",
    "che": "6",
    "chhah": "6",
    "half": "500 ml",
    "ara": "500",
    "aadha": "500",
    "kilo": "kg",
    "litre": "litre",
    "liter": "litre",
    "ltr": "ltr",
    "cheapest": "cheapest",
    "vila": "",
    "kuranja": "cheapest",
    "sasta": "cheapest",
    "venam": "",
    "chahiye": "",
    "um": "",
}

STOPWORDS: frozenset[str] = frozenset(
    {
        "i",
        "need",
        "want",
        "get",
        "me",
        "please",
        "enikku",
        "mujhe",
        "find",
        "the",
        "a",
        "an",
        "of",
        "and",
        "or",
        "another",
        "brand",
        "if",
        "unavailable",
        "available",
        "cheapest",
        "lowest",
        "price",
        "packets",
        "packet",
        "pack",
        "packs",
        "same",
    }
)

KNOWN_BRANDS: tuple[str, ...] = (
    "amul",
    "milma",
    "muralya",
    "nandini",
    "mother dairy",
    "aavin",
    "eggoz",
    "nila",
    "skm",
    "elite",
    "modern",
    "noice",
    "britannia",
    "harvest gold",
    "daawat",
    "india gate",
    "supreme harvest",
    "fortune",
    "aashirvaad",
    "tata",
)


@dataclass(frozen=True)
class ParsedQueryIntent:
    raw_query: str
    search_query: str
    keywords: list[str]
    requested_brand: str | None
    target_quantity_base: float | None  # ml, g, or pieces
    target_dimension: str | None  # "volume", "weight", "count"
    prefer_cheapest: bool


def normalize_multilingual_query(query: str) -> str:
    """Translate common regional grocery terms and number words into clean search text."""
    tokens = re.findall(r"[^\s,]+", query.strip())
    mapped: list[str] = []
    for tok in tokens:
        low = tok.lower().strip(".,!?\"'")
        if low in MULTILINGUAL_TERM_MAP:
            repl = MULTILINGUAL_TERM_MAP[low]
            if repl:
                mapped.append(repl)
        else:
            # Handle Malayalam suffix '-um' ("paalum" -> "paal") when attached
            if low.endswith("um") and low[:-2] in MULTILINGUAL_TERM_MAP:
                repl = MULTILINGUAL_TERM_MAP[low[:-2]]
                if repl:
                    mapped.append(repl)
            else:
                mapped.append(low)
    return " ".join(mapped).strip()


def parse_pack_measure(text: str | None) -> tuple[float | None, str | None]:
    """Parse pack descriptions like ``1 ltr``, ``500 ml x 2``, ``6 Pieces``, ``1 kg``."""
    if not text:
        return None, None
    s = text.lower().strip()
    # Handle multiplier suffix like "500 ml x 2" or "1 ltr x 4"
    mult = 1.0
    m_mult = re.search(r"(\d+(?:\.\d+)?)\s*(ml|l|ltr|litre|liter|g|gm|gms|kg|pieces?|pcs?)\s*[x×*]\s*(\d+)", s)
    if m_mult:
        val = float(m_mult.group(1))
        unit = m_mult.group(2)
        mult = float(m_mult.group(3))
    else:
        m_single = re.search(r"(\d+(?:\.\d+)?)\s*(ml|l|ltr|litre|liter|g|gm|gms|kg|pieces?|pcs?|eggs?)\b", s)
        if not m_single:
            return None, None
        val = float(m_single.group(1))
        unit = m_single.group(2)

    total = val * mult
    if unit in {"l", "ltr", "litre", "liter"}:
        return total * 1000.0, "volume"
    if unit == "ml":
        return total, "volume"
    if unit == "kg":
        return total * 1000.0, "weight"
    if unit in {"g", "gm", "gms"}:
        return total, "weight"
    return total, "count"


def parse_query_intent(raw_query: str) -> ParsedQueryIntent:
    normalized = normalize_multilingual_query(raw_query)
    low = normalized.lower()

    prefer_cheapest = any(w in low for w in ("cheapest", "lowest", "budget", "cheap"))
    requested_brand = next((b for b in KNOWN_BRANDS if b in low), None)

    target_val, target_dim = parse_pack_measure(low)
    if target_val is None:
        # Handle bare "6 eggs" -> 6 count
        m_count = re.search(r"\b(\d+)\s+(eggs?|bananas?|breads?|apples?)\b", low)
        if m_count:
            target_val = float(m_count.group(1))
            target_dim = "count"

    all_tokens = re.findall(r"[a-z0-9]+", low)
    keywords = [
        t
        for t in all_tokens
        if t not in STOPWORDS
        and not t.isdigit()
        and t not in {"ml", "l", "ltr", "litre", "liter", "g", "gm", "kg", "piece", "pieces", "pcs"}
    ]
    # Singularize simple plurals ("eggs" -> "egg", "bananas" -> "banana")
    singularized: list[str] = []
    for kw in keywords:
        singularized.append(kw[:-1] if len(kw) > 3 and kw.endswith("s") else kw)

    search_tokens = [t for t in all_tokens if t not in STOPWORDS]
    search_query = " ".join(search_tokens).strip() or normalized or raw_query.strip()

    return ParsedQueryIntent(
        raw_query=raw_query,
        search_query=search_query,
        keywords=list(dict.fromkeys(singularized)),
        requested_brand=requested_brand,
        target_quantity_base=target_val,
        target_dimension=target_dim,
        prefer_cheapest=prefer_cheapest,
    )


_HEALTHIER_BREAD_TERMS = (
    "brown",
    "whole wheat",
    "wholewheat",
    "atta",
    "multigrain",
    "multi grain",
    "millet",
    "oats",
    "bran",
    "high fibre",
    "zero maida",
)
_WHITE_BREAD_TERMS = ("white", "milk bread", "sandwich", "classic", "sweet bread")
_TONED_MILK_TERMS = ("toned", "double toned", "skim", "slim", "low fat")
_FULL_CREAM_MILK_TERMS = ("full cream", "rich", "gold", "buffalo", "pride")
_A2_MILK_TERMS = ("a2", "organic", "deshi")
_VEG_VARIETY_TERMS = (
    ("desi / country", ("desi", "country", "nattu", "local")),
    ("hybrid / regular", ("hybrid", "robusta", "regular")),
    ("organic", ("organic", "hydroponic")),
    ("nendran / plantain", ("nendran", "ethapazham")),
    ("yelakki / small sweet", ("yelakki", "poovan", "robusta")),
)
_GENERIC_VEG_QUERIES = frozenset({"vegetable", "vegetables", "veggie", "veggies", "sabzi", "pachakari", "produce"})
_STYLE_SPECIFIER_WORDS = frozenset(
    {
        "white", "brown", "wheat", "wholewheat", "atta", "multigrain", "millet", "oats",
        "toned", "skimmed", "skim", "full", "cream", "organic", "a2", "desi", "hybrid",
        "cherry", "basmati", "matta", "sona", "yelakki", "nendran", "robusta", "baby",
    }
)


def _classify_variant_style(prod: NormalizedProduct, intent: ParsedQueryIntent) -> str:
    """Group a product into a broad style bucket so variety isn't crowded out."""
    text = f"{prod.name} {prod.brand or ''}".lower()
    kws = set(intent.keywords)
    if "bread" in kws:
        if any(t in text for t in _HEALTHIER_BREAD_TERMS):
            return "bread:healthier"
        if any(t in text for t in _WHITE_BREAD_TERMS):
            return "bread:white"
        return "bread:other"
    if "milk" in kws:
        if any(t in text for t in _TONED_MILK_TERMS):
            return "milk:toned"
        if any(t in text for t in _FULL_CREAM_MILK_TERMS):
            return "milk:full_cream"
        if any(t in text for t in _A2_MILK_TERMS):
            return "milk:a2"
        return "milk:standard"
    if "rice" in kws:
        if "basmati" in text:
            return "rice:basmati"
        if "matta" in text or "kerala" in text or "red" in text:
            return "rice:matta"
        return "rice:everyday"
    for label, terms in _VEG_VARIETY_TERMS:
        if any(t in text for t in terms):
            return f"var:{label}"
    return "standard"


def _select_diverse_top_products(
    ordered: list[NormalizedProduct],
    intent: ParsedQueryIntent,
    limit: int,
) -> list[NormalizedProduct]:
    """Preserve style & pack-size variety when the user's query is broad."""
    has_style_hint = any(k in _STYLE_SPECIFIER_WORDS for k in intent.keywords)
    if intent.requested_brand or intent.target_quantity_base is not None or intent.prefer_cheapest or has_style_hint:
        return ordered[:limit]

    buckets: dict[tuple[str, str], list[NormalizedProduct]] = {}
    for prod in ordered:
        if prod.in_stock is False:
            continue
        style = _classify_variant_style(prod, intent)
        size_key = (prod.quantity_or_size or "").strip().lower()
        buckets.setdefault((style, size_key), []).append(prod)

    if len(buckets) <= 1:
        return ordered[:limit]

    selected: list[NormalizedProduct] = []
    seen_ids: set[tuple[str, str | None, str | None]] = set()
    # Round-robin across distinct (style, size) buckets so white+healthier or 500g+1kg stay represented
    while len(selected) < limit:
        added_any = False
        for key in list(buckets.keys()):
            items = buckets[key]
            if not items:
                continue
            cand = items.pop(0)
            ident = (cand.product_id, cand.spin_id, cand.quantity_or_size)
            if ident not in seen_ids:
                seen_ids.add(ident)
                selected.append(cand)
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break

    if len(selected) < limit:
        for prod in ordered:
            ident = (prod.product_id, prod.spin_id, prod.quantity_or_size)
            if ident not in seen_ids:
                seen_ids.add(ident)
                selected.append(prod)
                if len(selected) >= limit:
                    break
    return selected


def analyze_search_conversation_guidance(
    query: str,
    intent: ParsedQueryIntent,
    options: list[NormalizedProduct],
) -> dict[str, Any]:
    """Build structured conversational guidance so the LLM narrows down gently instead of dumping a list."""
    kws = set(intent.keywords)
    is_generic_veg = bool(kws & _GENERIC_VEG_QUERIES) or (
        len(kws) == 1 and any(w in _GENERIC_VEG_QUERIES for w in kws)
    )
    in_stock = [p for p in options if p.in_stock is not False]

    # Collect actually-available style labels (never invent varieties not present in options)
    available_styles: list[str] = []
    if "bread" in kws:
        has_white = any(_classify_variant_style(p, intent) == "bread:white" for p in in_stock)
        health_subtypes: list[str] = []
        for sub in ("brown", "whole wheat", "atta", "multigrain", "millet", "oats"):
            if any(sub in f"{p.name} {p.brand or ''}".lower() for p in in_stock):
                health_subtypes.append(sub)
        if has_white:
            available_styles.append("regular white bread")
        if health_subtypes:
            available_styles.append(f"healthier ({', '.join(dict.fromkeys(health_subtypes))})")
    elif "milk" in kws:
        if any(_classify_variant_style(p, intent) == "milk:toned" for p in in_stock):
            available_styles.append("toned / light milk")
        if any(_classify_variant_style(p, intent) == "milk:full_cream" for p in in_stock):
            available_styles.append("full-cream / regular milk")
        if any(_classify_variant_style(p, intent) == "milk:a2" for p in in_stock):
            available_styles.append("A2 / organic milk")
    elif "rice" in kws:
        if any(_classify_variant_style(p, intent) == "rice:everyday" for p in in_stock):
            available_styles.append("everyday rice (Sona Masoori / regular)")
        if any(_classify_variant_style(p, intent) == "rice:matta" for p in in_stock):
            available_styles.append("Kerala Matta / red rice")
        if any(_classify_variant_style(p, intent) == "rice:basmati" for p in in_stock):
            available_styles.append("Basmati rice")
    else:
        seen_var_labels: set[str] = set()
        for p in in_stock:
            st = _classify_variant_style(p, intent)
            if st.startswith("var:"):
                lbl = st[4:]
                if lbl not in seen_var_labels:
                    seen_var_labels.add(lbl)
                    available_styles.append(lbl)

    available_sizes = list(
        dict.fromkeys(
            (p.quantity_or_size or "").strip()
            for p in in_stock
            if (p.quantity_or_size or "").strip()
        )
    )

    has_style_spec = any(k in _STYLE_SPECIFIER_WORDS for k in kws)
    clarify_style = (not has_style_spec) and (len(available_styles) >= 2)
    clarify_qty_by_duration = (intent.target_quantity_base is None) and (len(available_sizes) >= 2)

    hints: list[str] = []
    if is_generic_veg:
        hints.append(
            "User asked generally for vegetables. Have a warm quick chat first: ask what dish they are "
            "cooking or which fresh vegetables they need (like onions, tomatoes, potatoes, or sambar/thoran items) "
            "and for how many days before searching individual items."
        )
    if clarify_style:
        hints.append(
            f"Do NOT list all brands or prices yet. Ask ONE short friendly question choosing between: "
            f"{' or '.join(available_styles)}."
        )
    if clarify_qty_by_duration:
        hints.append(
            f"User has not specified quantity. Ask warmly how many days they need it for (e.g. a couple of days "
            f"or the whole week), then recommend the best matching pack from available_pack_sizes: {available_sizes}."
        )

    return {
        "needs_clarification": bool(is_generic_veg or clarify_style or clarify_qty_by_duration),
        "is_generic_vegetables_query": is_generic_veg,
        "available_styles": available_styles,
        "available_pack_sizes": available_sizes,
        "conversation_hint": " ".join(hints) if hints else None,
    }


def filter_and_rank_products(
    raw_query: str,
    products: list[NormalizedProduct],
    *,
    limit: int = 5,
) -> tuple[list[NormalizedProduct], ParsedQueryIntent, bool]:
    """Deterministically filter fuzzy search noise and rank products.

    Returns ``(ranked_products, intent, brand_matched)``. Never substitutes an
    unrelated item for a nonsense query or hides when a requested brand is absent.
    """
    intent = parse_query_intent(raw_query)

    # Filter out irrelevant fallback recommendations from Swiggy's fuzzy search.
    relevant: list[tuple[int, NormalizedProduct]] = []
    for prod in products:
        haystack = " ".join(
            [
                prod.name.lower(),
                (prod.brand or "").lower(),
                (prod.quantity_or_size or "").lower(),
            ]
        )
        if not intent.keywords:
            relevant.append((1, prod))
            continue

        matches = sum(1 for kw in intent.keywords if kw in haystack)
        # Require at least one core product keyword match (non-brand keyword if brand was given)
        non_brand_kws = [kw for kw in intent.keywords if not intent.requested_brand or kw not in intent.requested_brand.split()]
        core_matches = sum(1 for kw in non_brand_kws if kw in haystack) if non_brand_kws else matches
        if matches > 0 and core_matches > 0:
            relevant.append((matches, prod))

    brand_matched = True
    if intent.requested_brand:
        brand_matched = any(
            intent.requested_brand in ((p.brand or "").lower() + " " + p.name.lower())
            for _, p in relevant
        )

    def _sort_key(entry: tuple[int, NormalizedProduct]) -> tuple[Any, ...]:
        keyword_hits, prod = entry
        stock_rank = 0 if prod.in_stock is not False else 1
        brand_rank = 0
        if intent.requested_brand:
            btext = ((prod.brand or "") + " " + prod.name).lower()
            brand_rank = 0 if intent.requested_brand in btext else 1

        size_penalty = 1.0
        if intent.target_quantity_base is not None:
            p_val, p_dim = parse_pack_measure(prod.quantity_or_size)
            if p_val is not None and p_dim == intent.target_dimension:
                diff = abs(p_val - intent.target_quantity_base)
                size_penalty = diff / max(intent.target_quantity_base, 1.0)
            else:
                size_penalty = 5.0

        price = prod.discounted_price_inr if prod.discounted_price_inr is not None else prod.price_inr
        price_val = price if price is not None else 1e9

        if intent.prefer_cheapest:
            return (stock_rank, brand_rank, round(size_penalty, 2), price_val, -keyword_hits)
        return (stock_rank, brand_rank, round(size_penalty, 2), -keyword_hits, price_val)

    relevant.sort(key=_sort_key)
    ordered = [p for _, p in relevant]
    ranked = _select_diverse_top_products(ordered, intent, limit)
    return ranked, intent, brand_matched
