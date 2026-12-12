"""Centralized environment configuration and runtime mode helpers for Parayu."""

from __future__ import annotations

import os
from typing import Any, Literal

from dotenv import load_dotenv

load_dotenv()

CommerceMode = Literal["mock", "instamart", "auto"]


def get_port(default: int = 3000) -> int:
    raw = os.environ.get("PORT", str(default)).strip()
    try:
        return int(raw)
    except ValueError:
        return default


def get_commerce_provider_mode() -> Literal["mock", "instamart"]:
    """Return active commerce provider mode ('mock' or 'instamart')."""
    mode = os.environ.get("COMMERCE_PROVIDER", "mock").strip().lower()
    return "instamart" if mode == "instamart" else "mock"


def is_instamart_fallback_enabled() -> bool:
    """Whether Instamart mode should automatically fall back to the local catalog on auth/network errors."""
    raw = os.environ.get("INSTAMART_FALLBACK_TO_MOCK", "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def is_instamart_write_enabled() -> bool:
    """Explicit opt-in required before mutating a live Swiggy Instamart cart."""
    return os.environ.get("SWIGGY_MCP_ALLOW_CART_WRITE", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def has_all_voice_keys() -> bool:
    required = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "SARVAM_API_KEY")
    return all(bool(os.environ.get(k, "").strip()) for k in required)


def keys_status() -> dict[str, Any]:
    sarvam_set = bool(os.environ.get("SARVAM_API_KEY", "").strip())
    livekit_set = all(
        bool(os.environ.get(k, "").strip())
        for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
    )
    ready = sarvam_set and livekit_set
    return {
        "sarvam_key_set": sarvam_set,
        "livekit_keys_set": livekit_set,
        "live_voice_ready": ready,
        "message": (
            "LiveKit + Sarvam AI voice agent ready."
            if ready
            else "LiveKit / Sarvam API keys not set. Add them to .env to connect live voice."
        ),
    }
