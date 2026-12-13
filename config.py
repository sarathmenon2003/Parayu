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


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_str(name: str, default: str) -> str:
    return os.environ.get(name, "").strip() or default


def voice_tuning() -> dict[str, Any]:
    """Turn-taking and speech knobs, overridable from ``.env`` while testing on real calls.

    Defaults suit an elderly caller in a home with background noise: a little patience
    before deciding they finished, and barge-in that ignores short noises.
    """
    return {
        # Sarvam models and voice, chosen on test calls (Dec 2026). If tool use or Malayalam
        # replies suffer on gemma4, sarvam-105b-conversations / sarvam-105b are the fallbacks. bulbul:v4-flash voices are
        # personas named <name>_<lang>_<style>; the spoken language still follows each reply.
        "stt_model": _env_str("PARAYU_STT_MODEL", "saaras:v4"),
        "llm_model": _env_str("PARAYU_LLM_MODEL", "gemma4"),
        "tts_model": _env_str("PARAYU_TTS_MODEL", "bulbul:v4-flash"),
        "tts_speaker": _env_str("PARAYU_TTS_SPEAKER", "simran_hi_conversation"),
        # Seconds of silence after the STT's end-of-speech before the agent replies.
        "endpoint_min_delay": _env_float("PARAYU_ENDPOINT_MIN_DELAY", 0.45),
        "endpoint_max_delay": _env_float("PARAYU_ENDPOINT_MAX_DELAY", 3.0),
        # Local Silero VAD: silence that closes a speech segment, and speech probability to open one.
        "vad_min_silence": _env_float("PARAYU_VAD_MIN_SILENCE", 0.45),
        "vad_activation_threshold": _env_float("PARAYU_VAD_ACTIVATION", 0.6),
        # Barge-in: how long the caller must talk over the agent before it stops.
        "interrupt_min_duration": _env_float("PARAYU_INTERRUPT_MIN_DURATION", 0.4),
        # After a false interruption (a cough, a TV), resume the sentence after this many seconds.
        "false_interruption_timeout": _env_float("PARAYU_FALSE_INTERRUPTION_TIMEOUT", 1.0),
        # ML barge-in detector on LiveKit Cloud; falls back to VAD barge-in on error.
        "adaptive_interruption": _env_bool("PARAYU_ADAPTIVE_INTERRUPTION", True),
        "tts_pace": _env_float("PARAYU_TTS_PACE", 1.05),
        "llm_temperature": _env_float("PARAYU_LLM_TEMPERATURE", 0.4),
        "stt_mode": os.environ.get("PARAYU_STT_MODE", "transcribe").strip() or "transcribe",
        # Clean the caller's audio before VAD and STT hear it: "bvc" removes background voices and
        # noise (a crowded room), "nc" removes noise only, "off" disables it.
        "noise_cancellation": (os.environ.get("PARAYU_NOISE_CANCELLATION", "bvc").strip().lower() or "bvc"),
        # Bias Sarvam STT toward grocery brands; turn off if the STT connection is rejected.
        "stt_keyterms": _env_bool("PARAYU_STT_KEYTERMS", True),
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
