"""Lightweight aiohttp web server & LiveKit token minter for Parayu.

Serves the elderly-friendly web interface on port 3000 and mints short-lived
LiveKit WebRTC tokens so the browser connects directly to ``agent.py``.

Starts cleanly WITHOUT a ``.env`` file or any API keys—returning a clear
``"keys not set"`` notice when live voice keys are unconfigured.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any

from aiohttp import web
from dotenv import load_dotenv
from livekit import api

import mock_store

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def _keys_status() -> dict[str, Any]:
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


async def handle_index(_request: web.Request) -> web.StreamResponse:
    return web.FileResponse(STATIC_DIR / "index.html")


def _commerce_mode() -> str:
    mode = os.environ.get("COMMERCE_PROVIDER", "mock").strip().lower()
    return "instamart" if mode == "instamart" else "mock"


async def handle_status(_request: web.Request) -> web.Response:
    mode = _commerce_mode()
    profile = (
        mock_store.USER_PROFILE
        if mode == "mock"
        else {
            "name": "Swiggy Shopper",
            "address": "Select delivery address in voice session",
            "default_payment_mode": "Live checkout disabled",
        }
    )
    return web.json_response(
        {
            "app": "Parayu",
            "commerce_provider": mode,
            "checkout_enabled": mode == "mock",
            "keys": _keys_status(),
            "user_profile": profile,
        }
    )


async def handle_token(_request: web.Request) -> web.Response:
    status = _keys_status()
    if not status["live_voice_ready"]:
        return web.json_response(
            {
                "configured": False,
                "message": status["message"],
            }
        )

    url = os.environ["LIVEKIT_URL"].strip()
    api_key = os.environ["LIVEKIT_API_KEY"].strip()
    api_secret = os.environ["LIVEKIT_API_SECRET"].strip()

    room_name = f"parayu-{secrets.token_hex(4)}"
    identity = f"shopper-{secrets.token_hex(3)}"

    token = (
        api.AccessToken(api_key, api_secret)
        .with_identity(identity)
        .with_name(mock_store.USER_PROFILE["name"] if _commerce_mode() == "mock" else "Swiggy Shopper")
        .with_grants(
            api.VideoGrants(
                room_join=True,
                room=room_name,
                can_publish=True,
                can_subscribe=True,
                can_publish_data=True,
            )
        )
        .to_jwt()
    )

    return web.json_response(
        {
            "configured": True,
            "url": url,
            "room": room_name,
            "identity": identity,
            "token": token,
        }
    )


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/", handle_index)
    app.router.add_get("/api/status", handle_status)
    app.router.add_post("/api/token", handle_token)
    return app


def main() -> None:
    port = int(os.environ.get("PORT", "3000"))
    status = _keys_status()
    print(f"[Parayu] Web UI listening on http://0.0.0.0:{port}", flush=True)
    print(f"[Parayu] {status['message']}", flush=True)
    web.run_app(create_app(), host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
