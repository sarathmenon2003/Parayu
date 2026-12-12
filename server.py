"""Lightweight aiohttp web server & LiveKit token minter for Parayu.

Serves the elderly-friendly web interface on port 3000 (plus static CSS/JS
assets under ``/static``) and mints short-lived LiveKit WebRTC tokens so the
browser connects directly to ``agent.py``.

Starts cleanly WITHOUT a ``.env`` file or any API keys—returning a clear
``"keys not set"`` notice when live voice keys are unconfigured.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from aiohttp import web
from livekit import api

import config
import mock_store

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


async def handle_index(_request: web.Request) -> web.StreamResponse:
    return web.FileResponse(STATIC_DIR / "index.html")


async def handle_status(_request: web.Request) -> web.Response:
    mode = config.get_commerce_provider_mode()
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
            "fallback_enabled": config.is_instamart_fallback_enabled(),
            "checkout_enabled": mode == "mock",
            "keys": config.keys_status(),
            "user_profile": profile,
        }
    )


async def handle_token(_request: web.Request) -> web.Response:
    status = config.keys_status()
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
        .with_name(
            mock_store.USER_PROFILE["name"]
            if config.get_commerce_provider_mode() == "mock"
            else "Swiggy Shopper"
        )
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
    app.router.add_static("/static", STATIC_DIR)
    app.router.add_get("/api/status", handle_status)
    app.router.add_post("/api/token", handle_token)
    return app


def main() -> None:
    port = config.get_port()
    status = config.keys_status()
    print(f"[Parayu] Web UI listening on http://0.0.0.0:{port}", flush=True)
    print(f"[Parayu] {status['message']}", flush=True)
    web.run_app(create_app(), host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
