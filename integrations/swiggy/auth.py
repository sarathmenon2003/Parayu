"""OAuth 2.1 + PKCE authentication and token storage for Swiggy Instamart MCP.

Uses the official Python ``mcp`` SDK's ``OAuthClientProvider`` (RFC 9728 protected
resource discovery, RFC 8414 authorization-server discovery, RFC 7591 dynamic
client registration, PKCE S256, and automatic refresh-token rotation) together
with a lightweight local ``aiohttp`` callback server on ``localhost``.

Tokens and client registrations are persisted per ``session_key`` under a
gitignored local directory (``.tokens/`` by default) and are never logged.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import webbrowser
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx2
from aiohttp import web
from mcp import ClientSession
from mcp.client.auth import AuthorizationCodeResult, OAuthClientProvider, TokenStorage
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
from pydantic import AnyUrl

from integrations.swiggy.exceptions import AuthenticationError, SwiggyTimeoutError

logger = logging.getLogger(__name__)

SWIGGY_INSTAMART_MCP_URL = "https://mcp.swiggy.com/im"
DEFAULT_REDIRECT_URI = "http://localhost:8765/callback"
DEFAULT_SCOPES = "mcp:tools mcp:resources mcp:prompts"
DEFAULT_TOKENS_DIR = Path(__file__).resolve().parents[2] / ".tokens"


def _sanitize_session_key(session_key: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "_", session_key.strip())
    return cleaned or "default"


def resolve_token_file(
    session_key: str = "default",
    token_path: str | Path | None = None,
) -> Path:
    """Resolve the local JSON path for storing one isolated OAuth session."""
    if token_path is not None:
        return Path(token_path)
    env_path = os.environ.get("SWIGGY_MCP_TOKEN_FILE", "").strip()
    if env_path and session_key == "default":
        return Path(env_path)
    safe_key = _sanitize_session_key(session_key)
    return DEFAULT_TOKENS_DIR / f"swiggy_instamart_{safe_key}.json"


class FileTokenStorage(TokenStorage):
    """Per-session JSON file storage for MCP OAuth tokens and client metadata."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _read_raw(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _write_raw(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        tmp_path.replace(self.path)

    async def get_tokens(self) -> OAuthToken | None:
        raw = self._read_raw().get("tokens")
        if not isinstance(raw, dict):
            return None
        try:
            return OAuthToken.model_validate(raw)
        except Exception:
            return None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        data = self._read_raw()
        data["tokens"] = tokens.model_dump(mode="json", exclude_none=True)
        data["tokens_saved_at"] = int(time.time())
        if tokens.expires_in is not None:
            data["expires_at"] = int(time.time()) + int(tokens.expires_in)
        self._write_raw(data)

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        raw = self._read_raw().get("client_info")
        if not isinstance(raw, dict):
            return None
        try:
            return OAuthClientInformationFull.model_validate(raw)
        except Exception:
            return None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        data = self._read_raw()
        data["client_info"] = client_info.model_dump(mode="json", exclude_none=True)
        self._write_raw(data)

    async def clear_tokens(self) -> None:
        data = self._read_raw()
        data.pop("tokens", None)
        data.pop("tokens_saved_at", None)
        data.pop("expires_at", None)
        if data:
            self._write_raw(data)
        elif self.path.exists():
            self.path.unlink()

    def get_redacted_status(self) -> dict[str, Any]:
        """Return safe non-secret metadata about stored credentials."""
        data = self._read_raw()
        tokens = data.get("tokens") if isinstance(data.get("tokens"), dict) else {}
        client_info = data.get("client_info") if isinstance(data.get("client_info"), dict) else {}
        expires_at = data.get("expires_at")
        now = int(time.time())
        return {
            "token_file": str(self.path),
            "has_access_token": bool(tokens.get("access_token")),
            "has_refresh_token": bool(tokens.get("refresh_token")),
            "scope": tokens.get("scope"),
            "client_id": client_info.get("client_id"),
            "expires_at": expires_at,
            "is_expired": bool(expires_at is not None and now >= int(expires_at)),
            "seconds_remaining": (int(expires_at) - now) if expires_at is not None else None,
        }


@dataclass
class CallbackConfig:
    redirect_uri: str = DEFAULT_REDIRECT_URI
    timeout_seconds: float = 300.0


class LocalOAuthCallbackServer:
    """Temporary localhost HTTP server that captures the OAuth authorization code."""

    def __init__(self, redirect_uri: str = DEFAULT_REDIRECT_URI) -> None:
        parsed = urlparse(redirect_uri)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1"}:
            raise AuthenticationError(
                f"Local callback server requires an http://localhost or http://127.0.0.1 URI, got {redirect_uri!r}"
            )
        self.redirect_uri = redirect_uri
        self.port = parsed.port or 8765
        self.callback_path = parsed.path or "/callback"
        self._runner: web.AppRunner | None = None
        self._future: asyncio.Future[AuthorizationCodeResult] | None = None

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self._future = loop.create_future()

        app = web.Application()
        app.router.add_get(self.callback_path, self._handle_callback)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()

        started_hosts: list[str] = []
        for host in ("127.0.0.1", "::1"):
            try:
                site = web.TCPSite(self._runner, host=host, port=self.port)
                await site.start()
                started_hosts.append(host)
            except OSError:
                continue

        if not started_hosts:
            await self.stop()
            raise AuthenticationError(f"Could not bind OAuth callback listener on port {self.port}.")

    async def _handle_callback(self, request: web.Request) -> web.Response:
        query = request.rel_url.query
        error = query.get("error")
        if error:
            desc = query.get("error_description") or error
            if self._future and not self._future.done():
                self._future.set_exception(AuthenticationError(f"OAuth authorization failed: {desc}"))
            return web.Response(
                status=400,
                content_type="text/html",
                text=(
                    "<html><body style='font-family:sans-serif;padding:2rem;'>"
                    "<h2>Swiggy authorization failed</h2>"
                    f"<p>{error}</p>"
                    "<p>You may close this tab and return to Parayu.</p>"
                    "</body></html>"
                ),
            )

        code = query.get("code")
        state = query.get("state")
        iss = query.get("iss")
        if not code:
            if self._future and not self._future.done():
                self._future.set_exception(AuthenticationError("OAuth callback arrived without an authorization code."))
            return web.Response(status=400, text="Missing authorization code.")

        if self._future and not self._future.done():
            self._future.set_result(AuthorizationCodeResult(code=code, state=state, iss=iss))

        return web.Response(
            status=200,
            content_type="text/html",
            text=(
                "<html><body style='font-family:sans-serif;padding:2rem;'>"
                "<h2>Parayu connected to Swiggy Instamart</h2>"
                "<p>Authentication succeeded. You can close this browser tab and return to your terminal.</p>"
                "</body></html>"
            ),
        )

    async def wait_for_code(self, timeout_seconds: float = 300.0) -> AuthorizationCodeResult:
        if self._future is None:
            raise AuthenticationError("OAuth callback server was not started.")
        try:
            return await asyncio.wait_for(self._future, timeout=timeout_seconds)
        except TimeoutError as exc:
            raise SwiggyTimeoutError(
                f"Timed out after {int(timeout_seconds)}s waiting for browser OAuth callback."
            ) from exc

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None


def build_oauth_provider(
    *,
    server_url: str = SWIGGY_INSTAMART_MCP_URL,
    storage: FileTokenStorage,
    redirect_uri: str = DEFAULT_REDIRECT_URI,
    redirect_handler: Callable[[str], Awaitable[None]] | None = None,
    callback_handler: Callable[[], Awaitable[AuthorizationCodeResult]] | None = None,
    scopes: str = DEFAULT_SCOPES,
) -> OAuthClientProvider:
    """Create an ``OAuthClientProvider`` configured for Swiggy Instamart MCP."""
    metadata = OAuthClientMetadata(
        client_name="Parayu Voice Assistant",
        redirect_uris=[AnyUrl(redirect_uri)],
        grant_types=["authorization_code", "refresh_token"],
        response_types=["code"],
        token_endpoint_auth_method="none",
        scope=scopes,
    )
    return OAuthClientProvider(
        server_url=server_url,
        client_metadata=metadata,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )


def create_swiggy_http_client(
    oauth_provider: OAuthClientProvider,
    timeout_seconds: float = 30.0,
) -> httpx2.AsyncClient:
    """Create an ``httpx2.AsyncClient`` wired with Swiggy OAuth 2.1 authentication."""
    return httpx2.AsyncClient(
        auth=oauth_provider,
        timeout=httpx2.Timeout(timeout_seconds, read=max(timeout_seconds, 60.0)),
    )


async def authenticate_interactive(
    *,
    session_key: str = "default",
    server_url: str = SWIGGY_INSTAMART_MCP_URL,
    redirect_uri: str = DEFAULT_REDIRECT_URI,
    timeout_seconds: float = 300.0,
    open_browser: bool = False,
    on_authorization_url: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Ensure a valid OAuth session exists, running browser PKCE login if needed."""
    storage = FileTokenStorage(resolve_token_file(session_key))
    callback_server = LocalOAuthCallbackServer(redirect_uri=redirect_uri)
    callback_started = False

    async def _redirect_handler(auth_url: str) -> None:
        nonlocal callback_started
        if not callback_started:
            await callback_server.start()
            callback_started = True
        if on_authorization_url is not None:
            on_authorization_url(auth_url)
        else:
            print(f"\n[Swiggy MCP OAuth] Open this URL in your browser to sign in:\n{auth_url}\n", flush=True)
        if open_browser:
            webbrowser.open(auth_url)

    async def _callback_handler() -> AuthorizationCodeResult:
        nonlocal callback_started
        if not callback_started:
            await callback_server.start()
            callback_started = True
        return await callback_server.wait_for_code(timeout_seconds=timeout_seconds)

    oauth_provider = build_oauth_provider(
        server_url=server_url,
        storage=storage,
        redirect_uri=redirect_uri,
        redirect_handler=_redirect_handler,
        callback_handler=_callback_handler,
    )

    try:
        async with create_swiggy_http_client(oauth_provider, timeout_seconds=30.0) as http_client:
            async with streamable_http_client(url=server_url, http_client=http_client) as (
                read_stream,
                write_stream,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    init_result = await session.initialize()
                    tools_result = await session.list_tools()
                    return {
                        "authenticated": True,
                        "server_name": getattr(init_result.serverInfo, "name", None),
                        "server_version": getattr(init_result.serverInfo, "version", None),
                        "protocol_version": str(getattr(init_result, "protocolVersion", "")),
                        "tool_count": len(tools_result.tools),
                        "token_status": storage.get_redacted_status(),
                    }
    finally:
        if callback_started:
            await callback_server.stop()


async def _cli_main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Swiggy Instamart MCP OAuth helper")
    parser.add_argument("command", choices=["login", "status", "logout"], default="status", nargs="?")
    parser.add_argument("--session", default="default", help="Isolated local session key")
    parser.add_argument("--open-browser", action="store_true", help="Open system browser automatically")
    parser.add_argument("--timeout", type=float, default=300.0, help="Seconds to wait for OAuth callback")
    args = parser.parse_args()

    storage = FileTokenStorage(resolve_token_file(args.session))

    if args.command == "status":
        print(json.dumps(storage.get_redacted_status(), indent=2))
        return

    if args.command == "logout":
        await storage.clear_tokens()
        print(json.dumps({"cleared": True, "session": args.session}, indent=2))
        return

    result = await authenticate_interactive(
        session_key=args.session,
        timeout_seconds=args.timeout,
        open_browser=args.open_browser,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(_cli_main())
