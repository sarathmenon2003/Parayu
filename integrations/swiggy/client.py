"""Standalone Streamable HTTP MCP client for Swiggy Instamart.

Enforces an application-level tool allowlist, separates read-only operations
from opt-in cart mutations, applies bounded retries only to read-only calls,
and redacts sensitive PII/credentials from logs.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from contextlib import AsyncExitStack
from typing import Any

import httpx2
import mcp.types as mcp_types
from mcp import ClientSession
from mcp.client.auth import AuthorizationCodeResult, OAuthClientProvider
from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError, OAuthTokenError
from mcp.client.streamable_http import StreamableHTTPError, streamable_http_client

from integrations.swiggy.auth import (
    DEFAULT_REDIRECT_URI,
    SWIGGY_INSTAMART_MCP_URL,
    FileTokenStorage,
    build_oauth_provider,
    create_swiggy_http_client,
    resolve_token_file,
)
from integrations.swiggy.exceptions import (
    AuthenticationError,
    RateLimitError,
    SwiggyMCPError,
    SwiggyTimeoutError,
    TokenExpiredError,
    ToolExecutionError,
    ToolPermissionError,
)
from integrations.swiggy.models import DiscoveredTool, SafetyLevel

logger = logging.getLogger(__name__)

# Strict positive allowlists enforced at the application layer.
READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_addresses",
        "search_products",
        "your_go_to_items",
        "get_cart",
    }
)

CART_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "update_cart",
        "clear_cart",
    }
)

# Explicitly blocked state-changing / payment / order / address-mutation tools.
BLOCKED_TOOLS: frozenset[str] = frozenset(
    {
        "checkout",
        "confirm_order",
        "get_payment_options",
        "check_payment_status",
        "create_address",
        "delete_address",
        "get_orders",
        "track_order",
        "get_delivery_status",
        "report_error",
    }
)


def classify_tool_safety(tool_name: str) -> SafetyLevel:
    """Classify an MCP tool into read_only, cart_write, or blocked."""
    if tool_name in READ_ONLY_TOOLS:
        return "read_only"
    if tool_name in CART_WRITE_TOOLS:
        return "cart_write"
    return "blocked"


def redact_sensitive_text(text: str) -> str:
    """Redact tokens, phone numbers, and precise coordinates from log text."""
    masked = re.sub(r"Bearer\s+[A-Za-z0-9._-]+", "Bearer [REDACTED]", text, flags=re.IGNORECASE)
    masked = re.sub(r"\b(?:\+91[-\s]?)?[6-9]\d{9}\b", "[PHONE_REDACTED]", masked)
    return masked


def redact_address_payload(address: dict[str, Any]) -> dict[str, Any]:
    """Return a redacted copy of an address dictionary for safe logging/reporting."""
    redacted: dict[str, Any] = {}
    safe_keys = {
        "id",
        "addressId",
        "address_id",
        "defaultAddressId",
        "annotation",
        "addressCategory",
        "label",
        "city",
        "area",
        "locality",
        "pincode",
        "postalCode",
        "serviceable",
        "isServiceable",
        "is_default",
        "default",
    }
    for key, value in address.items():
        if key in safe_keys:
            redacted[key] = value
        elif key in {"address", "addressLine", "addressLine1", "addressLine2", "landmark", "flatNo", "houseNo"}:
            redacted[key] = "[ADDRESS_LINE_REDACTED]"
        elif key in {"mobile", "phone", "phoneNumber", "contactNumber", "name", "recipientName", "addressTag"}:
            redacted[key] = "[PII_REDACTED]"
        elif key in {"lat", "lng", "latitude", "longitude"}:
            redacted[key] = "[GEO_REDACTED]"
    return redacted


class SwiggyInstamartMCPClient:
    """Async context-managed client for the official Swiggy Instamart MCP server."""

    def __init__(
        self,
        *,
        server_url: str = SWIGGY_INSTAMART_MCP_URL,
        session_key: str = "default",
        token_path: str | None = None,
        redirect_uri: str = DEFAULT_REDIRECT_URI,
        timeout_seconds: float = 30.0,
        max_read_retries: int = 2,
        allow_cart_mutations: bool = False,
        interactive_auth: bool = False,
    ) -> None:
        self.server_url = server_url
        self.session_key = session_key
        self.redirect_uri = redirect_uri
        self.timeout_seconds = timeout_seconds
        self.max_read_retries = max(0, max_read_retries)
        self.allow_cart_mutations = allow_cart_mutations
        self.interactive_auth = interactive_auth

        self.storage = FileTokenStorage(resolve_token_file(session_key, token_path))
        self._lifecycle_task: asyncio.Task[None] | None = None
        self._close_event: asyncio.Event | None = None
        self._session: ClientSession | None = None
        self._oauth_provider: OAuthClientProvider | None = None
        self._tools_cache: dict[str, DiscoveredTool] | None = None

    def _build_headless_oauth_provider(self) -> OAuthClientProvider:
        async def _no_interactive_redirect(_url: str) -> None:
            raise TokenExpiredError(
                "No valid Swiggy OAuth session found. Run `python -m integrations.swiggy.auth login` first."
            )

        async def _no_interactive_callback() -> AuthorizationCodeResult:
            raise TokenExpiredError("Interactive browser OAuth is disabled in non-interactive mode.")

        return build_oauth_provider(
            server_url=self.server_url,
            storage=self.storage,
            redirect_uri=self.redirect_uri,
            redirect_handler=_no_interactive_redirect,
            callback_handler=_no_interactive_callback,
        )

    async def __aenter__(self) -> SwiggyInstamartMCPClient:
        await self.connect()
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()

    async def _run_session_owner(
        self,
        ready_fut: asyncio.Future[None],
        close_ev: asyncio.Event,
    ) -> None:
        """Keep the MCP AsyncExitStack inside one dedicated task so cancel scopes match on close."""
        stack = AsyncExitStack()
        try:
            assert self._oauth_provider is not None
            http_client = await stack.enter_async_context(
                create_swiggy_http_client(self._oauth_provider, timeout_seconds=self.timeout_seconds)
            )
            read_stream, write_stream = await stack.enter_async_context(
                streamable_http_client(url=self.server_url, http_client=http_client)
            )
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await asyncio.wait_for(session.initialize(), timeout=self.timeout_seconds)
            self._session = session
            if not ready_fut.done():
                ready_fut.set_result(None)
            await close_ev.wait()
        except TokenExpiredError as exc:
            if not ready_fut.done():
                ready_fut.set_exception(exc)
        except (OAuthFlowError, OAuthRegistrationError, OAuthTokenError) as exc:
            if not ready_fut.done():
                ready_fut.set_exception(AuthenticationError(f"Swiggy OAuth authentication failed: {exc}"))
        except TimeoutError as exc:
            if not ready_fut.done():
                ready_fut.set_exception(
                    SwiggyTimeoutError(
                        f"Timed out connecting to Swiggy Instamart MCP after {self.timeout_seconds}s."
                    )
                )
        except httpx2.HTTPStatusError as exc:
            if not ready_fut.done():
                if exc.response.status_code == 401:
                    ready_fut.set_exception(
                        TokenExpiredError("Swiggy OAuth token rejected (401). Please re-authenticate.")
                    )
                elif exc.response.status_code == 429:
                    ready_fut.set_exception(RateLimitError("Swiggy Instamart MCP rate limit exceeded (429)."))
                else:
                    ready_fut.set_exception(
                        SwiggyMCPError(f"HTTP error connecting to Swiggy Instamart MCP: {exc.response.status_code}")
                    )
        except StreamableHTTPError as exc:
            if not ready_fut.done():
                ready_fut.set_exception(SwiggyMCPError(f"Streamable HTTP transport error: {exc}"))
        except Exception as exc:
            if not ready_fut.done():
                ready_fut.set_exception(
                    SwiggyMCPError(f"Failed to connect to Swiggy Instamart MCP: {redact_sensitive_text(str(exc))}")
                )
        finally:
            self._session = None
            await stack.aclose()

    async def connect(self) -> None:
        """Open a Streamable HTTP MCP session using stored/refreshed OAuth tokens."""
        if self._session is not None:
            return

        if not self.interactive_auth:
            tokens = await self.storage.get_tokens()
            if tokens is None or not tokens.access_token:
                raise TokenExpiredError(
                    "Swiggy Instamart OAuth tokens are missing. Authenticate first with "
                    "`python -m integrations.swiggy.auth login`."
                )

        self._oauth_provider = self._build_headless_oauth_provider()
        loop = asyncio.get_running_loop()
        ready_fut: asyncio.Future[None] = loop.create_future()
        close_ev = asyncio.Event()
        self._close_event = close_ev
        self._lifecycle_task = asyncio.create_task(
            self._run_session_owner(ready_fut, close_ev),
            name="SwiggyInstamartMCPClient.owner",
        )
        try:
            await ready_fut
        except Exception:
            await self.close()
            raise

    async def close(self) -> None:
        """Close the MCP session and underlying HTTP client gracefully."""
        if self._close_event is not None:
            self._close_event.set()
        if self._lifecycle_task is not None:
            try:
                await self._lifecycle_task
            finally:
                self._lifecycle_task = None
                self._close_event = None
                self._session = None

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise SwiggyMCPError("SwiggyInstamartMCPClient is not connected.")
        return self._session

    async def discover_tools(self, *, refresh: bool = False) -> list[DiscoveredTool]:
        """List all tools exposed by the server along with safety classifications."""
        if self._tools_cache is not None and not refresh:
            return list(self._tools_cache.values())

        session = self._require_session()
        try:
            result = await asyncio.wait_for(session.list_tools(), timeout=self.timeout_seconds)
        except TimeoutError as exc:
            raise SwiggyTimeoutError("Timed out listing Swiggy Instamart MCP tools.") from exc

        discovered: list[DiscoveredTool] = []
        cache: dict[str, DiscoveredTool] = {}
        for tool in result.tools:
            raw_schema = getattr(tool, "input_schema", None)
            if raw_schema is None:
                raw_schema = getattr(tool, "inputSchema", None)
            schema = dict(raw_schema or {})
            props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
            required = list(schema.get("required") or [])
            optional = [k for k in props if k not in required]
            entry = DiscoveredTool(
                name=tool.name,
                description=tool.description or "",
                input_schema=schema,
                required_params=required,
                optional_params=optional,
                safety_level=classify_tool_safety(tool.name),
            )
            discovered.append(entry)
            cache[tool.name] = entry

        self._tools_cache = cache
        return discovered

    def assert_tool_allowed(self, tool_name: str) -> SafetyLevel:
        """Enforce the application-level allowlist before any tool call."""
        safety = classify_tool_safety(tool_name)
        if safety == "blocked" or tool_name in BLOCKED_TOOLS:
            raise ToolPermissionError(
                f"Tool '{tool_name}' is blocked by Parayu safety policy (orders, payments, and address edits are disabled)."
            )
        if safety == "cart_write" and not self.allow_cart_mutations:
            raise ToolPermissionError(
                f"Cart-modifying tool '{tool_name}' requires explicit cart-write opt-in."
            )
        return safety

    async def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
        """Execute an allowlisted MCP tool with bounded retries for read-only calls only."""
        safety = self.assert_tool_allowed(tool_name)
        session = self._require_session()
        payload = arguments or {}

        attempts = (1 + self.max_read_retries) if safety == "read_only" else 1
        last_exc: Exception | None = None

        for attempt in range(1, attempts + 1):
            try:
                result = await asyncio.wait_for(
                    session.call_tool(tool_name, payload),
                    timeout=self.timeout_seconds,
                )
                return self._parse_tool_result(tool_name, result)
            except (ToolPermissionError, TokenExpiredError, AuthenticationError):
                raise
            except TimeoutError as exc:
                last_exc = SwiggyTimeoutError(f"Tool '{tool_name}' timed out after {self.timeout_seconds}s.")
                if attempt >= attempts:
                    raise last_exc from exc
            except httpx2.HTTPStatusError as exc:
                status = exc.response.status_code
                if status == 401:
                    raise TokenExpiredError("Swiggy access token rejected (401).") from exc
                if status == 429:
                    last_exc = RateLimitError("Swiggy Instamart MCP rate limit exceeded (429).")
                    if attempt >= attempts:
                        raise last_exc from exc
                else:
                    raise ToolExecutionError(f"HTTP {status} calling tool '{tool_name}'.") from exc
            except ToolExecutionError:
                raise
            except Exception as exc:
                last_exc = ToolExecutionError(
                    f"Tool '{tool_name}' failed: {redact_sensitive_text(str(exc))}"
                )
                if attempt >= attempts:
                    raise last_exc from exc

            await asyncio.sleep(min(2.0, 0.5 * attempt))

        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _parse_tool_result(tool_name: str, result: mcp_types.CallToolResult) -> Any:
        """Extract structured data or text from an MCP CallToolResult."""
        is_error = getattr(result, "is_error", None)
        if is_error is None:
            is_error = getattr(result, "isError", False)
        if is_error:
            msg = SwiggyInstamartMCPClient._extract_text(result)
            raise ToolExecutionError(f"MCP tool '{tool_name}' returned error: {redact_sensitive_text(msg)}")

        structured = getattr(result, "structured_content", None)
        if structured is None:
            structured = getattr(result, "structuredContent", None)
        if structured is not None:
            return structured

        texts: list[str] = []
        for item in result.content:
            text_val = getattr(item, "text", None)
            if isinstance(text_val, str) and text_val.strip():
                texts.append(text_val)

        if not texts:
            return {"raw_content_count": len(result.content)}

        if len(texts) == 1:
            candidate = texts[0].strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                return {"text": candidate}

        parsed_items: list[Any] = []
        for chunk in texts:
            try:
                parsed_items.append(json.loads(chunk))
            except json.JSONDecodeError:
                parsed_items.append({"text": chunk})
        return parsed_items

    @staticmethod
    def _extract_text(result: mcp_types.CallToolResult) -> str:
        parts = [getattr(item, "text", "") for item in result.content if getattr(item, "text", None)]
        return " ".join(parts).strip() or "Unknown MCP tool error"
