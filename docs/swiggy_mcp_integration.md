# Swiggy Instamart MCP Integration (Parayu)

## 1. Phase 1 Repository Assessment

### Current Architecture & Pipeline
- **Entrypoints**: [start.py](../start.py) launches [server.py](../server.py) (`aiohttp` web UI on port `3000` + LiveKit WebRTC token minter `/api/token`) and `agent.py start` when LiveKit and Sarvam keys are set.
- **Voice Pipeline** ([agent.py](../agent.py)): `GroceryOrderingAgent` runs inside LiveKit `AgentSession` (`livekit-agents==1.9.0`, Python `3.13.5`) with Sarvam AI:
  - **STT**: `sarvam.STT(model="saaras:v4", language="unknown", mode="transcribe", high_vad_sensitivity=False)`
  - **LLM**: `sarvam.LLM(model="gemma4")` (set with `PARAYU_LLM_MODEL`; `sarvam-105b-conversations` is the Sarvam-trained fallback)
  - **TTS**: `sarvam.TTS(model="bulbul:v4-flash", speaker="simran_hi_conversation", pace=1.05, target_language_code=...)` switched per reply to the script the LLM answers in (`agents/voice.py`).
- **State & UI Synchronization** ([agent.py](../agent.py) + [static/index.html](../static/index.html)):
  - Cart state lives in `GroceryOrderingAgent._cart` and is pushed to the browser UI over LiveKit data-channel topic `cart_update` (`items`, `total_inr`, `address`, `payment_mode`, `eta_mins`, `language`, `confirmed_order`).
  - Transcripts and agent states (`listening`, `thinking`, `speaking`) publish over `ui_event`; UI stepper/remove/clear/confirm actions arrive on `ui_command`.
- **Mock Commerce** ([mock_store.py](../mock_store.py)):
  - Provides `USER_PROFILE`, `USUAL_ORDER`, `CATALOG`, `search_groceries`, `list_available_items`, `compare_options`, `get_usual_order`, and `place_mock_order` (writes to `mock_orders.json`).

### Compatibility Concerns Identified
1. **Transport auto-detection**: `livekit.agents.llm.mcp.MCPServerHTTP` defaults URLs not ending in `/mcp` to SSE unless `transport_type="streamable_http"` is explicitly set. Swiggy Instamart is at `https://mcp.swiggy.com/im` and uses Streamable HTTP.
2. **OAuth 2.1 + PKCE**: `MCPServerHTTP` accepts static/rotatable HTTP `headers` and does **not** perform RFC 9728 protected-resource discovery, RFC 8414 auth-server discovery, RFC 7591 dynamic client registration, PKCE `S256`, or refresh-token rotation natively.
3. **UI synchronization**: Exposing raw MCP tools directly to the LLM would bypass `GroceryOrderingAgent._cart` and `cart_update` LiveKit data-channel broadcasts to `static/index.html`.
4. **Safety & Elderly UX**: Raw MCP servers expose checkout, payment, order tracking, and address deletion tools (`confirm_order`, `checkout`, `delete_address`, etc.) that must never be reachable by the LLM in this phase.

---

## 2. Phase 3 OAuth & Architecture Comparison

### Verified Swiggy OAuth 2.1 Discovery Metadata
Verified live via HTTP GET against `mcp.swiggy.com`:
- `/.well-known/oauth-protected-resource`:
  - `resource`: `https://mcp.swiggy.com`
  - `authorization_servers`: `["https://mcp.swiggy.com/auth"]`
  - `scopes_supported`: `["mcp:tools", "mcp:resources", "mcp:prompts"]`
- `/.well-known/oauth-authorization-server/auth`:
  - `issuer`: `https://mcp.swiggy.com/auth`
  - `authorization_endpoint`: `https://mcp.swiggy.com/auth/authorize`
  - `token_endpoint`: `https://mcp.swiggy.com/auth/token`
  - `registration_endpoint`: `https://mcp.swiggy.com/auth/register`
  - `grant_types_supported`: `["authorization_code", "refresh_token"]`
  - `code_challenge_methods_supported`: `["S256"]`
  - `token_endpoint_auth_methods_supported`: `["none", "client_secret_post", "client_secret_basic"]`
- Localhost redirect (`http://localhost:8765/callback`) succeeds with Dynamic Client Registration (`client_id: "swiggy-mcp"`) and `GET /auth/authorize` consent redirect.
- Per Swiggy documentation, access tokens live 5 days (`432000`s) and refresh tokens rotate with a 30-day lifetime.

### Approach Comparison
- **Approach A (Native LiveKit `MCPServerHTTP`)**: Simple for static Bearer-key MCP servers, but lacks OAuth 2.1 PKCE/refresh lifecycle, response normalization for Indian multilingual speech, and `cart_update` UI state sync.
- **Approach B (Official Python `mcp` SDK + Controlled Function Tools + Lightweight Commerce Layer — Selected)**:
  - Uses `mcp==2.3.0` (`OAuthClientProvider` + `streamable_http_client` + `ClientSession`) for full OAuth 2.1 PKCE, DCR, and automatic token refresh.
  - Enforces an application-level positive allowlist in [integrations/swiggy/client.py](../integrations/swiggy/client.py).
  - Normalizes addresses, products, and cart totals in [services/commerce.py](../services/commerce.py) without fabricating missing fields.
  - Keeps [agent.py](../agent.py) untouched until live validation completes.
- **Approach C (Separate Microservice / Heavy Backend)**: Unnecessary complexity for an early-stage prototype.

---

## 3. Standalone Modules

- [integrations/swiggy/auth.py](../integrations/swiggy/auth.py): `FileTokenStorage`, `LocalOAuthCallbackServer`, `build_oauth_provider`, `authenticate_interactive`.
- [integrations/swiggy/client.py](../integrations/swiggy/client.py): `SwiggyInstamartMCPClient` with strict allowlist (`READ_ONLY_TOOLS`, opt-in `CART_WRITE_TOOLS`, blocked checkout/payment/address-write tools), bounded retries on read-only calls only, and PII/token redaction.
- [integrations/swiggy/models.py](../integrations/swiggy/models.py): Typed dataclasses (`DiscoveredTool`, `NormalizedAddress`, `NormalizedProduct`, `NormalizedCartItem`, `NormalizedCartSummary`).
- [integrations/swiggy/exceptions.py](../integrations/swiggy/exceptions.py): Typed exception hierarchy.
- [services/commerce.py](../services/commerce.py): `CommerceProvider` protocol and `SwiggyInstamartProvider`.
- [scripts/test_instamart.py](../scripts/test_instamart.py): Standalone CLI (read-only by default).
- [tests/test_swiggy_integration.py](../tests/test_swiggy_integration.py): Unit tests covering allowlists, retry semantics, PII redaction, token storage, and normalization.

---

## 4. Setup & Execution

```powershell
# 1. Authenticate once via browser (opens local callback on http://localhost:8765/callback)
.\.venv\Scripts\python.exe scripts/test_instamart.py --login --open-browser

# 2. Run read-only discovery, redacted addresses, product searches, and cart inspection
.\.venv\Scripts\python.exe scripts/test_instamart.py --all-readonly

# 3. Run unit tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 5. Live Validation Results (Verified 2026-12-08)

| Check | Status | Observed Summary |
|---|---|---|
| OAuth 2.1 PKCE + DCR | **PASS** | `client_id: "swiggy-mcp"`, scopes `mcp:tools mcp:resources mcp:prompts`, 5-day access token (`431959s` remaining) + refresh token stored in `.tokens/`. |
| Tool discovery (`list_tools`) | **PASS** | 17 tools discovered on `https://mcp.swiggy.com/im`: **4 read-only** (`get_addresses`, `search_products`, `your_go_to_items`, `get_cart`), **2 opt-in cart-write** (`update_cart`, `clear_cart`), **11 blocked** (`create_address`, `delete_address`, `add_gift_pack_to_cart`, `checkout`, `get_orders`, `track_order`, `get_delivery_status`, `report_error`, `get_payment_options`, `check_payment_status`, `confirm_order`). |
| Saved addresses (`get_addresses`) | **PASS** | Returned 8 saved addresses (`resolutionSource: "ranked_saved_address"`, `needsUserClarification: true`). PII (`addressLine`, `phoneNumber`, `addressTag`) redacted. |
| Product discovery (`search_products`) | **PASS** | Verified live prices, variants (`spinId`/`skuId`), stock (`inStock`), and 13-min SLA for `1 litre milk`, `6 eggs`, `brown bread`, `1 kg rice`, `bananas`, and `Amul milk`. |
| Read-only cart inspection (`get_cart`) | **PASS** | Existing cart preserved unmodified: `1 x Elite Chapati (10 Pieces)` — Subtotal `₹60.00`, Delivery Fee `₹35.70`, Handling Fee `₹12.00`, Small Cart Fee `₹23.60`, To Pay `₹131.00`. |
| Error & allowlist checks | **PASS** | Invalid `addressId` raised `ToolExecutionError`; blocked/write tools (`checkout`, `confirm_order`, `update_cart`, `delete_address`) raised `ToolPermissionError` in read-only mode. |
| Cart modification (`update_cart`) | **NOT TESTED** | Intentionally withheld pending explicit user approval to modify the real cart. |
| Unit tests (`unittest`) | **PASS** | 14/14 tests passing in [tests/test_swiggy_integration.py](../tests/test_swiggy_integration.py). |

---

## 6. LiveKit Voice Agent Integration (Implemented)

- **Mode Selection**: Controlled via `COMMERCE_PROVIDER=mock|instamart` (defaults to `mock`) and `SWIGGY_MCP_ALLOW_CART_WRITE=false|true` (defaults to `false`).
- **Session & Lifecycle** ([agent.py](../agent.py), [services/session_state.py](../services/session_state.py)):
  - `InstamartGroceryAgent` uses `CommerceSessionState` to track preferred language, confirmed delivery address, cached search results, short session-scoped references (`paal_1`, `milk_1`), local draft cart, baseline provider cart fingerprint, and exact-hash `SyncApprovalState`.
  - `SwiggyInstamartMCPClient` owns its `AsyncExitStack` in a dedicated asyncio task and closes cleanly via `ctx.add_shutdown_callback`.
  - If Instamart is unavailable when a call starts, the call falls back to the local catalog (`INSTAMART_FALLBACK_TO_MOCK=true`, default); failures during a call are reported to the caller, not swapped for mock data.
- **Multilingual & Deterministic Ranking** ([services/search_ranker.py](../services/search_ranker.py)):
  - Supports multi-item utterances with bounded concurrency (`max_concurrency=3`), Malayalam/Hindi/English keyword & quantity normalization (`oru litre paal`, `aaru mutta`, `500 ml x 2`), brand checks without silent substitution, and fuzzy noise filtering.
- **Draft vs. Synced Cart & Browser UI** ([server.py](../server.py), [static/index.html](../static/index.html)):
  - Voice & UI edits modify the local draft cart only (`Estimated Item Subtotal`, fees marked `"Calculated on Instamart sync"` rather than `₹0`).
  - `approve_and_sync_cart(user_confirmed=True)` verifies write opt-in, that the exact list (address + items + quantities) was read back and the person replied afterwards, valid address, exact proposal approval, and live `get_cart` fingerprint parity before updating Swiggy Instamart.
  - Real checkout and order placement are disabled in both [agents/instamart_agent.py](../agents/instamart_agent.py) (no order-placing tool, `confirm_order` UI command rejected) and [static/index.html](../static/index.html) (`confirmBtn.disabled = true`).

### Running the Voice Agent in Instamart Mode

```powershell
# 1. Ensure OAuth tokens are active
.\.venv\Scripts\python.exe scripts/test_instamart.py --status

# 2. Set environment variables (read-only preview vs opt-in cart sync)
$env:COMMERCE_PROVIDER="instamart"
$env:SWIGGY_MCP_ALLOW_CART_WRITE="true"   # or "false" for read-only draft mode

# 3. Start Web UI + LiveKit voice worker (requires LIVEKIT_* and SARVAM_API_KEY in .env)
.\.venv\Scripts\python.exe start.py
```

