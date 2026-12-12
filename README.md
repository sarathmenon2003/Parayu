# Parayu — Voice-First Grocery Helper for Seniors

**Parayu** (*"Speak"* in Malayalam) lets elderly parents order groceries simply by calling a saved contact on their phone and speaking naturally in **Malayalam, Hindi, English, Tamil, Telugu, or Kannada** — no cluttered quick-commerce apps, tiny fonts, or accidental online checkouts.

Built with **LiveKit Agents (WebRTC + Data Channels)**, **Sarvam AI (`saaras:v4` + `sarvam-105b-conversations` + `bulbul:v3`)**, and **Swiggy Instamart MCP** with automatic zero-downtime fallback to a local 38-item Indian supermarket catalog.

---

## Why Parayu (Built for Seniors)

- **Feels like calling family**: Opens on a familiar iPhone **Contacts** book (`Parayu` in Favorites). One tap connects a normal, hands-free phone call with Mute, Hold, Speaker, and End — no push-to-talk or app navigation.
- **Language-first & natural**: Greets warmly, asks for the user's preferred language first, and dynamically switches Sarvam Bulbul v3 TTS so all words, quantities, and rupee prices stay strictly in that language.
- **Supermarket-accurate & patient**: Clarifies variants (*White / Whole Wheat / Multigrain bread; 500 ml / 1 L Toned or Full Cream milk; Basmati / Kerala Matta / Sona Masoori rice*), speaks exact real-world units (`litres`, `grams`, `pieces`) instead of vague *"packs"*, and asks only one short question at a time.
- **Real-time visual trust slip**: While talking on the phone, a clean high-contrast **Paper Order Slip** (`A / A+ / A++` text sizing) updates in real time over the LiveKit Data Channel.
- **Safety guardrails**: Politely declines prescription medicines (offering OTC wellness like Paracetamol or ORS instead), reads back items + INR total + Cash on Delivery before confirming, and strictly disables live checkout/payments in Instamart mode.

---

## Engineering & Build Depth

- **Swiggy Instamart MCP + Automatic Fallback (`integrations/swiggy/`, `services/fallback_provider.py`, `services/mock_provider.py`)**:
  - Authenticated MCP client with OAuth token management, strict tool allowlist (checkout/payments blocked), and PII/street-address redaction.
  - `FallbackCommerceProvider` automatically fails over from live Swiggy Instamart to the local 38-item supermarket catalog (`data/mock_catalog.json`) if Swiggy auth is missing, expired, or unreachable.
- **Deterministic Multilingual Query Normalization & Ranking (`services/search_ranker.py`)**:
  - Maps Malayalam, Hindi, and Tamil grocery terms and quantities (*paal*, *mutta*, *ulli*, *ethapazham*, *randu*, *ara kilo*) before ranking and generating conversation guidance.
- **Per-Session Cart State & Conflict Detection (`services/session_state.py`)**:
  - Short session-scoped product refs (hiding provider SKU/SPIN IDs from the LLM), draft vs. synced cart states, SHA-256 cart fingerprinting (`compute_cart_fingerprint`) for concurrent modification detection, and explicit user approval hashes.
- **Automated Test Suite (`tests/`)**: Comprehensive unit tests covering search ranking, multilingual normalization, session state, Swiggy MCP safety/redaction, and automatic Instamart → Mock fallback.

---

## Quick Start

### One-Command Docker Setup (Works With or Without `.env`)
```bash
docker compose up --build
```
Then open **http://localhost:3000** in your browser and tap **Parayu** in Contacts.

- Starts cleanly **without a `.env` file or any secret keys** (displays a clear `"LiveKit / Sarvam API keys not set"` notice when keys are absent).
- When `.env` is configured (copied from `.env.example`), `start.py` launches both the web server on port `3000` and the LiveKit + Sarvam voice worker (`agent.py start`).

### Local Python Setup
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
python start.py
```

### Run Unit Tests
```bash
python -m unittest discover -s tests -v
```

---

## Project Structure

```text
├── start.py                     # Unified launcher (server.py + agent.py when keys are set)
├── config.py                    # Single source of truth for env vars & provider mode
├── server.py                    # aiohttp server (port 3000), /static assets & LiveKit /api/token
├── agent.py                     # LiveKit AgentServer entrypoint & voice session wiring
├── agents/prompts.py            # Prompts, supported Indian languages & IST meal-time hints
├── data/mock_catalog.json       # 38-item Indian supermarket catalog & saved usual order
├── services/
│   ├── commerce.py              # CommerceProvider protocol & SwiggyInstamartProvider
│   ├── mock_provider.py         # MockGroceryProvider backed by data/mock_catalog.json
│   ├── fallback_provider.py     # Automatic Instamart -> Mock fallback wrapper
│   ├── search_ranker.py         # Multilingual normalization, filtering & ranking
│   └── session_state.py         # Per-session cart state & SHA-256 fingerprinting
├── integrations/swiggy/         # Swiggy Instamart MCP client, OAuth, models & redaction
├── static/
│   ├── index.html               # Semantic markup (iPhone 16 Pro Contacts/Call + Paper Slip)
│   ├── styles.css               # Editorial Pnsara-inspired theme & locked iOS call UI
│   └── js/                      # audio.js, cart.js, call.js
└── tests/                       # Unit test suites
```
