# Parayu — Voice-First Grocery Helper for Seniors

**Parayu** (*"Speak"* in Malayalam) lets elderly parents order groceries simply by calling a saved contact on their phone and speaking naturally in **Malayalam, Hindi, English, Tamil, Telugu, or Kannada** — no cluttered quick-commerce apps, tiny fonts, or accidental online checkouts.

Built with **LiveKit Agents (WebRTC + Data Channels)**, **Sarvam AI (`saaras:v4` + `sarvam-105b-conversations` + `bulbul:v4-flash`, voice Ritu)**, and **Swiggy Instamart MCP** with automatic zero-downtime fallback to a local 38-item Indian supermarket catalog.

---

## Why Parayu (Built for Seniors)

- **Feels like calling family**: Opens on a familiar iPhone **Contacts** book (`Parayu` in Favorites). One tap connects a normal, hands-free phone call with Mute, Hold, Speaker, and End — no push-to-talk or app navigation.
- **Speak any language, no menu**: Greets once and simply answers in whatever language the caller speaks. Each reply's script (Malayalam, Devanagari, Tamil...) switches the Bulbul v3 voice automatically, mid-call if they switch.
- **Asks when it matters, remembers the answer**: Clear requests ("two 500 ml toned milk, brown bread") are added in one step. Open ones ("milk", when the store has toned and full cream in two sizes) get one short question naming the real options. Code decides which is which from the catalog, not the model. The answer is remembered, so next time "milk" means their milk (`PARAYU_MEMORY_FILE`, default `.parayu_memory.json`).
- **Checks the basket**: Asking for a different size or type of something already in the order ("no, 500 ml, two packets") gets "you already have two one-litre milk; change it or keep both?" instead of a duplicate. "The first one", "remove the milk" and "make it two" work directly.
- **Location first**: The greeting names the delivery address, or asks which saved address when there are several, because stock and prices depend on it.
- **Patient, natural turn-taking**: Background voice cancellation on the caller's audio, local Silero VAD with ML barge-in detection, so a cough or TV doesn't cut Parayu off (and if one does, it resumes), and a short wait for slow speakers before replying.
- **Real-time visual trust slip**: While talking on the phone, a clean high-contrast **Paper Order Slip** (`A / A+ / A++` text sizing) updates in real time over the LiveKit Data Channel.
- **Safety guardrails**: Politely declines prescription medicines (offering OTC wellness like Paracetamol or ORS instead), reads back items + INR total + Cash on Delivery once before placing (enforced in code: the order is placed only after a read-back of that exact order and a reply from the caller), and strictly disables live checkout/payments in Instamart mode.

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

### Tuning the Voice on Real Calls
Turn-taking knobs (reply delay, VAD sensitivity, barge-in length, speech pace) are read from
`.env`; see the commented `PARAYU_*` entries in `.env.example`. Restart `start.py` after a change.
Caller audio passes through LiveKit's background voice cancellation (BVC) before any turn
detection, so nearby chatter doesn't hold the caller's turn open. If callers get cut off
mid-sentence, raise `PARAYU_ENDPOINT_MIN_DELAY`; if noise still triggers or holds turns,
raise `PARAYU_VAD_ACTIVATION` (e.g. `0.7`).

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
├── agent.py                     # LiveKit worker entrypoint: picks the agent, greets
├── agents/
│   ├── voice.py                 # Sarvam STT/LLM/TTS session, turn-taking, language-following voice
│   ├── mock_agent.py            # Demo-store agent & tools (add_items, swap_item, place_order...)
│   ├── instamart_agent.py       # Swiggy Instamart agent & tools (draft list -> Swiggy bag)
│   └── prompts.py               # Short persona prompts & greeting
├── mock_store.py                # Demo catalog, spoken-request matcher, simulated orders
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
