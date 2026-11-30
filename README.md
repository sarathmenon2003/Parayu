# Parayu

A voice-first multilingual grocery ordering agent built with **LiveKit Agents** and **Sarvam AI**, designed for elderly users and Indian households.

> **Demo / Prototype Notice:** All orders are simulated against an in-memory mock store and logged locally to `mock_orders.json`. No real payments, checkouts, or external orders are ever made.

## Features

- **Language-first onboarding**: Asks for the user's preferred language on the first turn (English, Hindi, Malayalam, Tamil, Telugu, Kannada, Marathi, Bengali, Gujarati, Punjabi, Odia, Urdu, Assamese) and dynamically switches Sarvam Bulbul v3 TTS so speech, numbers, and INR prices stay consistent in that language.
- **Responsive barge-in / interruption**: Stops speaking immediately when the user interrupts.
- **Mock Indian grocery & OTC catalog**: 29 everyday items across vegetables, fruits, dairy, bakery, staples, beverages, household essentials, and OTC wellness items (Paracetamol, Electral ORS).
- **Saved "usual" order & comparisons**: Supports "order my usual", catalog search (English/Hinglish/regional keywords), two-option price & ETA comparison, and mandatory read-back confirmation (items, total in INR, Cash on Delivery, saved address) before logging a simulated order.
- **Safety guardrail**: Politely declines prescription medicines and suggests consulting a doctor/pharmacy while offering OTC/grocery alternatives when appropriate.

## Tech Stack

- **LiveKit Agents** (`livekit-agents[sarvam]>=1.9.0,<2`)
- **Sarvam AI**:
  - STT: `saaras:v4` (`language="unknown"`, `mode="transcribe"`, `high_vad_sensitivity=True`)
  - LLM: `sarvam-105b-conversations`
  - TTS: `bulbul:v3` (dynamic `target_language_code`)

## Setup

1. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # macOS / Linux
   source .venv/bin/activate
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   Copy `.env.example` to `.env` and fill in your keys:
   ```env
   LIVEKIT_URL=wss://your-project.livekit.cloud
   LIVEKIT_API_KEY=your_livekit_api_key
   LIVEKIT_API_SECRET=your_livekit_api_secret
   SARVAM_API_KEY=your_sarvam_api_key
   ```

## Running the App

### One-Command Docker Setup (Web UI + LiveKit Voice Worker)
```bash
docker compose up --build
```
Then open **http://localhost:3000** in your browser and tap **Start Talking**.

- Starts cleanly **without a `.env` file or any secret keys** (displays a clear `"LiveKit / Sarvam API keys not set"` notice on the main screen).
- When `.env` is configured (copied from `.env.example`), `start.py` automatically starts both the web UI on port `3000` and `agent.py start` so the browser connects directly over LiveKit WebRTC (`saaras:v4` STT + `sarvam-105b-conversations` LLM + `bulbul:v3` TTS) and updates the order slip in real time via the LiveKit data channel.

### Local Python Setup
- **Web UI + LiveKit Voice Agent together:**
  ```bash
  python start.py
  ```
- **Terminal-only voice test (mic & speakers):**
  ```bash
  python agent.py console
  ```

## Project Structure

- `agent.py` — LiveKit `AgentServer`, `AgentSession`, Sarvam STT/LLM/TTS pipeline, dynamic language switching, barge-in interruption, and real-time cart/transcript sync over the LiveKit data channel.
- `mock_store.py` — In-memory 38-item supermarket catalog (bread, milk, egg, rice, and oil variants), saved user profile/usual order, and simulated `mock_orders.json` logging.
- `server.py` & `static/index.html` — Lightweight `aiohttp` server on port `3000`, LiveKit token minter (`/api/token`), and elderly-friendly Pnsara-inspired LiveKit WebRTC interface.
- `start.py`, `Dockerfile`, & `docker-compose.yml` — One-command startup on port `3000` with zero-key fallback.
