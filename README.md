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

### One-Command Docker Setup (No `.env` or API Keys Required)
```bash
docker compose up --build
```
Then open **http://localhost:3000** in your browser.

- Starts cleanly **without a `.env` file or any secret keys** — displays a clear status banner for LiveKit/Sarvam keys while keeping the full elderly-friendly storefront, browser voice assistant, usual order, price comparison, and simulated order flow active.
- If you add a `.env` file (copied from `.env.example`) with LiveKit and Sarvam keys, the app automatically detects them.

### Local Python Setup
- **Web Storefront (port 3000, works without keys):**
  ```bash
  python web_app.py
  ```

- **LiveKit + Sarvam AI Voice Agent (requires `.env` keys):**
  ```bash
  python agent.py console   # mic & speakers in terminal
  python agent.py dev       # LiveKit Cloud worker
  ```

## Project Structure

- `web_app.py` & `static/index.html` — Elderly-friendly, Pnsara-inspired web storefront on port `3000` with large text controls, language picker, browser voice assistant, one-tap usual order, price comparison, and simulated checkout.
- `agent.py` — LiveKit `AgentServer`, `AgentSession`, Sarvam STT/LLM/TTS pipeline, dynamic language switching, barge-in interruption, and conversation instructions.
- `mock_store.py` — In-memory 29-item grocery & OTC catalog, saved user profile/usual order, and `@llm.function_tool` functions (`get_usual_order`, `list_available_items`, `search_groceries`, `compare_options`, `place_mock_order`).
- `Dockerfile` & `docker-compose.yml` — One-command containerized deployment on port `3000`.
