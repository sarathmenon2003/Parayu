"""Unified entrypoint for Parayu (Docker & local one-command startup).

Always starts the web UI & token server (`server.py`) on port 3000.
When LiveKit and Sarvam API keys are configured, also starts the LiveKit +
Sarvam voice worker (`agent.py start`) in the background so browser WebRTC
sessions connect directly to the live voice agent.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys

from dotenv import load_dotenv

load_dotenv()


def _has_all_keys() -> bool:
    required = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET", "SARVAM_API_KEY")
    return all(bool(os.environ.get(k, "").strip()) for k in required)


def main() -> None:
    agent_proc: subprocess.Popen[bytes] | None = None

    if _has_all_keys():
        print("[Parayu] LiveKit + Sarvam keys found — starting voice agent worker...", flush=True)
        agent_proc = subprocess.Popen([sys.executable, "agent.py", "start"])
    else:
        print(
            "[Parayu] LiveKit / Sarvam API keys not set — starting web UI only (no .env required).",
            flush=True,
        )

    def _shutdown(_signum: int, _frame: object) -> None:
        if agent_proc and agent_proc.poll() is None:
            agent_proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        import server

        server.main()
    finally:
        if agent_proc and agent_proc.poll() is None:
            agent_proc.terminate()


if __name__ == "__main__":
    main()
