"""Remembered product choices per kind of item ("bread" -> the brown bread they picked).

When a request is open ("bread", "milk") Parayu asks which one, unless the person already
chose that kind before; then it uses their choice and says so. Choices persist between
calls in a small JSON file (``PARAYU_MEMORY_FILE``, default ``.parayu_memory.json``).
"""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_FILE = Path(__file__).resolve().parent.parent / ".parayu_memory.json"
_LOCK = threading.Lock()


def memory_file() -> Path:
    raw = os.environ.get("PARAYU_MEMORY_FILE", "").strip()
    return Path(raw) if raw else _DEFAULT_FILE


class PreferenceMemory:
    """Product choices for one shopper profile (e.g. ``mock`` or ``instamart``)."""

    def __init__(self, profile: str, *, path: Path | None = None) -> None:
        self.profile = profile
        self.path = path or memory_file()

    def _read_all(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, json.JSONDecodeError):
            logger.warning("Could not read preference memory at %s; starting fresh", self.path)
            return {}

    def get(self, kind: str | None) -> dict[str, Any] | None:
        if not kind:
            return None
        choice = self._read_all().get(self.profile, {}).get(kind)
        return choice if isinstance(choice, dict) else None

    def remember(self, kind: str | None, choice: dict[str, Any]) -> None:
        if not kind:
            return
        with _LOCK:
            data = self._read_all()
            data.setdefault(self.profile, {})[kind] = choice
            try:
                self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
            except OSError:
                logger.warning("Could not save preference memory to %s", self.path, exc_info=True)
