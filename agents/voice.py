"""Voice pipeline for Parayu: Sarvam STT / LLM / TTS on LiveKit, tuned for elderly callers.

Two things live here so both grocery agents share them:

* ``build_agent_session`` wires the models and the turn-taking rules (local Silero VAD,
  adaptive barge-in, resume after false interruptions, patient endpointing).
* ``LanguageAwareAgent`` follows the caller's language without asking: whatever script the
  LLM replies in (Malayalam, Hindi, English...) picks the Bulbul voice language for that reply.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator
from typing import Any

from livekit import rtc
from livekit.agents import inference
from livekit.agents.voice import Agent, AgentSession, ModelSettings, room_io
from livekit.plugins import sarvam

import config

logger = logging.getLogger(__name__)

DEFAULT_LANGUAGE = "en-IN"

# Unicode blocks of the Indic scripts Bulbul v3 speaks. Devanagari maps to Hindi unless the
# caller was heard speaking Marathi.
_SCRIPT_BLOCKS: tuple[tuple[str, int, int], ...] = (
    ("hi-IN", 0x0900, 0x097F),
    ("bn-IN", 0x0980, 0x09FF),
    ("pa-IN", 0x0A00, 0x0A7F),
    ("gu-IN", 0x0A80, 0x0AFF),
    ("od-IN", 0x0B00, 0x0B7F),
    ("ta-IN", 0x0B80, 0x0BFF),
    ("te-IN", 0x0C00, 0x0C7F),
    ("kn-IN", 0x0C80, 0x0CFF),
    ("ml-IN", 0x0D00, 0x0D7F),
)
SUPPORTED_TTS_LANGUAGES = frozenset({code for code, _, _ in _SCRIPT_BLOCKS} | {"en-IN", "mr-IN"})

# Words Sarvam STT should favour: brands and grocery words that are easy to mishear.
# saaras:v4 works best with a short list (about 10-20 terms).
STT_KEYTERMS: list[str] = [
    "Parayu",
    "Amul",
    "Milma",
    "Britannia",
    "Aashirvaad",
    "India Gate",
    "Kerala Matta",
    "Sona Masoori",
    "Tata Sampann",
    "Red Label",
    "Bru",
    "Paneer",
    "Atta",
    "Toor Dal",
    "Electral",
    "Paracetamol",
    "Instamart",
]

_SENTENCE_END = re.compile(r"[.!?।]\s*$")


def _count_latin_letters(text: str) -> int:
    return sum(1 for ch in text if "a" <= ch.lower() <= "z")


def detect_script_language(text: str, *, user_language: str | None = None) -> str | None:
    """Return the TTS language code for the dominant script in ``text``.

    Any Indic letters win over Latin ones, because an Indic voice reads English brand
    names fine while an English voice cannot read Malayalam. ``None`` means no letters yet.
    """
    counts: dict[str, int] = {}
    for ch in text:
        cp = ord(ch)
        for code, start, end in _SCRIPT_BLOCKS:
            if start <= cp <= end:
                counts[code] = counts.get(code, 0) + 1
                break
    if counts:
        code = max(counts, key=counts.__getitem__)
        if code == "hi-IN" and user_language == "mr-IN":
            return "mr-IN"
        return code
    if _count_latin_letters(text):
        return DEFAULT_LANGUAGE
    return None


def normalize_language_code(code: Any) -> str | None:
    """Map an STT language tag ("ml-IN", "ml", "unknown") onto a supported TTS code."""
    raw = str(code or "").strip()
    if not raw or raw.lower() in {"unknown", "auto", "none"}:
        return None
    base = raw.split("-")[0].lower()
    candidate = f"{base}-IN"
    if base == "or":
        candidate = "od-IN"
    return candidate if candidate in SUPPORTED_TTS_LANGUAGES else None


async def safe_publish(room: rtc.Room | None, topic: str, payload: dict[str, Any]) -> None:
    """Publish a JSON payload over the LiveKit data channel when connected to a room."""
    if room is None or room.local_participant is None:
        return
    try:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        await room.local_participant.publish_data(data, reliable=True, topic=topic)
    except Exception:
        logger.debug("data channel publish failed", exc_info=True)


class LanguageAwareAgent(Agent):
    """Agent base that speaks each reply in the language (script) the LLM wrote it in."""

    def __init__(self, *, instructions: str, room: rtc.Room | None = None, **kwargs: Any) -> None:
        super().__init__(instructions=instructions, **kwargs)
        self._room: rtc.Room | None = room
        self.user_language: str | None = None
        self.tts_language: str = DEFAULT_LANGUAGE

    def user_turn_count(self) -> int:
        """User messages in this agent's conversation; counts spoken and typed turns alike.

        Approval guards compare this before and after a read-back: a "yes" only counts if
        the person said something after the summary was produced.
        """
        return sum(
            1 for item in self.chat_ctx.items if getattr(item, "type", None) == "message" and item.role == "user"
        )

    def note_user_language(self, language: Any) -> None:
        """Remember the language the STT heard, used to split Hindi from Marathi."""
        code = normalize_language_code(language)
        if code:
            self.user_language = code

    async def _apply_tts_language(self, code: str) -> None:
        if code == self.tts_language:
            return
        self.tts_language = code
        try:
            session_tts = self.session.tts
        except RuntimeError:  # not attached to a running session (unit tests)
            session_tts = None
        if isinstance(session_tts, sarvam.TTS):
            session_tts.update_options(target_language_code=code)
        logger.info("[Parayu] speaking in %s", code)
        await safe_publish(self._room, "ui_event", {"type": "language", "language_code": code})

    async def tts_node(
        self,
        text: AsyncIterable[str],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[rtc.AudioFrame, None]:
        # Sarvam fixes the voice language when a stream opens, so read just enough of the
        # reply to see its script, switch the voice, then synthesize the whole reply.
        source: AsyncIterator[str] = text.__aiter__()
        head: list[str] = []
        exhausted = False
        while True:
            try:
                chunk = await source.__anext__()
            except StopAsyncIteration:
                exhausted = True
                break
            head.append(chunk)
            joined = "".join(head)
            detected = detect_script_language(joined, user_language=self.user_language)
            if detected and detected != DEFAULT_LANGUAGE:
                break
            latin = _count_latin_letters(joined)
            if latin >= 24 or (latin >= 6 and _SENTENCE_END.search(joined)):
                break

        resolved = detect_script_language("".join(head), user_language=self.user_language)
        await self._apply_tts_language(resolved or self.tts_language)

        async def _replay() -> AsyncGenerator[str, None]:
            for piece in head:
                yield piece
            if not exhausted:
                while True:
                    try:
                        yield await source.__anext__()
                    except StopAsyncIteration:
                        return

        async for frame in Agent.default.tts_node(self, _replay(), model_settings):
            yield frame


def build_agent_session() -> AgentSession:
    """Create the AgentSession with Sarvam models and elder-friendly turn-taking.

    Keyterms are a saaras:v4 feature; with another STT model leave PARAYU_STT_KEYTERMS off.
    """
    tuning = config.voice_tuning()

    interruption: dict[str, Any] = {
        "enabled": True,
        "mode": "adaptive" if tuning["adaptive_interruption"] else "vad",
        "min_duration": tuning["interrupt_min_duration"],
        "resume_false_interruption": True,
        "false_interruption_timeout": tuning["false_interruption_timeout"],
    }

    return AgentSession(
        stt=sarvam.STT(
            language="unknown",
            model=tuning["stt_model"],
            mode=tuning["stt_mode"],
            high_vad_sensitivity=False,
            flush_signal=True,
            keyterms=STT_KEYTERMS if tuning["stt_keyterms"] else None,
        ),
        llm=sarvam.LLM(model=tuning["llm_model"], temperature=tuning["llm_temperature"]),
        tts=sarvam.TTS(
            model=tuning["tts_model"],
            speaker=tuning["tts_speaker"],
            target_language_code=DEFAULT_LANGUAGE,
            pace=tuning["tts_pace"],
        ),
        vad=inference.VAD(
            min_silence_duration=tuning["vad_min_silence"],
            activation_threshold=tuning["vad_activation_threshold"],
        ),
        turn_handling={
            "turn_detection": "stt",
            "endpointing": {
                "min_delay": tuning["endpoint_min_delay"],
                "max_delay": tuning["endpoint_max_delay"],
            },
            "interruption": interruption,
        },
    )


def build_room_options() -> room_io.RoomOptions:
    """Room input with the caller's audio cleaned before VAD, STT and barge-in see it.

    In a noisy room, other people's voices are real speech: without this, the detectors
    hear the chatter as the caller still talking and the turn never ends.
    """
    mode = config.voice_tuning()["noise_cancellation"]
    filter_options = None
    if mode in {"bvc", "nc"}:
        try:
            from livekit.plugins import noise_cancellation

            filter_options = noise_cancellation.BVC() if mode == "bvc" else noise_cancellation.NC()
        except Exception:  # plugin missing or its native model failed to load
            logger.warning("Noise cancellation unavailable; using raw microphone audio", exc_info=True)
    logger.info("[Parayu] input noise cancellation: %s", mode if filter_options else "off")
    return room_io.RoomOptions(audio_input=room_io.AudioInputOptions(noise_cancellation=filter_options))


def wire_session_events(session: AgentSession, agent: LanguageAwareAgent, room: rtc.Room) -> None:
    """Stream agent state and transcripts to the web UI and feed STT language to the agent."""

    def _publish(payload: dict[str, Any]) -> None:
        asyncio.create_task(safe_publish(room, "ui_event", payload))

    @session.on("agent_state_changed")
    def _on_agent_state(ev: Any) -> None:
        _publish({"type": "state", "state": str(getattr(ev, "new_state", "") or "")})

    @session.on("user_input_transcribed")
    def _on_user_transcript(ev: Any) -> None:
        text = (getattr(ev, "transcript", "") or "").strip()
        if not text:
            return
        is_final = bool(getattr(ev, "is_final", False))
        if is_final:
            agent.note_user_language(getattr(ev, "language", None))
            logger.info("[Parayu] user (%s): %s", getattr(ev, "language", None), text)
        _publish({"type": "user_transcript", "text": text, "is_final": is_final})

    @session.on("conversation_item_added")
    def _on_item_added(ev: Any) -> None:
        item = getattr(ev, "item", None)
        if item is None or getattr(item, "role", None) != "assistant":
            return
        content = getattr(item, "text_content", None)
        if callable(content):
            content = content()
        if isinstance(content, str) and content.strip():
            _publish({"type": "agent_transcript", "text": content.strip()})

    @session.on("error")
    def _on_session_error(ev: Any) -> None:
        logger.error("[Parayu] AgentSession error: %s", ev)
