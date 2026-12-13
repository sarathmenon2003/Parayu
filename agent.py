"""LiveKit worker entrypoint for Parayu, the voice-first grocery helper.

Run with ``python agent.py start`` (``start.py`` does this when keys are set). The voice
pipeline lives in ``agents/voice.py``; the two grocery agents in ``agents/mock_agent.py``
(``COMMERCE_PROVIDER=mock``, the default) and ``agents/instamart_agent.py``
(``COMMERCE_PROVIDER=instamart``, with automatic fallback to the mock store).
"""

from __future__ import annotations

import asyncio
import json
import logging

from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import AgentServer, JobContext, cli

import config
import mock_store
from agents.instamart_agent import InstamartGroceryAgent
from agents.mock_agent import GroceryOrderingAgent
from agents.prompts import (
    GREETING,
    build_greeting,
    describe_address,
    INSTAMART_AGENT_INSTRUCTIONS,
    IST_TZ,
    MOCK_AGENT_INSTRUCTIONS,
    build_ist_time_context as _build_ist_time_context,
)
from agents.voice import build_agent_session, build_room_options, wire_session_events
from integrations.swiggy.client import SwiggyInstamartMCPClient, redact_sensitive_text
from integrations.swiggy.exceptions import SwiggyMCPError
from integrations.swiggy.models import NormalizedAddress
from services.commerce import SwiggyInstamartProvider
from services.fallback_provider import FallbackCommerceProvider
from services.session_state import CommerceSessionState

load_dotenv()

logger = logging.getLogger(__name__)

__all__ = [
    "GREETING",
    "GroceryOrderingAgent",
    "InstamartGroceryAgent",
    "INSTAMART_AGENT_INSTRUCTIONS",
    "MOCK_AGENT_INSTRUCTIONS",
    "IST_TZ",
    "_build_ist_time_context",
    "opening_line",
    "pick_default_address",
]


def opening_line(agent: GroceryOrderingAgent | InstamartGroceryAgent) -> str:
    """Greeting that settles where the order goes before any shopping starts."""
    if isinstance(agent, InstamartGroceryAgent):
        state = agent.session_state
        if state.selected_address is not None:
            addr = state.selected_address
            return build_greeting(deliver_to=describe_address(addr.label, addr.area_summary))
        return build_greeting(
            choices=[describe_address(a.label, a.area_summary).removeprefix("your ") for a in state.available_addresses]
        )
    return build_greeting(deliver_to=describe_address("home", mock_store.USER_PROFILE.get("area")))


def pick_default_address(addresses: list[NormalizedAddress]) -> NormalizedAddress | None:
    """The address to use without asking: the only one saved, or the only one marked default."""
    if len(addresses) == 1:
        return addresses[0]
    defaults = [a for a in addresses if a.is_default]
    return defaults[0] if len(defaults) == 1 else None


async def _build_agent(ctx: JobContext) -> GroceryOrderingAgent | InstamartGroceryAgent:
    if config.get_commerce_provider_mode() != "instamart":
        return GroceryOrderingAgent(room=ctx.room)

    session_state = CommerceSessionState(provider_name="instamart")
    provider = SwiggyInstamartProvider(
        SwiggyInstamartMCPClient(allow_cart_mutations=config.is_instamart_write_enabled())
    )

    async def _shutdown_provider(_reason: str = "") -> None:
        await provider.close()

    ctx.add_shutdown_callback(_shutdown_provider)

    fallback = FallbackCommerceProvider(primary=provider)
    addresses = await fallback.initialize()
    if fallback.using_fallback:
        if config.is_instamart_fallback_enabled():
            logger.warning(
                "Swiggy Instamart unavailable (%s); using the local supermarket catalog for this call.",
                fallback.fallback_reason,
            )
            return GroceryOrderingAgent(room=ctx.room)
        session_state.auth_available = False
        session_state.provider_error = fallback.fallback_reason
        return InstamartGroceryAgent(provider=provider, session_state=session_state, room=ctx.room)

    session_state.set_available_addresses(addresses)
    default_address = pick_default_address(addresses)
    if default_address is not None:
        session_state.select_address(default_address.address_id, confirmed=True)
    try:
        session_state.update_provider_cart(
            await provider.get_cart(address_id=default_address.address_id if default_address else None)
        )
    except SwiggyMCPError as exc:
        logger.info("Initial get_cart skipped: %s", redact_sensitive_text(str(exc)))
    return InstamartGroceryAgent(provider=provider, session_state=session_state, room=ctx.room)


# Raise threshold above Windows dev/desktop CPU spikes so LiveKit Cloud keeps dispatching rooms.
server = AgentServer(load_threshold=0.95)


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    agent = await _build_agent(ctx)
    session = build_agent_session()
    wire_session_events(session, agent, ctx.room)

    @ctx.room.on("data_received")
    def _on_data_received(packet: rtc.DataPacket) -> None:
        if packet.topic != "ui_command":
            return
        try:
            cmd = json.loads(packet.data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            logger.warning("Ignoring malformed ui_command packet")
            return
        if isinstance(cmd, dict):
            asyncio.create_task(agent.handle_ui_command(cmd))

    await session.start(room=ctx.room, agent=agent, room_options=build_room_options())
    await agent.publish_cart()

    if isinstance(agent, InstamartGroceryAgent) and not agent.session_state.auth_available:
        await session.generate_reply(
            instructions=(
                "Greet the caller warmly as Parayu in one short sentence, and say that their Swiggy "
                "Instamart sign-in needs to be renewed on the computer before you can shop for them."
            )
        )
        return

    # A fixed greeting plays instantly, with no LLM round trip before the caller hears a voice.
    # It names the delivery address (or asks which one): stock and prices depend on it.
    session.say(opening_line(agent))


if __name__ == "__main__":
    cli.run_app(server)
