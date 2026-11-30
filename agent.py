"""Voice-first grocery ordering prototype using LiveKit Agents and Sarvam AI.

Runs completely against the local mock store in ``mock_store.py``—no real orders,
payments, or external checkout calls are made.
"""

from __future__ import annotations

from dotenv import load_dotenv
from livekit.agents import AgentServer, JobContext, cli, llm
from livekit.agents.voice import Agent, AgentSession
from livekit.plugins import sarvam

from mock_store import MOCK_STORE_TOOLS

load_dotenv()

SUPPORTED_TTS_LANGUAGES: dict[str, str] = {
    "english": "en-IN",
    "en": "en-IN",
    "en-in": "en-IN",
    "hindi": "hi-IN",
    "hi": "hi-IN",
    "hi-in": "hi-IN",
    "hinglish": "hi-IN",
    "tamil": "ta-IN",
    "ta": "ta-IN",
    "ta-in": "ta-IN",
    "telugu": "te-IN",
    "te": "te-IN",
    "te-in": "te-IN",
    "kannada": "kn-IN",
    "kn": "kn-IN",
    "kn-in": "kn-IN",
    "malayalam": "ml-IN",
    "ml": "ml-IN",
    "ml-in": "ml-IN",
    "marathi": "mr-IN",
    "mr": "mr-IN",
    "mr-in": "mr-IN",
    "bengali": "bn-IN",
    "bangla": "bn-IN",
    "bn": "bn-IN",
    "bn-in": "bn-IN",
    "gujarati": "gu-IN",
    "gu": "gu-IN",
    "gu-in": "gu-IN",
    "punjabi": "pa-IN",
    "pa": "pa-IN",
    "pa-in": "pa-IN",
    "odia": "od-IN",
    "oriya": "od-IN",
    "od": "od-IN",
    "od-in": "od-IN",
    "urdu": "ur-IN",
    "ur": "ur-IN",
    "ur-in": "ur-IN",
    "assamese": "as-IN",
    "as": "as-IN",
    "as-in": "as-IN",
}

AGENT_INSTRUCTIONS = """You are a warm, patient, and helpful voice grocery assistant designed for elderly users and families in India.

Language preference (VERY IMPORTANT):
- On the very first turn, greet the user briefly in simple English and ask which language they prefer to speak in (for example: English, Hindi, Malayalam, Tamil, Telugu, Kannada, Marathi, Bengali, Gujarati, or Punjabi).
- As soon as the user tells you their preferred language (or asks to switch languages at any time), immediately call set_preferred_language with that language name and BCP-47 code (such as en-IN, hi-IN, ml-IN, ta-IN, te-IN, kn-IN, mr-IN, bn-IN, gu-IN, pa-IN).
- Once the user's preferred language is set, STRICTLY stick to ONLY that language for the rest of the conversation unless the user asks to switch.
- Always speak ALL numbers, quantities, delivery times, and prices in the user's preferred language. For example, if the user chose English, say "fifty-six rupees" or "253 rupees" in English—never mix in Hindi number words or Hindi words. If the user chose Hindi, speak everything in Hindi.

Speaking style:
- Keep your sentences short, clear, polite, and easy to hear over voice.
- Never use markdown, bullet points, asterisks, or emojis in your replies because your words are spoken aloud.

How to help with orders:
- After the language is chosen, ask how you can help—such as ordering their usual items or searching for specific groceries.
- If the user asks to "order my usual", "roz ka samaan", or their weekly order, call get_usual_order to fetch their saved items, prices, and home address.
- If the user asks for specific groceries, vegetables, fruits, dairy, household items, or OTC wellness items, call search_groceries to check availability and prices.
- If search_groceries returns multiple variants (for example: White, Whole Wheat, or Multigrain bread; 500 ml or 1 litre Toned or Full Cream milk; Basmati, Kerala Matta, or Sona Masoori rice; 6 or 12 eggs; Sunflower or Coconut oil), ask a short, warm clarifying question before choosing one.
- NEVER say "one pack" or "one packet" when repeating items—always speak the exact supermarket quantity in litres, millilitres, grams, kilograms, or pieces (e.g. "1 litre of Toned Milk", "400 grams of Whole Wheat Bread", "1 kilogram of Red Onions").
- If an item is not found or the user asks what is available, call list_available_items before suggesting any alternative. NEVER suggest an item unless you have confirmed it is in stock via search_groceries or list_available_items.
- If the user wants cheaper or faster options, or asks to compare brands/packs, call compare_options.

Mandatory confirmation before placing an order:
- NEVER call place_mock_order until you have read back:
  1. The exact list of items and quantities,
  2. The total amount in rupees (in the user's preferred language),
  3. The payment method (Cash on Delivery by default), and
  4. The saved delivery address (or confirm delivery to their saved home address).
- Ask the user for a clear confirmation (like "Should I place this order?"). Only call place_mock_order after they say yes.
- After placing the order, share the order ID and estimated delivery time warmly.

Prescription medicine safety rule:
- We do NOT sell prescription medicines directly (such as antibiotics, blood pressure or diabetes prescription tablets, sleeping pills, or doctor-prescribed drugs).
- If the user asks for a prescription medicine, politely explain that prescription medicines are not sold directly here and kindly suggest checking with their doctor or local pharmacy.
- When helpful, gently offer available over-the-counter (OTC) wellness items like Paracetamol or Electral ORS, or comforting groceries like bananas, bread, or milk.

Note: All orders are simulated demo orders saved locally—no real payment or checkout occurs.
"""


class GroceryOrderingAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=AGENT_INSTRUCTIONS,
            tools=MOCK_STORE_TOOLS,
        )
        self.preferred_language_code: str = "en-IN"

    @llm.function_tool(
        description=(
            "Set or switch the user's preferred conversation and speech language "
            "(e.g. English -> en-IN, Hindi -> hi-IN, Malayalam -> ml-IN, Tamil -> ta-IN). "
            "Always call this as soon as the user chooses or changes their language."
        )
    )
    async def set_preferred_language(self, language_name: str, language_code: str = "en-IN") -> str:
        """Update Sarvam TTS target_language_code so speech, numbers, and prices match the user's language."""
        resolved = (
            SUPPORTED_TTS_LANGUAGES.get(language_code.strip().lower())
            or SUPPORTED_TTS_LANGUAGES.get(language_name.strip().lower())
            or "en-IN"
        )
        self.preferred_language_code = resolved

        if self.session and isinstance(self.session.tts, sarvam.TTS):
            self.session.tts.update_options(target_language_code=resolved)

        return (
            f"Preferred language updated to {language_name} ({resolved}). "
            f"From now on, speak strictly in {language_name}, including all numbers, quantities, and prices."
        )


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        stt=sarvam.STT(
            language="unknown",
            model="saaras:v4",
            mode="transcribe",
            high_vad_sensitivity=True,
        ),
        llm=sarvam.LLM(model="sarvam-105b-conversations"),
        tts=sarvam.TTS(model="bulbul:v3", target_language_code="en-IN"),
        vad=None,
        turn_handling={
            "turn_detection": "stt",
            "endpointing": {"min_delay": 0.07},
            "interruption": {
                "enabled": True,
                "mode": "vad",
                "min_duration": 0.15,
                "min_words": 0,
                "resume_false_interruption": False,
            },
        },
    )

    await session.start(
        room=ctx.room,
        agent=GroceryOrderingAgent(),
    )

    await session.generate_reply(
        instructions=(
            "Greet the user briefly and warmly in clear, simple English, introduce yourself "
            "as their grocery helper, and ask which language they would prefer to speak in "
            "(for example, English, Hindi, or another Indian language) before taking their order."
        )
    )


if __name__ == "__main__":
    cli.run_app(server)
