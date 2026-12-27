"""Provider-independent LLM interface for the voice agent.

Currently routes requests to Gemini (`app.providers.gemini`).
To switch or add another provider later, swap or branch the provider import
here without changing websocket or frontend code.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from app.providers import gemini

DEFAULT_SYSTEM_PROMPT = (
    "You are Adam, a helpful, concise AI voice assistant. "
    "Answer clearly in plain conversational sentences suitable for reading aloud. "
    "Keep responses short (1 to 3 sentences) unless the user asks for more detail."
)


async def stream_llm_response(
    messages: list[dict[str, str]],
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> AsyncIterator[str]:
    """Stream assistant text chunks for the given conversation messages.

    Expected message shape:
      [{"role": "user" | "assistant", "content": "..."}]

    Explicitly closes the underlying provider stream on exit or cancellation so
    resources are released immediately rather than waiting for garbage collection.
    """
    stream = gemini.stream_response(messages, system_prompt=system_prompt)
    try:
        async for chunk in stream:
            yield chunk
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()
