"""Gemini LLM provider using the official google-genai SDK.

Reads configuration exclusively from environment variables:
  - GEMINI_API_KEY (required)
  - GEMINI_MODEL   (required — never hardcoded in code)
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from dataclasses import dataclass

from google import genai
from google.genai import types


@dataclass(frozen=True)
class GeminiConfig:
    api_key: str
    model: str

    @classmethod
    def from_env(cls) -> "GeminiConfig":
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is missing. Set it in backend/.env.")

        model = os.getenv("GEMINI_MODEL", "").strip()
        if not model:
            raise ValueError("GEMINI_MODEL is missing. Set it in backend/.env.")

        return cls(api_key=api_key, model=model)


def _to_gemini_contents(messages: list[dict[str, str]]) -> list[types.Content]:
    """Convert provider-independent messages ({role, content}) to Gemini Content objects."""
    contents: list[types.Content] = []
    for msg in messages:
        role = msg.get("role")
        text = (msg.get("content") or "").strip()
        if not text:
            continue
        gemini_role = "model" if role == "assistant" else "user"
        contents.append(
            types.Content(role=gemini_role, parts=[types.Part.from_text(text=text)])
        )
    return contents


async def stream_response(
    messages: list[dict[str, str]],
    system_prompt: str | None = None,
) -> AsyncIterator[str]:
    """Stream text chunks from Gemini and close the underlying stream on exit."""
    config = GeminiConfig.from_env()
    client = genai.Client(api_key=config.api_key)

    contents = _to_gemini_contents(messages)
    generate_config = types.GenerateContentConfig(
        system_instruction=system_prompt if system_prompt else None
    )

    stream = await client.aio.models.generate_content_stream(
        model=config.model,
        contents=contents,
        config=generate_config,
    )

    try:
        async for chunk in stream:
            text = getattr(chunk, "text", None)
            if text:
                yield text
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()
