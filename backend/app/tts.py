"""Provider-independent Text-to-Speech (TTS) interface and sentence buffering.

Currently routes requests to ElevenLabs (`app.providers.elevenlabs`).
To switch or add another TTS provider later, swap or branch the provider
import here without changing the rest of the application.

Standalone test:
  python -m app.tts "Hello from the voice agent."
"""

from __future__ import annotations

import asyncio
import re
import sys
from collections.abc import AsyncIterator
from pathlib import Path

from dotenv import load_dotenv

from app.providers import elevenlabs

# Matches sentence-ending punctuation followed by whitespace (or newline).
_SENTENCE_BOUNDARY_RE = re.compile(r"([.!?]+|\n)\s+")
_MIN_SENTENCE_CHARS = 12


class SentenceBuffer:
    """Collects streamed LLM tokens and emits complete sentences for TTS.

    Prevents sending tiny individual tokens (poor prosody, excessive API calls)
    while still starting speech well before the full LLM response finishes.
    """

    def __init__(self, min_chars: int = _MIN_SENTENCE_CHARS) -> None:
        self._buffer = ""
        self._min_chars = min_chars

    def push(self, token_chunk: str) -> list[str]:
        if not token_chunk:
            return []

        self._buffer += token_chunk
        ready: list[str] = []

        while True:
            match = _SENTENCE_BOUNDARY_RE.search(self._buffer)
            if not match:
                break

            candidate = self._buffer[: match.end()].strip()
            if len(candidate) < self._min_chars:
                # Keep short fragments (e.g., "Dr. ", "Hi! ") attached to the next clause.
                next_match = _SENTENCE_BOUNDARY_RE.search(self._buffer, match.end())
                if not next_match:
                    break
                candidate = self._buffer[: next_match.end()].strip()
                self._buffer = self._buffer[next_match.end() :]
            else:
                self._buffer = self._buffer[match.end() :]

            if candidate:
                ready.append(candidate)

        return ready

    def flush(self) -> str | None:
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining or None


async def synthesize_speech(text: str) -> bytes:
    """Generate complete speech audio bytes (MP3) from plain text."""
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Text for TTS cannot be empty.")

    return await elevenlabs.synthesize_speech(cleaned_text)


async def stream_tts_audio(text: str) -> AsyncIterator[bytes]:
    """Stream MP3 audio byte chunks for a single text segment.

    Explicitly closes the underlying provider stream on exit or cancellation.
    """
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Text for TTS cannot be empty.")

    stream = elevenlabs.stream_speech(cleaned_text)
    try:
        async for chunk in stream:
            yield chunk
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            await aclose()


def _main() -> None:
    load_dotenv()
    text = " ".join(sys.argv[1:]).strip()
    if not text:
        print('Usage: python -m app.tts "Text to speak"', file=sys.stderr)
        sys.exit(1)

    audio_bytes = asyncio.run(synthesize_speech(text))
    output_path = Path("tts_output.mp3")
    output_path.write_bytes(audio_bytes)
    print(f"Saved {len(audio_bytes)} bytes to {output_path.resolve()}")


if __name__ == "__main__":
    _main()
