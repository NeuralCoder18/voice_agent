"""ElevenLabs Text-to-Speech (TTS) provider.

Reads configuration exclusively from environment variables:
  - ELEVENLABS_API_KEY  (required)
  - ELEVENLABS_VOICE_ID (required)
  - ELEVENLABS_MODEL_ID (required — never hardcoded in code)
"""

from __future__ import annotations

import os
import ssl
from collections.abc import AsyncIterator
from dataclasses import dataclass

import certifi
import httpx

ELEVENLABS_TTS_BASE_URL = "https://api.elevenlabs.io/v1/text-to-speech"
REQUEST_TIMEOUT_SECONDS = 30.0
STREAM_CHUNK_SIZE = 4096


@dataclass(frozen=True)
class ElevenLabsConfig:
    api_key: str
    voice_id: str
    model_id: str

    @classmethod
    def from_env(cls) -> "ElevenLabsConfig":
        api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if not api_key:
            raise ValueError("ELEVENLABS_API_KEY is missing. Set it in backend/.env.")

        voice_id = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
        if not voice_id:
            raise ValueError("ELEVENLABS_VOICE_ID is missing. Set it in backend/.env.")

        model_id = os.getenv("ELEVENLABS_MODEL_ID", "").strip()
        if not model_id:
            raise ValueError("ELEVENLABS_MODEL_ID is missing. Set it in backend/.env.")

        return cls(api_key=api_key, voice_id=voice_id, model_id=model_id)


def _build_request(config: ElevenLabsConfig, text: str, streaming: bool) -> tuple[str, dict, dict]:
    suffix = "/stream" if streaming else ""
    url = f"{ELEVENLABS_TTS_BASE_URL}/{config.voice_id}{suffix}"
    headers = {
        "xi-api-key": config.api_key,
        "Content-Type": "application/json",
        "Accept": "audio/mpeg",
    }
    payload = {
        "text": text,
        "model_id": config.model_id,
    }
    return url, headers, payload


async def synthesize_speech(text: str) -> bytes:
    """Convert text to complete MP3 audio bytes using ElevenLabs' REST API."""
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Text for TTS cannot be empty.")

    config = ElevenLabsConfig.from_env()
    url, headers, payload = _build_request(config, cleaned_text, streaming=False)

    try:
        async with httpx.AsyncClient(
            verify=ssl.create_default_context(cafile=certifi.where()),
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as client:
            response = await client.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Failed to reach ElevenLabs TTS API: {exc}") from exc

    if response.status_code >= 400:
        detail = response.text.strip()[:300] or "no error detail returned"
        raise RuntimeError(
            f"ElevenLabs TTS API error (HTTP {response.status_code}): {detail}"
        )

    audio_bytes = response.content
    if not audio_bytes:
        raise RuntimeError("ElevenLabs TTS API returned empty audio data.")

    return audio_bytes


async def stream_speech(text: str) -> AsyncIterator[bytes]:
    """Stream MP3 audio byte chunks progressively from ElevenLabs' /stream API."""
    cleaned_text = (text or "").strip()
    if not cleaned_text:
        raise ValueError("Text for TTS cannot be empty.")

    config = ElevenLabsConfig.from_env()
    url, headers, payload = _build_request(config, cleaned_text, streaming=True)

    try:
        async with httpx.AsyncClient(
            verify=ssl.create_default_context(cafile=certifi.where()),
            timeout=REQUEST_TIMEOUT_SECONDS,
        ) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code >= 400:
                    raw_error = await response.aread()
                    detail = raw_error.decode("utf-8", errors="replace").strip()[:300]
                    detail = detail or "no error detail returned"
                    raise RuntimeError(
                        f"ElevenLabs streaming TTS error (HTTP {response.status_code}): {detail}"
                    )

                yielded_any = False
                async for chunk in response.aiter_bytes(chunk_size=STREAM_CHUNK_SIZE):
                    if chunk:
                        yielded_any = True
                        yield chunk

                if not yielded_any:
                    raise RuntimeError("ElevenLabs streaming TTS returned empty audio data.")
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Failed to reach ElevenLabs streaming TTS API: {exc}") from exc
