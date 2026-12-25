"""Sarvam AI Realtime Speech-to-Text integration (saaras:v4).

Official docs:
https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/realtime-streaming
"""

from __future__ import annotations

import json
import os
import ssl
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import certifi
import websockets
from websockets.exceptions import WebSocketException

SARVAM_REALTIME_WS_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"
VALID_SAMPLE_RATES = {8000, 16000}


@dataclass(frozen=True)
class SarvamConfig:
    api_key: str
    model: str = "saaras:v4"
    language_code: str = "auto"
    stream_type: str = "balanced"
    sample_rate: int = 16000
    encoding: str = "linear16"

    @classmethod
    def from_env(cls) -> "SarvamConfig":
        api_key = os.getenv("SARVAM_API_KEY", "").strip()
        if not api_key:
            raise ValueError("SARVAM_API_KEY is missing. Set it in backend/.env.")

        sample_rate_raw = os.getenv("SARVAM_SAMPLE_RATE", "16000").strip()
        try:
            sample_rate = int(sample_rate_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid SARVAM_SAMPLE_RATE: {sample_rate_raw}") from exc

        if sample_rate not in VALID_SAMPLE_RATES:
            raise ValueError(
                f"Unsupported SARVAM_SAMPLE_RATE={sample_rate}. Must be one of {sorted(VALID_SAMPLE_RATES)}."
            )

        return cls(
            api_key=api_key,
            model=os.getenv("SARVAM_MODEL", "saaras:v4").strip() or "saaras:v4",
            language_code=os.getenv("SARVAM_LANGUAGE_CODE", "auto").strip() or "auto",
            stream_type=os.getenv("SARVAM_STREAM_TYPE", "balanced").strip() or "balanced",
            sample_rate=sample_rate,
            encoding="linear16",
        )


def build_sarvam_ws_url(config: SarvamConfig) -> str:
    """Build the Sarvam Realtime STT WebSocket URL with documented query parameters."""
    params = {
        "language_code": config.language_code,
        "model": config.model,
        "stream_type": config.stream_type,
        "sample_rate": str(config.sample_rate),
        "encoding": config.encoding,
    }
    return f"{SARVAM_REALTIME_WS_URL}?{urlencode(params)}"


def parse_sarvam_event(raw_message: str | bytes) -> dict[str, Any]:
    """Parse a raw Sarvam WebSocket message into a normalized frontend event dict.

    Returned shapes:
      - {"type": "session.begin", "session_id": ..., "raw": ...}
      - {"type": "transcript.partial", "text": ..., "language_code": ...}
      - {"type": "transcript.final", "text": ..., "language_code": ..., "start_s": ..., "end_s": ...}
      - {"type": "error", "code": ..., "message": ..., "is_fatal": bool}
      - {"type": "ignored", "event": ...}  (for unexpected / non-transcript events)
    """
    if isinstance(raw_message, bytes):
        raw_message = raw_message.decode("utf-8", errors="replace")

    try:
        payload = json.loads(raw_message)
    except json.JSONDecodeError:
        return {
            "type": "error",
            "code": "invalid_json",
            "message": "Received non-JSON message from Sarvam STT.",
            "is_fatal": False,
        }

    if not isinstance(payload, dict):
        return {
            "type": "error",
            "code": "invalid_payload",
            "message": "Received unexpected payload shape from Sarvam STT.",
            "is_fatal": False,
        }

    event_name = payload.get("event") or payload.get("type")

    if event_name == "session.begin":
        return {
            "type": "session.begin",
            "session_id": payload.get("session_id"),
            "language_code": payload.get("language_code"),
        }

    if event_name == "transcript.partial":
        text = str(payload.get("text") or "").strip()
        if not text:
            return {"type": "ignored", "event": event_name}
        return {
            "type": "transcript.partial",
            "text": text,
            "language_code": payload.get("language_code"),
        }

    if event_name == "transcript.final":
        text = str(payload.get("text") or "").strip()
        if not text:
            return {"type": "ignored", "event": event_name}
        return {
            "type": "transcript.final",
            "text": text,
            "language_code": payload.get("language_code"),
            "start_s": payload.get("start_s"),
            "end_s": payload.get("end_s"),
        }

    if event_name == "error":
        return {
            "type": "error",
            "code": str(payload.get("code") or "sarvam_error"),
            "message": str(payload.get("message") or "Sarvam STT returned an error."),
            "is_fatal": bool(payload.get("is_fatal", False)),
        }

    return {"type": "ignored", "event": str(event_name or "unknown")}


class SarvamRealtimeClient:
    """Thin async WebSocket client wrapping one Sarvam Realtime STT session."""

    def __init__(self, config: SarvamConfig) -> None:
        self.config = config
        self._ws = None

    async def connect(self) -> None:
        if self._ws is not None:
            return
        url = build_sarvam_ws_url(self.config)
        headers = {"Api-Subscription-Key": self.config.api_key}
        ssl_context = ssl.create_default_context(cafile=certifi.where())
        self._ws = await websockets.connect(
            url,
            additional_headers=headers,
            ssl=ssl_context,
            ping_interval=20,
            ping_timeout=20,
            max_size=2 * 1024 * 1024,
        )

    async def send_audio(self, pcm_bytes: bytes) -> None:
        if self._ws is None or not pcm_bytes:
            return
        # Raw binary frames avoid base64 overhead (~33% smaller).
        await self._ws.send(pcm_bytes)

    async def send_flush(self) -> None:
        if self._ws is None:
            return
        await self._ws.send(json.dumps({"event": "flush"}))

    async def receive_events(self):
        """Yield parsed event dicts from Sarvam until the stream closes."""
        if self._ws is None:
            return
        async for raw_message in self._ws:
            yield parse_sarvam_event(raw_message)

    async def close(self) -> None:
        if self._ws is not None:
            ws = self._ws
            self._ws = None
            try:
                await ws.close()
            except WebSocketException:
                pass
