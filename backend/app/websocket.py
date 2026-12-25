"""FastAPI WebSocket lifecycle & bidirectional audio/transcript forwarding."""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from app.stt import SarvamConfig, SarvamRealtimeClient

logger = logging.getLogger(__name__)


async def _safe_send_json(client_ws: WebSocket, payload: dict) -> None:
    try:
        await client_ws.send_json(payload)
    except (RuntimeError, WebSocketDisconnect):
        pass


async def handle_stt_websocket(client_ws: WebSocket) -> None:
    """Bridge one browser WebSocket session to one Sarvam Realtime STT session."""
    await client_ws.accept()

    try:
        config = SarvamConfig.from_env()
    except ValueError as exc:
        await _safe_send_json(
            client_ws,
            {"type": "error", "code": "config_error", "message": str(exc), "is_fatal": True},
        )
        await client_ws.close(code=1011, reason="Server STT configuration error")
        return

    sarvam = SarvamRealtimeClient(config)

    try:
        await sarvam.connect()
    except InvalidStatus as exc:
        status_code = getattr(exc.response, "status_code", "unknown")
        logger.warning("Sarvam WebSocket handshake rejected with HTTP %s", status_code)
        await _safe_send_json(
            client_ws,
            {
                "type": "error",
                "code": "sarvam_auth_error",
                "message": f"Sarvam API rejected the connection (HTTP {status_code}). Check your SARVAM_API_KEY.",
                "is_fatal": True,
            },
        )
        await client_ws.close(code=1011, reason="Sarvam authentication failed")
        return
    except (OSError, WebSocketException) as exc:
        logger.warning("Failed to connect to Sarvam Realtime STT: %s", exc)
        await _safe_send_json(
            client_ws,
            {
                "type": "error",
                "code": "sarvam_connection_error",
                "message": "Could not connect to Sarvam Realtime STT service.",
                "is_fatal": True,
            },
        )
        await client_ws.close(code=1011, reason="Sarvam connection failed")
        return

    await _safe_send_json(
        client_ws,
        {
            "type": "status",
            "state": "connected",
            "model": config.model,
            "language_code": config.language_code,
            "sample_rate": config.sample_rate,
        },
    )

    async def forward_client_to_sarvam() -> None:
        while True:
            message = await client_ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            audio_bytes = message.get("bytes")
            if audio_bytes is not None:
                await sarvam.send_audio(audio_bytes)
                continue

            text_data = message.get("text")
            if text_data:
                try:
                    control = json.loads(text_data)
                except json.JSONDecodeError:
                    continue
                if isinstance(control, dict) and control.get("event") == "flush":
                    await sarvam.send_flush()

    async def forward_sarvam_to_client() -> None:
        async for event in sarvam.receive_events():
            if event["type"] == "ignored":
                continue
            await _safe_send_json(client_ws, event)
            if event["type"] == "error" and event.get("is_fatal"):
                break

    client_task = asyncio.create_task(forward_client_to_sarvam())
    sarvam_task = asyncio.create_task(forward_sarvam_to_client())

    try:
        done, pending = await asyncio.wait(
            {client_task, sarvam_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

        for task in done:
            exc = task.exception()
            if exc is None or isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                continue
            if isinstance(exc, ConnectionClosed):
                logger.info("Sarvam WebSocket closed: code=%s reason=%s", exc.code, exc.reason)
                await _safe_send_json(
                    client_ws,
                    {
                        "type": "error",
                        "code": "sarvam_disconnected",
                        "message": f"Sarvam connection closed (code {exc.code}).",
                        "is_fatal": True,
                    },
                )
            else:
                logger.exception("Unexpected error during STT streaming", exc_info=exc)
                await _safe_send_json(
                    client_ws,
                    {
                        "type": "error",
                        "code": "stream_error",
                        "message": "An unexpected error occurred during transcription.",
                        "is_fatal": True,
                    },
                )
    finally:
        await sarvam.close()
        try:
            await client_ws.close()
        except (RuntimeError, WebSocketDisconnect):
            pass
