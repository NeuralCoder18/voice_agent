"""FastAPI WebSocket lifecycle & bidirectional audio/transcript forwarding."""

from __future__ import annotations

import asyncio
import json
import logging

from fastapi import WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from app.llm import stream_llm_response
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

    history: list[dict[str, str]] = []
    llm_task: asyncio.Task | None = None
    last_final_key: tuple | None = None
    turn_counter = 0

    async def cancel_llm_task() -> None:
        nonlocal llm_task
        if llm_task is not None and not llm_task.done():
            llm_task.cancel()
            await asyncio.gather(llm_task, return_exceptions=True)
        llm_task = None

    async def run_llm_turn(turn_id: int, messages_snapshot: list[dict[str, str]]) -> None:
        """Stream one assistant response turn over the existing WebSocket."""
        await _safe_send_json(client_ws, {"type": "assistant.start", "id": turn_id})
        chunks: list[str] = []
        try:
            async for chunk in stream_llm_response(messages_snapshot):
                chunks.append(chunk)
                await _safe_send_json(
                    client_ws,
                    {"type": "assistant.chunk", "id": turn_id, "text": chunk},
                )
            full_text = "".join(chunks).strip()
            if full_text:
                history.append({"role": "assistant", "content": full_text})
            await _safe_send_json(
                client_ws,
                {"type": "assistant.final", "id": turn_id, "text": full_text},
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("LLM generation error on turn %s: %s", turn_id, exc)
            await _safe_send_json(
                client_ws,
                {
                    "type": "assistant.error",
                    "id": turn_id,
                    "message": str(exc) or "Failed to generate assistant response.",
                },
            )

    async def forward_client_to_sarvam() -> None:
        nonlocal last_final_key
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
                if not isinstance(control, dict):
                    continue
                if control.get("event") == "flush":
                    await sarvam.send_flush()
                elif control.get("event") == "clear_history":
                    await cancel_llm_task()
                    history.clear()
                    last_final_key = None

    async def forward_sarvam_to_client() -> None:
        nonlocal llm_task, last_final_key, turn_counter
        async for event in sarvam.receive_events():
            if event["type"] == "ignored":
                continue
            await _safe_send_json(client_ws, event)
            if event["type"] == "error" and event.get("is_fatal"):
                break

            if event["type"] == "transcript.final":
                text = (event.get("text") or "").strip()
                if not text:
                    continue
                final_key = (text, event.get("start_s"), event.get("end_s"))
                if final_key == last_final_key:
                    continue
                last_final_key = final_key

                await cancel_llm_task()
                history.append({"role": "user", "content": text})
                turn_counter += 1
                llm_task = asyncio.create_task(run_llm_turn(turn_counter, list(history)))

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
        await cancel_llm_task()
        await sarvam.close()
        try:
            await client_ws.close()
        except (RuntimeError, WebSocketDisconnect):
            pass
