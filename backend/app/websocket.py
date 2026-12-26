"""FastAPI WebSocket lifecycle, bidirectional STT forwarding, and LLM + TTS streaming."""

from __future__ import annotations

import asyncio
import base64
import json
import logging

from fastapi import WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from app.llm import stream_llm_response
from app.stt import SarvamConfig, SarvamRealtimeClient
from app.tts import SentenceBuffer, stream_tts_audio

logger = logging.getLogger(__name__)


async def _safe_send_json(client_ws: WebSocket, payload: dict) -> None:
    try:
        await client_ws.send_json(payload)
    except (RuntimeError, WebSocketDisconnect):
        pass


async def handle_stt_websocket(client_ws: WebSocket) -> None:
    """Bridge one browser WebSocket session to Sarvam STT, streaming LLM, and streaming TTS."""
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
    active_llm_task: asyncio.Task | None = None
    active_tts_task: asyncio.Task | None = None
    last_final_key: tuple | None = None
    active_turn_id = 0
    turn_counter = 0
    voice_enabled = True

    def is_turn_active(turn_id: int) -> bool:
        return turn_id == active_turn_id

    async def cancel_tts_task() -> None:
        nonlocal active_tts_task
        task = active_tts_task
        active_tts_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def cancel_active_turn(notify: bool = True) -> None:
        nonlocal active_llm_task, active_turn_id
        had_turn = (
            (active_llm_task is not None and not active_llm_task.done())
            or (active_tts_task is not None and not active_tts_task.done())
        )
        cancelled_id = active_turn_id
        # Advance active_turn_id immediately so in-flight chunks are dropped at once.
        active_turn_id += 1

        llm_task = active_llm_task
        active_llm_task = None
        await cancel_tts_task()
        if llm_task is not None and not llm_task.done():
            llm_task.cancel()
            await asyncio.gather(llm_task, return_exceptions=True)

        if notify and had_turn and cancelled_id > 0:
            await _safe_send_json(
                client_ws,
                {"type": "assistant.cancelled", "id": cancelled_id},
            )

    async def run_tts_consumer(turn_id: int, sentence_queue: asyncio.Queue[str | None]) -> None:
        """Synthesize queued sentences in strict order and stream audio chunks to client."""
        started = False
        segment_index = 0
        try:
            while True:
                sentence = await sentence_queue.get()
                if sentence is None:
                    break
                if not is_turn_active(turn_id):
                    return

                if not started:
                    started = True
                    await _safe_send_json(
                        client_ws,
                        {"type": "assistant.audio.start", "id": turn_id},
                    )

                seq = 0
                async for audio_chunk in stream_tts_audio(sentence):
                    if not is_turn_active(turn_id):
                        return
                    await _safe_send_json(
                        client_ws,
                        {
                            "type": "assistant.audio.chunk",
                            "id": turn_id,
                            "segment": segment_index,
                            "seq": seq,
                            "audio": base64.b64encode(audio_chunk).decode("ascii"),
                        },
                    )
                    seq += 1

                if not is_turn_active(turn_id):
                    return
                await _safe_send_json(
                    client_ws,
                    {
                        "type": "assistant.audio.segment_end",
                        "id": turn_id,
                        "segment": segment_index,
                    },
                )
                segment_index += 1

            if started and is_turn_active(turn_id):
                await _safe_send_json(
                    client_ws,
                    {"type": "assistant.audio.final", "id": turn_id},
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("TTS streaming error on turn %s: %s", turn_id, exc)
            if is_turn_active(turn_id):
                await _safe_send_json(
                    client_ws,
                    {
                        "type": "assistant.audio.error",
                        "id": turn_id,
                        "message": str(exc) or "Failed to generate speech audio.",
                    },
                )

    async def run_assistant_turn(
        turn_id: int,
        user_text: str,
        messages_snapshot: list[dict[str, str]],
        speak_this_turn: bool,
    ) -> None:
        """Stream LLM text and concurrently synthesize complete sentences via ElevenLabs."""
        nonlocal active_tts_task
        if not is_turn_active(turn_id):
            return

        await _safe_send_json(
            client_ws,
            {"type": "assistant.start", "id": turn_id, "voice_enabled": speak_this_turn},
        )

        sentence_buffer = SentenceBuffer()
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()

        if speak_this_turn:
            active_tts_task = asyncio.create_task(run_tts_consumer(turn_id, sentence_queue))

        chunks: list[str] = []
        tts_closed = False
        try:
            async for chunk in stream_llm_response(messages_snapshot):
                if not is_turn_active(turn_id):
                    return
                chunks.append(chunk)
                await _safe_send_json(
                    client_ws,
                    {"type": "assistant.chunk", "id": turn_id, "text": chunk},
                )

                if speak_this_turn and active_tts_task is not None and not active_tts_task.done():
                    for sentence in sentence_buffer.push(chunk):
                        await sentence_queue.put(sentence)

            if not is_turn_active(turn_id):
                return

            if speak_this_turn and active_tts_task is not None and not active_tts_task.done():
                tail = sentence_buffer.flush()
                if tail:
                    await sentence_queue.put(tail)
                await sentence_queue.put(None)
                tts_closed = True

            full_text = "".join(chunks).strip()
            if full_text and is_turn_active(turn_id):
                # Commit user + assistant turns atomically so cancelled turns never pollute history.
                history.append({"role": "user", "content": user_text})
                history.append({"role": "assistant", "content": full_text})

            if is_turn_active(turn_id):
                await _safe_send_json(
                    client_ws,
                    {"type": "assistant.final", "id": turn_id, "text": full_text},
                )

            if tts_closed and active_tts_task is not None:
                await asyncio.gather(active_tts_task, return_exceptions=True)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("LLM generation error on turn %s: %s", turn_id, exc)
            await cancel_tts_task()
            if is_turn_active(turn_id):
                await _safe_send_json(
                    client_ws,
                    {
                        "type": "assistant.error",
                        "id": turn_id,
                        "message": str(exc) or "Failed to generate assistant response.",
                    },
                )
        finally:
            if not tts_closed and active_tts_task is not None and not active_tts_task.done():
                await cancel_tts_task()

    async def forward_client_to_sarvam() -> None:
        nonlocal last_final_key, voice_enabled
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

                event_name = control.get("event")
                if event_name == "flush":
                    await sarvam.send_flush()
                elif event_name == "clear_history":
                    await cancel_active_turn(notify=True)
                    history.clear()
                    last_final_key = None
                elif event_name == "interrupt":
                    await cancel_active_turn(notify=True)
                elif event_name == "set_voice_enabled":
                    voice_enabled = bool(control.get("enabled", True))
                    if not voice_enabled:
                        await cancel_tts_task()

    async def forward_sarvam_to_client() -> None:
        nonlocal active_llm_task, active_turn_id, last_final_key, turn_counter
        async for event in sarvam.receive_events():
            if event["type"] == "ignored":
                continue

            # Barge-in: interrupt active assistant speech/generation when user starts speaking.
            if event["type"] == "transcript.partial":
                partial = (event.get("text") or "").strip()
                if len(partial) >= 2 and (
                    (active_llm_task is not None and not active_llm_task.done())
                    or (active_tts_task is not None and not active_tts_task.done())
                ):
                    await cancel_active_turn(notify=True)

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

                await cancel_active_turn(notify=True)
                turn_counter += 1
                active_turn_id = turn_counter
                snapshot = [*history, {"role": "user", "content": text}]
                active_llm_task = asyncio.create_task(
                    run_assistant_turn(active_turn_id, text, snapshot, voice_enabled)
                )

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
        await cancel_active_turn(notify=False)
        await sarvam.close()
        try:
            await client_ws.close()
        except (RuntimeError, WebSocketDisconnect):
            pass
