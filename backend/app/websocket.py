"""FastAPI WebSocket lifecycle, bidirectional STT forwarding, interruption pipeline, and LLM + TTS streaming."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import json
import logging
import os
import time
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from websockets.exceptions import ConnectionClosed, InvalidStatus, WebSocketException

from app.aec import create_aec_processor
from app.dialogue_manager import RuleBasedDialogueManager
from app.interruption import CancellationToken, InterruptionController
from app.llm import stream_llm_response
from app.speech_detection import AcousticVADPipeline, create_speech_detector
from app.state_machine import ConversationState, ConversationStateMachine
from app.stt import SarvamConfig, SarvamRealtimeClient
from app.tts import SentenceBuffer, stream_tts_audio

logger = logging.getLogger(__name__)

DEFAULT_GREETING_MESSAGE = "Hey, I am Adam. How can I help you?"
MAX_EVALUATION_TURNS = 100


def _round_ms(start: float | None, end: float | None) -> float | None:
    """Return rounded elapsed milliseconds between two backend perf_counter timestamps."""
    if start is None or end is None:
        return None
    elapsed = (end - start) * 1000.0
    if elapsed < 0:
        return None
    return round(elapsed, 2)


def _parse_turn_id(raw_turn_id: Any) -> int | None:
    """Validate and parse a turn_id from client control messages."""
    if isinstance(raw_turn_id, bool) or raw_turn_id is None:
        return None
    if isinstance(raw_turn_id, int):
        return raw_turn_id if raw_turn_id > 0 else None
    if isinstance(raw_turn_id, str) and raw_turn_id.isdigit():
        parsed = int(raw_turn_id)
        return parsed if parsed > 0 else None
    return None


async def _safe_send_json(client_ws: WebSocket, payload: dict) -> None:
    try:
        await client_ws.send_json(payload)
    except (RuntimeError, WebSocketDisconnect):
        pass


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


async def handle_stt_websocket(client_ws: WebSocket) -> None:
    """Bridge one browser WebSocket session through AEC, SpeechDetector, InterruptionController, DialogueManager, STT, LLM, and TTS."""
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

    # Initialize modular interruption-handling pipeline (pVAD-ready abstraction).
    aec = create_aec_processor()
    speech_detector = create_speech_detector()
    dialogue_manager = RuleBasedDialogueManager()
    state_machine = ConversationStateMachine(ConversationState.IDLE)
    vad_gate_stt_audio = _env_bool("VAD_GATE_STT_AUDIO", default=False)

    await _safe_send_json(
        client_ws,
        {
            "type": "status",
            "state": "connected",
            "conversation_state": ConversationState.LISTENING.value,
            "model": config.model,
            "language_code": config.language_code,
            "sample_rate": config.sample_rate,
            "speech_detector": speech_detector.name,
        },
    )

    async def emit_state(new_state: ConversationState, *, reason: str, gen_id: int = 0) -> None:
        transition = state_machine.transition(new_state, reason=reason, generation_id=gen_id)
        if transition is not None:
            await _safe_send_json(
                client_ws,
                {
                    "type": "state.changed",
                    "previous": transition.previous.value,
                    "state": transition.current.value,
                    "reason": transition.reason,
                    "generation_id": transition.generation_id,
                },
            )

    state_machine.transition(ConversationState.LISTENING, reason="session_connected")

    history: list[dict[str, str]] = []
    turn_llm_tasks: dict[int, asyncio.Task] = {}
    turn_tts_tasks: dict[int, asyncio.Task] = {}
    last_final_key: tuple | None = None
    active_turn_id = 0
    turn_counter = 0
    gen_to_turn_id: dict[int, int] = {}
    voice_enabled = True
    greeting_sent = False
    pending_incomplete_text = ""
    vad_streaming_to_stt = False
    notify_on_cancel = True

    # Passive evaluation metrics state (all timestamps use backend time.perf_counter()).
    # Bounded to MAX_EVALUATION_TURNS recent turn records to prevent memory growth.
    turn_records: OrderedDict[int, dict[str, Any]] = OrderedDict()
    last_speech_end_at: float | None = None
    eval_total_interruptions = 0
    eval_cancelled_turns = 0
    eval_interrupted_turns = 0
    eval_stale_chunks_discarded = 0
    counted_cancelled_turn_ids: set[int] = set()
    counted_interrupted_turn_ids: set[int] = set()

    def _record_turn(turn_id: int, record: dict[str, Any]) -> None:
        turn_records[turn_id] = record
        turn_records.move_to_end(turn_id)
        while len(turn_records) > MAX_EVALUATION_TURNS:
            turn_records.popitem(last=False)

    def _remember_turn_id(target_set: set[int], turn_id: int) -> bool:
        if turn_id <= 0 or turn_id in target_set:
            return False
        if len(target_set) > MAX_EVALUATION_TURNS * 5:
            target_set.clear()
        target_set.add(turn_id)
        return True

    def is_turn_active(turn_id: int, token: CancellationToken) -> bool:
        return (
            turn_id == active_turn_id
            and not token.is_cancelled
            and interruption_controller.is_generation_active(token.generation_id)
        )

    def has_running_tasks() -> bool:
        return any(not t.done() for t in turn_tts_tasks.values()) or any(
            not t.done() for t in turn_llm_tasks.values()
        )

    async def _cancel_task_map(task_map: dict[int, asyncio.Task], target_turn_id: int | None = None) -> None:
        to_cancel: list[asyncio.Task] = []
        if target_turn_id is None:
            for tid in list(task_map.keys()):
                task = task_map.pop(tid, None)
                if task is not None and not task.done():
                    to_cancel.append(task)
        else:
            task = task_map.pop(target_turn_id, None)
            if task is not None and not task.done():
                to_cancel.append(task)

        for task in to_cancel:
            task.cancel()
        if to_cancel:
            await asyncio.gather(*to_cancel, return_exceptions=True)

    async def on_cancel_tts(cancelled_gen_id: int, reason: str) -> None:
        cancelled_turn_id = gen_to_turn_id.get(cancelled_gen_id, active_turn_id)
        await _cancel_task_map(turn_tts_tasks)
        if notify_on_cancel and cancelled_turn_id > 0:
            await _safe_send_json(
                client_ws,
                {
                    "type": "interruption.triggered",
                    "id": cancelled_turn_id,
                    "generation_id": cancelled_gen_id,
                    "reason": reason,
                },
            )

    async def on_cancel_llm(cancelled_gen_id: int, reason: str) -> None:
        cancelled_turn_id = gen_to_turn_id.pop(cancelled_gen_id, active_turn_id)
        await _cancel_task_map(turn_llm_tasks)
        if notify_on_cancel and cancelled_turn_id > 0:
            await _safe_send_json(
                client_ws,
                {"type": "assistant.cancelled", "id": cancelled_turn_id, "reason": reason},
            )

    interruption_controller = InterruptionController(
        state_machine,
        on_cancel_tts=on_cancel_tts,
        on_cancel_llm=on_cancel_llm,
    )

    async def cancel_active_turn(
        *,
        notify: bool = True,
        reason: str = "interrupted",
        next_state: ConversationState = ConversationState.LISTENING,
    ) -> None:
        nonlocal notify_on_cancel, eval_total_interruptions, eval_cancelled_turns, eval_interrupted_turns
        prev_notify = notify_on_cancel
        notify_on_cancel = notify
        try:
            had_turn = has_running_tasks()
            prev_state = state_machine.state
            candidate_turn_id = gen_to_turn_id.get(
                interruption_controller.active_generation_id, active_turn_id
            )
            result = await interruption_controller.interrupt(
                reason=reason,
                next_state=next_state,
                only_if_active=True,
            )
            if result.interrupted:
                # Count once per interruption here so dual TTS/LLM cancel callbacks never double-count.
                eval_total_interruptions += 1
                if _remember_turn_id(counted_interrupted_turn_ids, candidate_turn_id):
                    eval_interrupted_turns += 1
                if _remember_turn_id(counted_cancelled_turn_ids, candidate_turn_id):
                    eval_cancelled_turns += 1

                if notify:
                    await _safe_send_json(
                        client_ws,
                        {
                            "type": "evaluation.interruption",
                            "turn_id": candidate_turn_id if candidate_turn_id > 0 else None,
                            "reason": reason,
                            "total_interruptions": eval_total_interruptions,
                            "cancelled_turns": eval_cancelled_turns,
                            "interrupted_turns": eval_interrupted_turns,
                            "stale_chunks_discarded": eval_stale_chunks_discarded,
                            "cancel_latency_ms": round(result.cancel_latency_ms, 2),
                        },
                    )

                if prev_state != state_machine.state:
                    await _safe_send_json(
                        client_ws,
                        {
                            "type": "state.changed",
                            "previous": prev_state.value,
                            "state": state_machine.state.value,
                            "reason": reason,
                            "generation_id": result.new_generation_id,
                        },
                    )
            elif had_turn:
                await _cancel_task_map(turn_tts_tasks)
                await _cancel_task_map(turn_llm_tasks)
        finally:
            notify_on_cancel = prev_notify

    async def run_tts_consumer(
        turn_id: int,
        token: CancellationToken,
        sentence_queue: asyncio.Queue[str | None],
        metrics: dict[str, float | int | None] | None = None,
    ) -> None:
        """Synthesize queued sentences in strict order and stream audio chunks to client."""
        nonlocal eval_stale_chunks_discarded
        started = False
        segment_index = 0
        last_chunk_at: float | None = None
        gap_ms_samples: list[float] = []
        try:
            while True:
                sentence = await sentence_queue.get()
                if sentence is None:
                    break
                if not is_turn_active(turn_id, token):
                    return

                if metrics is not None:
                    metrics["tts_chars"] = int(metrics.get("tts_chars") or 0) + len(sentence)
                    if metrics.get("tts_request_at") is None:
                        metrics["tts_request_at"] = time.perf_counter()

                if not started:
                    started = True
                    await emit_state(
                        ConversationState.ASSISTANT_SPEAKING,
                        reason="tts_audio_start",
                        gen_id=token.generation_id,
                    )
                    await _safe_send_json(
                        client_ws,
                        {"type": "assistant.audio.start", "id": turn_id},
                    )

                seq = 0
                async for audio_chunk in stream_tts_audio(sentence):
                    if not is_turn_active(turn_id, token):
                        eval_stale_chunks_discarded += 1
                        return
                    now = time.perf_counter()
                    if metrics is not None and metrics.get("tts_first_audio_at") is None:
                        metrics["tts_first_audio_at"] = now
                    if last_chunk_at is not None:
                        gap_ms_samples.append((now - last_chunk_at) * 1000.0)
                    last_chunk_at = now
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

                if not is_turn_active(turn_id, token):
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

            if metrics is not None and gap_ms_samples:
                metrics["avg_audio_gap_ms"] = round(sum(gap_ms_samples) / len(gap_ms_samples), 2)
                metrics["max_audio_gap_ms"] = round(max(gap_ms_samples), 2)

            if started and is_turn_active(turn_id, token):
                await _safe_send_json(
                    client_ws,
                    {"type": "assistant.audio.final", "id": turn_id},
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("TTS streaming error on turn %s: %s", turn_id, exc)
            if is_turn_active(turn_id, token):
                await _safe_send_json(
                    client_ws,
                    {
                        "type": "assistant.audio.error",
                        "id": turn_id,
                        "message": str(exc) or "Failed to generate speech audio.",
                    },
                )
        finally:
            turn_tts_tasks.pop(turn_id, None)

    async def run_assistant_turn(
        turn_id: int,
        token: CancellationToken,
        user_text: str,
        messages_snapshot: list[dict[str, str]],
        speak_this_turn: bool,
        speech_end_at: float | None = None,
        stt_finalization_ms: float | None = None,
    ) -> None:
        """Stream LLM text and concurrently synthesize complete sentences via ElevenLabs."""
        nonlocal eval_stale_chunks_discarded
        if not is_turn_active(turn_id, token):
            return

        await _safe_send_json(
            client_ws,
            {"type": "assistant.start", "id": turn_id, "voice_enabled": speak_this_turn},
        )

        # Eagerly flush the very first phrase so TTS begins speaking as soon as
        # the LLM starts generating, while later segments use full sentences.
        sentence_buffer = SentenceBuffer(eager_first_chunk=True)
        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        my_tts_task: asyncio.Task | None = None

        # All timestamps below use backend monotonic time.perf_counter().
        turn_started_at = time.perf_counter()
        turn_record: dict[str, Any] = {
            "turn_id": turn_id,
            "turn_started_at": turn_started_at,
            "speech_end_at": speech_end_at,
            "stt_finalization_ms": stt_finalization_ms,
            "playback_started_at": None,
            "browser_playback_start_ms": None,
            "speech_end_to_browser_playback_ms": None,
            "metrics_emitted": False,
        }
        _record_turn(turn_id, turn_record)

        metrics: dict[str, float | int | None] = {
            "llm_first_token_at": None,
            "first_segment_at": None,
            "tts_request_at": None,
            "tts_first_audio_at": None,
            "tts_chars": 0,
            "avg_audio_gap_ms": None,
            "max_audio_gap_ms": None,
        }

        if speak_this_turn:
            my_tts_task = asyncio.create_task(
                run_tts_consumer(turn_id, token, sentence_queue, metrics=metrics)
            )
            turn_tts_tasks[turn_id] = my_tts_task

        chunks: list[str] = []
        tts_closed = False
        try:
            async for chunk in stream_llm_response(messages_snapshot):
                if not is_turn_active(turn_id, token):
                    eval_stale_chunks_discarded += 1
                    return
                if metrics["llm_first_token_at"] is None:
                    metrics["llm_first_token_at"] = time.perf_counter()
                chunks.append(chunk)
                await _safe_send_json(
                    client_ws,
                    {"type": "assistant.chunk", "id": turn_id, "text": chunk},
                )

                if speak_this_turn and my_tts_task is not None and not my_tts_task.done():
                    for sentence in sentence_buffer.push(chunk):
                        if metrics["first_segment_at"] is None:
                            metrics["first_segment_at"] = time.perf_counter()
                        await sentence_queue.put(sentence)

            if not is_turn_active(turn_id, token):
                return

            if speak_this_turn and my_tts_task is not None and not my_tts_task.done():
                tail = sentence_buffer.flush()
                if tail:
                    if metrics["first_segment_at"] is None:
                        metrics["first_segment_at"] = time.perf_counter()
                    await sentence_queue.put(tail)
                await sentence_queue.put(None)
                tts_closed = True

            full_text = "".join(chunks).strip()
            if full_text and is_turn_active(turn_id, token):
                # Commit user + assistant turns atomically so cancelled turns never pollute history.
                history.append({"role": "user", "content": user_text})
                history.append({"role": "assistant", "content": full_text})

            if is_turn_active(turn_id, token):
                await _safe_send_json(
                    client_ws,
                    {"type": "assistant.final", "id": turn_id, "text": full_text},
                )

            if tts_closed and my_tts_task is not None:
                await asyncio.gather(my_tts_task, return_exceptions=True)

            if is_turn_active(turn_id, token):
                finished_at = time.perf_counter()
                llm_first_token_at = (
                    float(metrics["llm_first_token_at"])
                    if metrics["llm_first_token_at"] is not None
                    else None
                )
                first_segment_at = (
                    float(metrics["first_segment_at"])
                    if metrics["first_segment_at"] is not None
                    else None
                )
                tts_request_at = (
                    float(metrics["tts_request_at"])
                    if metrics["tts_request_at"] is not None
                    else None
                )
                tts_first_audio_at = (
                    float(metrics["tts_first_audio_at"])
                    if metrics["tts_first_audio_at"] is not None
                    else None
                )

                # Latency origins (all measured using backend time.perf_counter()):
                # - llm_ttft_ms: turn_started_at (LLM request start) -> first LLM token
                # - first_segment_ms: turn_started_at -> first generated text segment
                # - tts_handoff_ms: first_segment_at -> first text segment handed to TTS
                # - tts_first_audio_ms: tts_request_at -> first TTS audio chunk received
                # - ttfa_ms: turn_started_at -> first TTS audio chunk received
                # - speech_end_to_first_audio_ms: VAD speech_end -> first TTS audio chunk
                # - stt_finalization_ms: VAD speech_end -> receipt of STT final transcript
                # - browser_playback_start_ms: turn_started_at -> receipt of playback_started
                # - speech_end_to_browser_playback_ms: VAD speech_end -> receipt of playback_started
                # - total_ms: turn_started_at -> backend response + TTS consumer completion
                llm_ttft_ms = _round_ms(turn_started_at, llm_first_token_at)
                first_segment_ms = _round_ms(turn_started_at, first_segment_at)
                tts_handoff_ms = _round_ms(first_segment_at, tts_request_at)
                tts_first_audio_ms = _round_ms(tts_request_at, tts_first_audio_at)
                ttfa_ms = _round_ms(turn_started_at, tts_first_audio_at)
                speech_end_to_first_audio_ms = _round_ms(
                    turn_record.get("speech_end_at"), tts_first_audio_at
                )
                total_ms = _round_ms(turn_started_at, finished_at)
                input_chars = sum(len(m.get("content", "")) for m in messages_snapshot)
                output_chars = len(full_text)
                # Token counts are rough character-based estimates (not exact provider counts).
                est_input_tokens = max(1, round(input_chars / 4)) if input_chars else 0
                est_output_tokens = max(1, round(output_chars / 4)) if output_chars else 0

                metrics_payload = {
                    "type": "assistant.metrics",
                    "id": turn_id,
                    "llm_ttft_ms": llm_ttft_ms,
                    "first_segment_ms": first_segment_ms,
                    "tts_handoff_ms": tts_handoff_ms,
                    "tts_first_audio_ms": tts_first_audio_ms,
                    "ttfa_ms": ttfa_ms,
                    "speech_end_to_first_audio_ms": speech_end_to_first_audio_ms,
                    "stt_finalization_ms": turn_record.get("stt_finalization_ms"),
                    "browser_playback_start_ms": turn_record.get("browser_playback_start_ms"),
                    "speech_end_to_browser_playback_ms": turn_record.get(
                        "speech_end_to_browser_playback_ms"
                    ),
                    "total_ms": total_ms,
                    "avg_audio_gap_ms": metrics["avg_audio_gap_ms"],
                    "max_audio_gap_ms": metrics["max_audio_gap_ms"],
                    "input_chars": input_chars,
                    "output_chars": output_chars,
                    "tts_chars": int(metrics["tts_chars"] or 0),
                    "est_input_tokens": est_input_tokens,
                    "est_output_tokens": est_output_tokens,
                }
                turn_record["metrics_emitted"] = True
                logger.info("Turn %s streaming metrics: %s", turn_id, metrics_payload)
                await _safe_send_json(client_ws, metrics_payload)
                await emit_state(
                    ConversationState.LISTENING,
                    reason="assistant_turn_complete",
                    gen_id=token.generation_id,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("LLM generation error on turn %s: %s", turn_id, exc)
            await _cancel_task_map(turn_tts_tasks, target_turn_id=turn_id)
            if is_turn_active(turn_id, token):
                await _safe_send_json(
                    client_ws,
                    {
                        "type": "assistant.error",
                        "id": turn_id,
                        "message": str(exc) or "Failed to generate assistant response.",
                    },
                )
                await emit_state(
                    ConversationState.LISTENING,
                    reason="assistant_turn_error",
                    gen_id=token.generation_id,
                )
        finally:
            turn_llm_tasks.pop(turn_id, None)
            if not tts_closed and my_tts_task is not None and not my_tts_task.done():
                await _cancel_task_map(turn_tts_tasks, target_turn_id=turn_id)
            gen_to_turn_id.pop(token.generation_id, None)

    async def run_greeting_turn(
        turn_id: int,
        token: CancellationToken,
        greeting_text: str,
        speak_this_turn: bool,
    ) -> None:
        """Emit and optionally speak the initial formal greeting without invoking the LLM."""
        if not is_turn_active(turn_id, token):
            return

        await _safe_send_json(
            client_ws,
            {"type": "assistant.start", "id": turn_id, "voice_enabled": speak_this_turn},
        )

        sentence_queue: asyncio.Queue[str | None] = asyncio.Queue()
        my_tts_task: asyncio.Task | None = None
        if speak_this_turn:
            my_tts_task = asyncio.create_task(run_tts_consumer(turn_id, token, sentence_queue))
            turn_tts_tasks[turn_id] = my_tts_task
            await sentence_queue.put(greeting_text)
            await sentence_queue.put(None)

        try:
            if not is_turn_active(turn_id, token):
                return
            await _safe_send_json(
                client_ws,
                {"type": "assistant.chunk", "id": turn_id, "text": greeting_text},
            )
            history.append({"role": "assistant", "content": greeting_text})
            await _safe_send_json(
                client_ws,
                {"type": "assistant.final", "id": turn_id, "text": greeting_text},
            )
            if my_tts_task is not None:
                await asyncio.gather(my_tts_task, return_exceptions=True)
            if is_turn_active(turn_id, token):
                await emit_state(
                    ConversationState.LISTENING,
                    reason="greeting_complete",
                    gen_id=token.generation_id,
                )
        except asyncio.CancelledError:
            raise
        finally:
            turn_llm_tasks.pop(turn_id, None)
            if my_tts_task is not None and not my_tts_task.done():
                await _cancel_task_map(turn_tts_tasks, target_turn_id=turn_id)
            gen_to_turn_id.pop(token.generation_id, None)

    def _get_last_speaker():
        if isinstance(speech_detector, AcousticVADPipeline):
            return speech_detector.last_speaker_result
        return None

    async def forward_client_to_sarvam() -> None:
        nonlocal last_final_key, voice_enabled, greeting_sent, pending_incomplete_text, vad_streaming_to_stt, active_turn_id, turn_counter, last_speech_end_at
        while True:
            message = await client_ws.receive()
            if message.get("type") == "websocket.disconnect":
                break

            audio_bytes = message.get("bytes")
            if audio_bytes is not None:
                playback_active = state_machine.state == ConversationState.ASSISTANT_SPEAKING
                # 1. Separate AEC stage
                cleaned_audio = aec.process(audio_bytes, playback_active=playback_active)

                # 2. Speech Detection layer (WebRTC VAD + optional parallel Speaker Detection)
                detection_events = await speech_detector.process_chunk(
                    cleaned_audio,
                    playback_active=playback_active,
                )

                for det_event in detection_events:
                    if det_event.event_type == "speech_end":
                        last_speech_end_at = time.perf_counter()
                    if det_event.event_type in {"speech_start", "speech_end", "noise_rejected"}:
                        prev_state = state_machine.state
                        await interruption_controller.handle_detection_event(det_event)
                        if state_machine.state != prev_state:
                            await _safe_send_json(
                                client_ws,
                                {
                                    "type": "state.changed",
                                    "previous": prev_state.value,
                                    "state": state_machine.state.value,
                                    "reason": det_event.event_type,
                                    "generation_id": interruption_controller.active_generation_id,
                                },
                            )
                        await _safe_send_json(
                            client_ws,
                            {
                                "type": "vad.event",
                                "event": det_event.event_type,
                                "duration_ms": det_event.duration_ms,
                                "rms": round(det_event.rms, 5),
                                "confidence": round(det_event.confidence, 3),
                                "source": det_event.source,
                                "speaker": (
                                    det_event.speaker.label if det_event.speaker else "disabled"
                                ),
                            },
                        )

                    if det_event.event_type == "speech_start" and vad_gate_stt_audio:
                        vad_streaming_to_stt = True
                        if det_event.pre_roll_audio:
                            await sarvam.send_audio(det_event.pre_roll_audio)
                    elif det_event.event_type == "speech_end" and vad_gate_stt_audio:
                        vad_streaming_to_stt = False
                        await sarvam.send_flush()

                # 3. Audio forwarding to STT (either continuous or VAD-gated with pre-roll)
                if not vad_gate_stt_audio or vad_streaming_to_stt:
                    await sarvam.send_audio(cleaned_audio)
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
                elif event_name == "playback_started":
                    playback_turn_id = _parse_turn_id(control.get("turn_id"))
                    if playback_turn_id is None:
                        continue
                    record = turn_records.get(playback_turn_id)
                    if record is None or record.get("playback_started_at") is not None:
                        continue
                    playback_started_at = time.perf_counter()
                    record["playback_started_at"] = playback_started_at
                    record["browser_playback_start_ms"] = _round_ms(
                        record.get("turn_started_at"), playback_started_at
                    )
                    record["speech_end_to_browser_playback_ms"] = _round_ms(
                        record.get("speech_end_at"), playback_started_at
                    )
                    if record.get("metrics_emitted"):
                        await _safe_send_json(
                            client_ws,
                            {
                                "type": "assistant.metrics.update",
                                "id": playback_turn_id,
                                "browser_playback_start_ms": record["browser_playback_start_ms"],
                                "speech_end_to_browser_playback_ms": record[
                                    "speech_end_to_browser_playback_ms"
                                ],
                            },
                        )
                elif event_name == "clear_history":
                    await cancel_active_turn(
                        notify=True,
                        reason="clear_history",
                        next_state=ConversationState.LISTENING,
                    )
                    history.clear()
                    turn_records.clear()
                    last_speech_end_at = None
                    pending_incomplete_text = ""
                    last_final_key = None
                    speech_detector.reset()
                    aec.reset()
                elif event_name == "interrupt":
                    await cancel_active_turn(
                        notify=True,
                        reason="manual_interrupt",
                        next_state=ConversationState.LISTENING,
                    )
                elif event_name == "set_voice_enabled":
                    voice_enabled = bool(control.get("enabled", True))
                    if not voice_enabled:
                        await _cancel_task_map(turn_tts_tasks)
                elif event_name == "start_greeting" and not greeting_sent:
                    greeting_sent = True
                    greeting_text = (
                        os.getenv("GREETING_MESSAGE", "").strip() or DEFAULT_GREETING_MESSAGE
                    )
                    if not state_machine.is_assistant_active and not has_running_tasks():
                        turn_counter += 1
                        active_turn_id = turn_counter
                        token = interruption_controller.start_generation()
                        gen_to_turn_id[token.generation_id] = active_turn_id
                        await emit_state(
                            ConversationState.PROCESSING,
                            reason="session_greeting",
                            gen_id=token.generation_id,
                        )
                        turn_llm_tasks[active_turn_id] = asyncio.create_task(
                            run_greeting_turn(
                                active_turn_id,
                                token,
                                greeting_text,
                                voice_enabled,
                            )
                        )

    async def forward_sarvam_to_client() -> None:
        nonlocal active_turn_id, last_final_key, turn_counter, pending_incomplete_text, last_speech_end_at
        async for event in sarvam.receive_events():
            if event["type"] == "ignored":
                continue

            if event["type"] == "transcript.partial":
                partial_text = (event.get("text") or "").strip()
                decision = dialogue_manager.classify(
                    partial_text,
                    state=state_machine.state,
                    speaker=_get_last_speaker(),
                    is_partial=True,
                )
                # Only explicit stop commands may interrupt early on a partial transcript.
                if decision.is_stop_command and (state_machine.is_assistant_active or has_running_tasks()):
                    await cancel_active_turn(
                        notify=True,
                        reason=f"partial:{decision.reason}",
                        next_state=ConversationState.LISTENING,
                    )

                await _safe_send_json(client_ws, event)
                continue

            await _safe_send_json(client_ws, event)
            if event["type"] == "error" and event.get("is_fatal"):
                break

            if event["type"] == "transcript.final":
                transcript_final_at = time.perf_counter()
                text = (event.get("text") or "").strip()
                if not text:
                    continue
                final_key = (text, event.get("start_s"), event.get("end_s"))
                if final_key == last_final_key:
                    continue
                last_final_key = final_key

                combined_text = (
                    f"{pending_incomplete_text} {text}".strip()
                    if pending_incomplete_text
                    else text
                )

                decision = dialogue_manager.classify(
                    combined_text,
                    state=state_machine.state,
                    speaker=_get_last_speaker(),
                    is_partial=False,
                )
                await _safe_send_json(
                    client_ws,
                    {
                        "type": "dialogue.decision",
                        "category": decision.category,
                        "should_interrupt": decision.should_interrupt,
                        "should_call_llm": decision.should_call_llm,
                        "reason": decision.reason,
                    },
                )

                if decision.category == "background_speech":
                    continue

                if decision.category == "backchannel":
                    continue

                if decision.category == "incomplete_speech":
                    pending_incomplete_text = combined_text
                    await emit_state(
                        ConversationState.USER_SPEAKING,
                        reason="incomplete_speech",
                        gen_id=interruption_controller.active_generation_id,
                    )
                    continue

                # Clear any accumulated incomplete prefix once we act on the utterance.
                pending_incomplete_text = ""

                if decision.should_interrupt or state_machine.is_assistant_active or has_running_tasks():
                    await cancel_active_turn(
                        notify=True,
                        reason=f"final:{decision.reason}",
                        next_state=ConversationState.LISTENING,
                    )

                if not decision.should_call_llm:
                    # Pure stop/cancel command — stay listening, do not invoke LLM.
                    await emit_state(
                        ConversationState.LISTENING,
                        reason="stop_command_handled",
                        gen_id=interruption_controller.active_generation_id,
                    )
                    continue

                turn_counter += 1
                active_turn_id = turn_counter
                speech_end_at = last_speech_end_at
                last_speech_end_at = None
                stt_finalization_ms = _round_ms(speech_end_at, transcript_final_at)
                token = interruption_controller.start_generation()
                gen_to_turn_id[token.generation_id] = active_turn_id
                await emit_state(
                    ConversationState.PROCESSING,
                    reason=decision.category,
                    gen_id=token.generation_id,
                )
                snapshot = [*history, {"role": "user", "content": combined_text}]
                turn_llm_tasks[active_turn_id] = asyncio.create_task(
                    run_assistant_turn(
                        active_turn_id,
                        token,
                        combined_text,
                        snapshot,
                        voice_enabled,
                        speech_end_at=speech_end_at,
                        stt_finalization_ms=stt_finalization_ms,
                    )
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
        try:
            await sarvam.close()
        finally:
            await cancel_active_turn(
                notify=False,
                reason="disconnect",
                next_state=ConversationState.IDLE,
            )
            try:
                await client_ws.close()
            except (RuntimeError, WebSocketDisconnect):
                pass
