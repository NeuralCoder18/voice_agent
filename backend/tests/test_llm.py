"""Tests for the provider-independent LLM layer, Gemini provider, and WS streaming."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.llm import stream_llm_response
from app.main import app
from app.providers.gemini import GeminiConfig, stream_response


def test_gemini_config_requires_env_vars(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiConfig.from_env()

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    with pytest.raises(ValueError, match="GEMINI_MODEL"):
        GeminiConfig.from_env()

    monkeypatch.setenv("GEMINI_MODEL", "custom-test-model")
    cfg = GeminiConfig.from_env()
    assert cfg.api_key == "test-gemini-key"
    assert cfg.model == "custom-test-model"


@pytest.mark.anyio
async def test_gemini_stream_response_uses_env_model_and_streams_chunks(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("GEMINI_MODEL", "custom-test-model")

    async def fake_chunk_stream():
        yield SimpleNamespace(text="Your order ")
        yield SimpleNamespace(text="")
        yield SimpleNamespace(text="is on the way.")

    mock_models = MagicMock()
    mock_models.generate_content_stream = AsyncMock(return_value=fake_chunk_stream())
    mock_client = MagicMock()
    mock_client.aio.models = mock_models

    with patch("app.providers.gemini.genai.Client", return_value=mock_client):
        chunks = [
            chunk
            async for chunk in stream_response(
                [{"role": "user", "content": "Where is my order?"}],
                system_prompt="Be brief.",
            )
        ]

    assert chunks == ["Your order ", "is on the way."]
    call_kwargs = mock_models.generate_content_stream.call_args.kwargs
    assert call_kwargs["model"] == "custom-test-model"


@pytest.mark.anyio
async def test_llm_interface_delegates_to_gemini():
    async def fake_gemini_stream(messages, system_prompt=None):
        yield "Hello "
        yield "there!"

    with patch("app.llm.gemini.stream_response", side_effect=fake_gemini_stream) as mock_fn:
        chunks = [
            chunk async for chunk in stream_llm_response([{"role": "user", "content": "Hi"}])
        ]

    assert chunks == ["Hello ", "there!"]
    mock_fn.assert_called_once()


def test_websocket_streams_llm_only_for_unique_final_transcripts_and_keeps_history(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")

    sarvam_events = [
        {"type": "transcript.partial", "text": "Where is", "language_code": "en-IN"},
        {
            "type": "transcript.final",
            "text": "Where is my order?",
            "language_code": "en-IN",
            "start_s": 0.0,
            "end_s": 1.2,
        },
        # Duplicate final transcript — must NOT trigger a second LLM call.
        {
            "type": "transcript.final",
            "text": "Where is my order?",
            "language_code": "en-IN",
            "start_s": 0.0,
            "end_s": 1.2,
        },
        {
            "type": "transcript.final",
            "text": "Can you cancel it?",
            "language_code": "en-IN",
            "start_s": 2.0,
            "end_s": 3.1,
        },
    ]

    recorded_calls: list[list[dict[str, str]]] = []

    async def fake_receive_events():
        for evt in sarvam_events:
            yield evt
            # Give spawned LLM task a moment to run before next event in test.
            import asyncio
            await asyncio.sleep(0.02)

    async def fake_llm_stream(messages):
        recorded_calls.append(list(messages))
        if len(recorded_calls) == 1:
            yield "Checking "
            yield "your order."
        else:
            yield "Sure, "
            yield "cancelled."

    mock_sarvam = AsyncMock()
    mock_sarvam.connect = AsyncMock()
    mock_sarvam.send_audio = AsyncMock()
    mock_sarvam.send_flush = AsyncMock()
    mock_sarvam.close = AsyncMock()
    mock_sarvam.receive_events = fake_receive_events

    async def fake_tts_stream(text):
        yield b"audio"

    received: list[dict] = []
    with (
        patch("app.websocket.SarvamRealtimeClient", return_value=mock_sarvam),
        patch("app.websocket.stream_llm_response", side_effect=fake_llm_stream),
        patch("app.websocket.stream_tts_audio", side_effect=fake_tts_stream),
    ):
        client = TestClient(app)
        with client.websocket_connect("/ws/stt") as ws:
            while True:
                try:
                    msg = ws.receive_json()
                except Exception:
                    break
                received.append(msg)

    # Exactly 2 LLM calls (partial and duplicate final were ignored).
    assert len(recorded_calls) == 2
    assert recorded_calls[0] == [{"role": "user", "content": "Where is my order?"}]
    assert recorded_calls[1] == [
        {"role": "user", "content": "Where is my order?"},
        {"role": "assistant", "content": "Checking your order."},
        {"role": "user", "content": "Can you cancel it?"},
    ]

    event_types = [e["type"] for e in received]
    assert "assistant.start" in event_types
    assert "assistant.chunk" in event_types
    assert "assistant.final" in event_types


def test_websocket_reports_llm_error_without_dropping_stt(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")

    async def fake_receive_events():
        yield {
            "type": "transcript.final",
            "text": "Hello",
            "language_code": "en-IN",
            "start_s": 0.0,
            "end_s": 0.5,
        }
        import asyncio
        await asyncio.sleep(0.05)

    async def failing_llm_stream(messages):
        raise RuntimeError("GEMINI_API_KEY is missing.")
        yield ""  # pragma: no cover

    mock_sarvam = AsyncMock()
    mock_sarvam.connect = AsyncMock()
    mock_sarvam.close = AsyncMock()
    mock_sarvam.receive_events = fake_receive_events

    received: list[dict] = []
    with (
        patch("app.websocket.SarvamRealtimeClient", return_value=mock_sarvam),
        patch("app.websocket.stream_llm_response", side_effect=failing_llm_stream),
    ):
        client = TestClient(app)
        with client.websocket_connect("/ws/stt") as ws:
            while True:
                try:
                    received.append(ws.receive_json())
                except Exception:
                    break

    errors = [e for e in received if e["type"] == "assistant.error"]
    assert len(errors) == 1
    assert "GEMINI_API_KEY" in errors[0]["message"]


def test_websocket_streams_llm_text_and_ordered_tts_audio(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")

    async def fake_receive_events():
        yield {
            "type": "transcript.final",
            "text": "Tell me two things.",
            "language_code": "en-IN",
            "start_s": 0.0,
            "end_s": 1.0,
        }
        import asyncio
        await asyncio.sleep(0.1)

    async def fake_llm_stream(messages):
        yield "Here is sentence one. "
        yield "Here is sentence two."

    tts_sentences = []

    async def fake_tts_stream(text):
        tts_sentences.append(text)
        yield f"audio-{len(tts_sentences)}-a".encode()
        yield f"audio-{len(tts_sentences)}-b".encode()

    mock_sarvam = AsyncMock()
    mock_sarvam.connect = AsyncMock()
    mock_sarvam.close = AsyncMock()
    mock_sarvam.receive_events = fake_receive_events

    received: list[dict] = []
    with (
        patch("app.websocket.SarvamRealtimeClient", return_value=mock_sarvam),
        patch("app.websocket.stream_llm_response", side_effect=fake_llm_stream),
        patch("app.websocket.stream_tts_audio", side_effect=fake_tts_stream),
    ):
        client = TestClient(app)
        with client.websocket_connect("/ws/stt") as ws:
            while True:
                try:
                    received.append(ws.receive_json())
                except Exception:
                    break

    assert tts_sentences == ["Here is sentence one.", "Here is sentence two."]
    event_types = [e["type"] for e in received]
    assert "assistant.start" in event_types
    assert "assistant.final" in event_types
    assert "assistant.audio.start" in event_types
    assert "assistant.audio.segment_end" in event_types
    assert "assistant.audio.final" in event_types
    audio_chunks = [e for e in received if e["type"] == "assistant.audio.chunk"]
    assert len(audio_chunks) == 4
    assert [c["segment"] for c in audio_chunks] == [0, 0, 1, 1]
    assert [c["seq"] for c in audio_chunks] == [0, 1, 0, 1]


def test_websocket_tts_failure_preserves_llm_text(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")

    async def fake_receive_events():
        yield {
            "type": "transcript.final",
            "text": "Hello",
            "language_code": "en-IN",
            "start_s": 0.0,
            "end_s": 0.5,
        }
        import asyncio
        await asyncio.sleep(0.1)

    async def fake_llm_stream(messages):
        yield "This text still arrives safely."

    async def failing_tts_stream(text):
        raise RuntimeError("ElevenLabs unavailable")
        yield b""  # pragma: no cover

    mock_sarvam = AsyncMock()
    mock_sarvam.connect = AsyncMock()
    mock_sarvam.close = AsyncMock()
    mock_sarvam.receive_events = fake_receive_events

    received: list[dict] = []
    with (
        patch("app.websocket.SarvamRealtimeClient", return_value=mock_sarvam),
        patch("app.websocket.stream_llm_response", side_effect=fake_llm_stream),
        patch("app.websocket.stream_tts_audio", side_effect=failing_tts_stream),
    ):
        client = TestClient(app)
        with client.websocket_connect("/ws/stt") as ws:
            while True:
                try:
                    received.append(ws.receive_json())
                except Exception:
                    break

    finals = [e for e in received if e["type"] == "assistant.final"]
    assert len(finals) == 1
    assert finals[0]["text"] == "This text still arrives safely."

    audio_errors = [e for e in received if e["type"] == "assistant.audio.error"]
    assert len(audio_errors) == 1
    assert "ElevenLabs unavailable" in audio_errors[0]["message"]


def test_websocket_interruption_cancels_old_turn_and_keeps_clean_history(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-sarvam-key")

    recorded_calls: list[list[dict[str, str]]] = []

    async def fake_receive_events():
        import asyncio
        yield {
            "type": "transcript.final",
            "text": "First question",
            "language_code": "en-IN",
            "start_s": 0.0,
            "end_s": 0.8,
        }
        await asyncio.sleep(0.03)
        # Interrupt mid-stream with a new final transcript.
        yield {
            "type": "transcript.final",
            "text": "Second question",
            "language_code": "en-IN",
            "start_s": 1.0,
            "end_s": 1.8,
        }
        await asyncio.sleep(0.1)

    async def fake_llm_stream(messages):
        import asyncio
        recorded_calls.append(list(messages))
        if len(recorded_calls) == 1:
            yield "Old partial answer. "
            await asyncio.sleep(0.5)  # Slow turn — gets cancelled!
            yield "STALE_TOKEN_MUST_NOT_APPEAR"
        else:
            yield "Fresh answer."

    async def fake_tts_stream(text):
        yield b"audio-bytes"

    mock_sarvam = AsyncMock()
    mock_sarvam.connect = AsyncMock()
    mock_sarvam.close = AsyncMock()
    mock_sarvam.receive_events = fake_receive_events

    received: list[dict] = []
    with (
        patch("app.websocket.SarvamRealtimeClient", return_value=mock_sarvam),
        patch("app.websocket.stream_llm_response", side_effect=fake_llm_stream),
        patch("app.websocket.stream_tts_audio", side_effect=fake_tts_stream),
    ):
        client = TestClient(app)
        with client.websocket_connect("/ws/stt") as ws:
            while True:
                try:
                    received.append(ws.receive_json())
                except Exception:
                    break

    # Turn 2 must NOT contain the interrupted Turn 1 user/assistant text!
    assert recorded_calls[0] == [{"role": "user", "content": "First question"}]
    assert recorded_calls[1] == [{"role": "user", "content": "Second question"}]

    # Cancelled event emitted for turn 1, stale token never reached frontend.
    cancelled = [e for e in received if e["type"] == "assistant.cancelled"]
    assert len(cancelled) == 1
    assert cancelled[0]["id"] == 1

    all_text = "".join(e.get("text", "") for e in received if e["type"] == "assistant.chunk")
    assert "STALE_TOKEN_MUST_NOT_APPEAR" not in all_text
    assert "Fresh answer." in all_text
