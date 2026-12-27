"""Tests for the standalone TTS interface and ElevenLabs provider."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from app.providers.elevenlabs import (
    ELEVENLABS_TTS_BASE_URL,
    ElevenLabsConfig,
    stream_speech,
    synthesize_speech,
)
from app.tts import (
    SentenceBuffer,
    stream_tts_audio,
    synthesize_speech as tts_synthesize_speech,
)


def _set_valid_env(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-elevenlabs-key")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice-123")
    monkeypatch.setenv("ELEVENLABS_MODEL_ID", "test-model-id")


def test_elevenlabs_config_requires_env_vars(monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_VOICE_ID", raising=False)
    monkeypatch.delenv("ELEVENLABS_MODEL_ID", raising=False)

    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        ElevenLabsConfig.from_env()

    monkeypatch.setenv("ELEVENLABS_API_KEY", "test-key")
    with pytest.raises(ValueError, match="ELEVENLABS_VOICE_ID"):
        ElevenLabsConfig.from_env()

    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice-123")
    with pytest.raises(ValueError, match="ELEVENLABS_MODEL_ID"):
        ElevenLabsConfig.from_env()

    monkeypatch.setenv("ELEVENLABS_MODEL_ID", "test-model-id")
    cfg = ElevenLabsConfig.from_env()
    assert cfg.api_key == "test-key"
    assert cfg.voice_id == "voice-123"
    assert cfg.model_id == "test-model-id"


@pytest.mark.anyio
async def test_synthesize_speech_rejects_empty_text(monkeypatch):
    _set_valid_env(monkeypatch)
    with pytest.raises(ValueError, match="empty"):
        await synthesize_speech("   ")
    with pytest.raises(ValueError, match="empty"):
        await tts_synthesize_speech("")


@pytest.mark.anyio
async def test_elevenlabs_synthesize_speech_sends_request_and_returns_audio(monkeypatch):
    _set_valid_env(monkeypatch)

    fake_response = MagicMock(status_code=200, content=b"ID3-fake-mp3-bytes")
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=fake_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.providers.elevenlabs.httpx.AsyncClient", return_value=mock_client):
        audio = await synthesize_speech("  Hello world!  ")

    assert audio == b"ID3-fake-mp3-bytes"
    call = mock_client.post.call_args
    assert call.args[0] == f"{ELEVENLABS_TTS_BASE_URL}/voice-123"
    assert call.kwargs["headers"]["xi-api-key"] == "test-elevenlabs-key"
    assert call.kwargs["headers"]["Accept"] == "audio/mpeg"
    assert call.kwargs["json"] == {"text": "Hello world!", "model_id": "test-model-id"}


@pytest.mark.anyio
async def test_elevenlabs_handles_api_error_status(monkeypatch):
    _set_valid_env(monkeypatch)

    fake_response = MagicMock(status_code=401, text="Invalid API key", content=b"")
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=fake_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.providers.elevenlabs.httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(RuntimeError, match="HTTP 401"):
            await synthesize_speech("Hello")


@pytest.mark.anyio
async def test_elevenlabs_handles_empty_audio_response(monkeypatch):
    _set_valid_env(monkeypatch)

    fake_response = MagicMock(status_code=200, content=b"")
    mock_client = AsyncMock()
    mock_client.post = AsyncMock(return_value=fake_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.providers.elevenlabs.httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(RuntimeError, match="empty audio"):
            await synthesize_speech("Hello")


@pytest.mark.anyio
async def test_elevenlabs_handles_network_error(monkeypatch):
    _set_valid_env(monkeypatch)

    mock_client = AsyncMock()
    mock_client.post = AsyncMock(side_effect=httpx.ConnectError("network down"))
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.providers.elevenlabs.httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(RuntimeError, match="Failed to reach ElevenLabs TTS API"):
            await synthesize_speech("Hello")


@pytest.mark.anyio
async def test_tts_interface_delegates_to_elevenlabs():
    with patch(
        "app.tts.elevenlabs.synthesize_speech",
        new=AsyncMock(return_value=b"mp3-bytes"),
    ) as mock_fn:
        audio = await tts_synthesize_speech("Testing TTS")

    assert audio == b"mp3-bytes"
    mock_fn.assert_awaited_once_with("Testing TTS")


def test_sentence_buffer_emits_complete_sentences_and_flushes_tail():
    buf = SentenceBuffer(min_chars=12)

    assert buf.push("Hi") == []
    assert buf.push("! ") == []  # < 12 chars, kept attached to next sentence
    emitted = buf.push("How can I help you today? ")
    assert emitted == ["Hi! How can I help you today?"]

    assert buf.push("Let me check that for you.") == []
    assert buf.push(" Sure") == ["Let me check that for you."]
    assert buf.flush() == "Sure"
    assert buf.flush() is None


def test_sentence_buffer_splits_multiple_sentences_in_one_chunk():
    buf = SentenceBuffer(min_chars=10)
    emitted = buf.push("First sentence is here. Second sentence follows! Trailing")
    assert emitted == ["First sentence is here.", "Second sentence follows!"]
    assert buf.flush() == "Trailing"


def test_sentence_buffer_eager_first_chunk_emits_before_sentence_ends():
    buf = SentenceBuffer(min_chars=12, eager_first_chunk=True, first_chunk_min_chars=12, first_chunk_min_words=4)
    # First phrase emitted on comma before any period arrives
    assert buf.push("Sure thing, ") == []
    assert buf.push("I can help, ") == ["Sure thing, I can help,"]
    # Subsequent segments wait for full sentence boundaries again
    assert buf.push("and check your order, ") == []
    assert buf.push("right away. ") == ["and check your order, right away."]
    assert buf.flush() is None


def test_sentence_buffer_eager_first_chunk_emits_after_complete_words():
    buf = SentenceBuffer(min_chars=12, eager_first_chunk=True, first_chunk_min_chars=12, first_chunk_min_words=4)
    assert buf.push("Your order is ") == []
    # 4th complete word followed by whitespace triggers immediate TTS emission
    assert buf.push("packed ") == ["Your order is packed"]
    assert buf.push("and ships tomorrow. ") == ["and ships tomorrow."]
    assert buf.flush() is None


def test_websocket_tts_starts_before_llm_finishes_and_emits_metrics(monkeypatch):
    """Verify real-time LLM-to-TTS overlap: first TTS segment starts while LLM is still generating."""
    import asyncio
    from fastapi.testclient import TestClient
    from app.main import app

    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    timeline: list[str] = []

    async def fake_events():
        yield {
            "type": "transcript.final",
            "text": "Where is my order?",
            "language_code": "en-IN",
            "start_s": 0.0,
            "end_s": 1.0,
        }
        await asyncio.sleep(0.25)

    async def fake_llm(messages):
        timeline.append("llm_part1")
        yield "Your order is packed, "
        await asyncio.sleep(0.12)
        timeline.append("llm_part2")
        yield "and it arrives tomorrow."

    async def fake_tts(text):
        timeline.append(f"tts_start:{text}")
        yield b"chunk-1"
        await asyncio.sleep(0.01)
        yield b"chunk-2"

    mock_sarvam = AsyncMock()
    mock_sarvam.connect = AsyncMock()
    mock_sarvam.close = AsyncMock()
    mock_sarvam.receive_events = fake_events

    received = []
    with (
        patch("app.websocket.SarvamRealtimeClient", return_value=mock_sarvam),
        patch("app.websocket.stream_llm_response", side_effect=fake_llm),
        patch("app.websocket.stream_tts_audio", side_effect=fake_tts),
    ):
        with TestClient(app).websocket_connect("/ws/stt") as ws:
            while True:
                try:
                    received.append(ws.receive_json())
                except Exception:
                    break

    # First TTS call must start BEFORE llm_part2 is even yielded!
    first_tts_idx = next(i for i, e in enumerate(timeline) if e.startswith("tts_start:"))
    llm_part2_idx = timeline.index("llm_part2")
    assert first_tts_idx < llm_part2_idx

    metrics = [e for e in received if e["type"] == "assistant.metrics"]
    assert len(metrics) == 1
    m = metrics[0]
    assert m["llm_ttft_ms"] is not None
    assert m["first_segment_ms"] is not None
    assert m["tts_first_audio_ms"] is not None
    assert m["ttfa_ms"] is not None
    assert m["total_ms"] >= m["ttfa_ms"]
    assert m["tts_chars"] > 0


@pytest.mark.anyio
async def test_elevenlabs_stream_speech_yields_progressive_chunks(monkeypatch):
    _set_valid_env(monkeypatch)

    async def fake_aiter_bytes(chunk_size=4096):
        yield b"chunk-1-"
        yield b""
        yield b"chunk-2"

    fake_response = MagicMock(status_code=200)
    fake_response.aiter_bytes = fake_aiter_bytes
    fake_response.__aenter__ = AsyncMock(return_value=fake_response)
    fake_response.__aexit__ = AsyncMock(return_value=None)

    mock_client = MagicMock()
    mock_client.stream = MagicMock(return_value=fake_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.providers.elevenlabs.httpx.AsyncClient", return_value=mock_client):
        chunks = [c async for c in stream_speech("Hello streaming world.")]

    assert chunks == [b"chunk-1-", b"chunk-2"]
    call = mock_client.stream.call_args
    assert call.args[0] == "POST"
    assert call.args[1] == f"{ELEVENLABS_TTS_BASE_URL}/voice-123/stream"


@pytest.mark.anyio
async def test_elevenlabs_stream_speech_handles_error_status(monkeypatch):
    _set_valid_env(monkeypatch)

    fake_response = MagicMock(status_code=429)
    fake_response.aread = AsyncMock(return_value=b"Rate limit exceeded")
    fake_response.__aenter__ = AsyncMock(return_value=fake_response)
    fake_response.__aexit__ = AsyncMock(return_value=None)

    mock_client = MagicMock()
    mock_client.stream = MagicMock(return_value=fake_response)
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)

    with patch("app.providers.elevenlabs.httpx.AsyncClient", return_value=mock_client):
        with pytest.raises(RuntimeError, match="HTTP 429"):
            async for _ in stream_speech("Hello world."):
                pass


@pytest.mark.anyio
async def test_stream_tts_audio_closes_provider_stream_on_exit():
    closed = False

    async def fake_stream(text):
        nonlocal closed
        try:
            yield b"part-1"
            yield b"part-2"
        finally:
            closed = True

    with patch("app.tts.elevenlabs.stream_speech", side_effect=fake_stream):
        stream = stream_tts_audio("Hello there.")
        first = await stream.__anext__()
        assert first == b"part-1"
        await stream.aclose()

    assert closed is True
