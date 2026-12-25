"""Backend tests for Sarvam STT event parsing, config, and WebSocket lifecycle."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

from app.main import app
from app.stt import SarvamConfig, build_sarvam_ws_url, parse_sarvam_event


def test_build_sarvam_ws_url_includes_required_params():
    cfg = SarvamConfig(
        api_key="test-key",
        model="saaras:v4",
        language_code="en-IN",
        stream_type="balanced",
        sample_rate=16000,
    )
    url = build_sarvam_ws_url(cfg)
    assert url.startswith("wss://api.sarvam.ai/speech-to-text-realtime/ws?")
    assert "language_code=en-IN" in url
    assert "model=saaras%3Av4" in url
    assert "sample_rate=16000" in url
    assert "encoding=linear16" in url


def test_parse_partial_transcript_event():
    raw = json.dumps(
        {
            "event": "transcript.partial",
            "text": "Where is my order",
            "language_code": "en-IN",
        }
    )
    assert parse_sarvam_event(raw) == {
        "type": "transcript.partial",
        "text": "Where is my order",
        "language_code": "en-IN",
    }


def test_parse_final_transcript_event():
    raw = json.dumps(
        {
            "event": "transcript.final",
            "text": "Where is my order number 1234?",
            "language_code": "en-IN",
            "start_s": 0.2,
            "end_s": 2.4,
        }
    )
    assert parse_sarvam_event(raw) == {
        "type": "transcript.final",
        "text": "Where is my order number 1234?",
        "language_code": "en-IN",
        "start_s": 0.2,
        "end_s": 2.4,
    }


def test_parse_empty_transcript_is_ignored():
    raw = json.dumps({"event": "transcript.partial", "text": "   "})
    assert parse_sarvam_event(raw) == {"type": "ignored", "event": "transcript.partial"}


def test_parse_error_event():
    raw = json.dumps(
        {
            "event": "error",
            "code": "chunk_too_large",
            "message": "Chunk exceeds maximum allowed size",
            "is_fatal": False,
        }
    )
    assert parse_sarvam_event(raw) == {
        "type": "error",
        "code": "chunk_too_large",
        "message": "Chunk exceeds maximum allowed size",
        "is_fatal": False,
    }


def test_parse_invalid_json_returns_non_fatal_error():
    event = parse_sarvam_event("not-json{")
    assert event["type"] == "error"
    assert event["code"] == "invalid_json"
    assert event["is_fatal"] is False


def test_parse_unknown_event_is_ignored():
    raw = json.dumps({"event": "vad.silence"})
    assert parse_sarvam_event(raw) == {"type": "ignored", "event": "vad.silence"}


def test_health_endpoint():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_websocket_forwards_audio_and_transcripts(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")

    fake_events = [
        {"type": "transcript.partial", "text": "Hello", "language_code": "en-IN"},
        {
            "type": "transcript.final",
            "text": "Hello world",
            "language_code": "en-IN",
            "start_s": 0.0,
            "end_s": 1.0,
        },
    ]

    async def fake_receive_events():
        for evt in fake_events:
            yield evt

    mock_client = AsyncMock()
    mock_client.connect = AsyncMock()
    mock_client.send_audio = AsyncMock()
    mock_client.send_flush = AsyncMock()
    mock_client.close = AsyncMock()
    mock_client.receive_events = fake_receive_events

    with patch("app.websocket.SarvamRealtimeClient", return_value=mock_client):
        client = TestClient(app)
        with client.websocket_connect("/ws/stt") as ws:
            status = ws.receive_json()
            assert status["type"] == "status"
            assert status["state"] == "connected"

            partial = ws.receive_json()
            assert partial["type"] == "transcript.partial"
            assert partial["text"] == "Hello"

            final = ws.receive_json()
            assert final["type"] == "transcript.final"
            assert final["text"] == "Hello world"

    mock_client.connect.assert_awaited_once()
    mock_client.close.assert_awaited_once()
