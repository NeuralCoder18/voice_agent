"""Comprehensive tests for the First Interruption-Handling Pipeline (all 12 scenarios + unit tests)."""

from __future__ import annotations

import array
import asyncio
import math
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app.aec import AECConfig, EnergyGateAEC, PassthroughAEC
from app.dialogue_manager import RuleBasedDialogueManager
from app.interruption import CancellationToken, InterruptionController
from app.main import app
from app.speaker_detection import (
    DisabledSpeakerDetector,
    SpeakerDetectionConfig,
    SpeakerDetectionResult,
    SpeakerDetector,
    SpectralProfileSpeakerDetector,
)
from app.speech_detection import AcousticVADPipeline, SpeechDetectionEvent, SpeechDetector
from app.state_machine import ConversationState, ConversationStateMachine
from app.vad import VADConfig, WebRTCVADProcessor


def _make_silence(duration_ms: int, sample_rate: int = 16000) -> bytes:
    n = int(sample_rate * duration_ms / 1000)
    return b"\x00\x00" * n


def _make_tone(
    duration_ms: int,
    *,
    amplitude: float = 0.25,
    freq_hz: float = 220.0,
    sample_rate: int = 16000,
) -> bytes:
    """Generate a harmonic-rich speech-like PCM16 signal."""
    n = int(sample_rate * duration_ms / 1000)
    samples = array.array("h")
    for i in range(n):
        t = i / sample_rate
        val = (
            0.6 * math.sin(2 * math.pi * freq_hz * t)
            + 0.3 * math.sin(2 * math.pi * (freq_hz * 2.0) * t)
            + 0.1 * math.sin(2 * math.pi * (freq_hz * 3.0) * t)
        )
        samples.append(max(-32768, min(32767, int(round(val * amplitude * 32767)))))
    return samples.tobytes()


# ---------------------------------------------------------------------------
# Unit tests: AEC, VAD, Speaker Detection, State Machine, pVAD Swap-In
# ---------------------------------------------------------------------------


def test_aec_passthrough_and_energy_gate_are_separate_from_vad():
    loud = _make_tone(40, amplitude=0.3)
    quiet = _make_tone(40, amplitude=0.005)

    pt = PassthroughAEC()
    assert pt.process(quiet, playback_active=True) == quiet
    assert pt.process(loud, playback_active=True) == loud

    gate = EnergyGateAEC(AECConfig(mode="energy_gate", echo_attenuation_gain=0.2, echo_rms_threshold=0.02))
    # Playback inactive -> untouched
    assert gate.process(quiet, playback_active=False) == quiet
    # Playback active + quiet residual echo -> attenuated
    attenuated = gate.process(quiet, playback_active=True)
    assert len(attenuated) == len(quiet)
    quiet_samples = array.array("h", quiet)
    att_samples = array.array("h", attenuated)
    assert max(abs(s) for s in att_samples) < max(abs(s) for s in quiet_samples)
    # Playback active + loud double-talk -> untouched
    assert gate.process(loud, playback_active=True) == loud


def test_webrtc_vad_backend_is_installed_and_preserves_preroll():
    cfg = VADConfig(sample_rate=16000, frame_duration_ms=20, min_speech_ms=60, silence_ms=100, pre_roll_ms=100)
    vad = WebRTCVADProcessor(cfg, backend="auto")
    assert vad.backend_name == "webrtc"

    # Feed silence so pre-roll buffer fills
    events_sil = vad.process_chunk(_make_silence(120))
    assert events_sil == []
    assert len(vad.get_preroll_audio()) == cfg.pre_roll_frames * cfg.frame_bytes

    # Feed speech using energy_fallback deterministically to verify pre-roll concatenation
    vad_fb = WebRTCVADProcessor(cfg, backend="energy_fallback")
    vad_fb.process_chunk(_make_silence(100))
    events_sp = vad_fb.process_chunk(_make_tone(80, amplitude=0.2))
    starts = [e for e in events_sp if e.event_type == "speech_start"]
    assert len(starts) == 1
    # Pre-roll (100ms) + pending speech frames (60ms) = 160ms = 5120 bytes
    assert len(starts[0].pre_roll_audio) == int(16000 * 0.16 * 2)


def test_state_machine_exact_states_and_invalid_transition_blocked():
    expected = {"IDLE", "LISTENING", "USER_SPEAKING", "PROCESSING", "ASSISTANT_SPEAKING", "INTERRUPTED"}
    assert {s.value for s in ConversationState} == expected

    sm = ConversationStateMachine(ConversationState.IDLE)
    assert sm.transition(ConversationState.ASSISTANT_SPEAKING, reason="invalid") is None
    assert sm.state == ConversationState.IDLE

    assert sm.transition(ConversationState.LISTENING, reason="connected") is not None
    assert sm.transition(ConversationState.USER_SPEAKING, reason="vad") is not None
    assert sm.transition(ConversationState.PROCESSING, reason="final") is not None
    assert sm.transition(ConversationState.ASSISTANT_SPEAKING, reason="tts_start") is not None
    assert sm.transition(ConversationState.INTERRUPTED, reason="barge_in") is not None
    assert sm.state == ConversationState.INTERRUPTED
    assert len(sm.history) == 5


@pytest.mark.anyio
async def test_parallel_speaker_detection_does_not_block_vad_speech_start():
    class SlowSpeakerDetector(SpeakerDetector):
        @property
        def enabled(self) -> bool:
            return True

        async def analyze(self, pcm_bytes: bytes) -> SpeakerDetectionResult:
            await asyncio.sleep(0.5)  # Intentionally slow
            return SpeakerDetectionResult(enabled=True, is_target_speaker=True, confidence=0.95, label="target")

    cfg = VADConfig(min_speech_ms=40, frame_duration_ms=20, silence_ms=100)
    pipeline = AcousticVADPipeline(
        vad=WebRTCVADProcessor(cfg, backend="energy_fallback"),
        speaker_detector=SlowSpeakerDetector(),
    )

    loop = asyncio.get_running_loop()
    t0 = loop.time()
    events = await pipeline.process_chunk(_make_tone(60, amplitude=0.25))
    elapsed_ms = (loop.time() - t0) * 1000.0

    assert any(e.event_type == "speech_start" for e in events)
    # Must NOT have waited 500ms for SlowSpeakerDetector!
    assert elapsed_ms < 100.0


@pytest.mark.anyio
async def test_future_pvad_can_replace_speech_detector_without_changing_controller():
    """Verify the pVAD-ready SpeechDetector abstraction works cleanly with InterruptionController."""

    class FakePVADDetector(SpeechDetector):
        @property
        def name(self) -> str:
            return "mock_pvad"

        async def process_chunk(self, pcm_bytes: bytes, *, playback_active: bool = False, timestamp_s: float | None = None):
            return [
                SpeechDetectionEvent(
                    event_type="speech_start",
                    timestamp_s=0.0,
                    duration_ms=60,
                    confidence=0.98,
                    speaker=SpeakerDetectionResult(enabled=True, is_target_speaker=True, confidence=0.98, label="target"),
                    source="pvad",
                )
            ]

        def get_preroll_audio(self) -> bytes:
            return b""

        def flush_preroll_audio(self) -> bytes:
            return b""

        def reset(self) -> None:
            pass

    cancelled_tts = []
    sm = ConversationStateMachine(ConversationState.ASSISTANT_SPEAKING)

    async def on_tts(gen_id: int, reason: str):
        cancelled_tts.append((gen_id, reason))

    ctrl = InterruptionController(sm, on_cancel_tts=on_tts)
    token = ctrl.start_generation()

    pvad = FakePVADDetector()
    events = await pvad.process_chunk(b"\x01\x02", playback_active=True)
    # Raw detection event while assistant is active is non-destructive (no cancel yet).
    det_res = await ctrl.handle_detection_event(events[0])
    assert det_res is None
    assert token.is_cancelled is False
    assert sm.state == ConversationState.ASSISTANT_SPEAKING

    # Dialogue-layer confirmation invokes interrupt() on the same VAD-independent controller.
    result = await ctrl.interrupt(reason="dialogue_genuine_interruption", next_state=ConversationState.USER_SPEAKING)
    assert result.interrupted is True
    assert token.is_cancelled is True
    assert len(cancelled_tts) == 1
    assert sm.state == ConversationState.USER_SPEAKING


# ---------------------------------------------------------------------------
# All 12 Required Interruption Scenarios
# ---------------------------------------------------------------------------


def test_scenario_01_normal_conversation(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")

    async def fake_events():
        yield {"type": "transcript.final", "text": "Where is my order?", "language_code": "en-IN", "start_s": 0.0, "end_s": 1.0}
        await asyncio.sleep(0.08)

    async def fake_llm(messages):
        yield "Your order arrives tomorrow."

    async def fake_tts(text):
        yield b"mp3"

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

    decisions = [e for e in received if e["type"] == "dialogue.decision"]
    assert decisions[0]["category"] == "completed_query"
    assert any(e["type"] == "assistant.final" for e in received)
    assert any(e["type"] == "assistant.audio.final" for e in received)


def test_scenario_02_user_says_stop_during_assistant_speech(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    llm_calls = []

    async def fake_events():
        yield {"type": "transcript.final", "text": "Tell me about returns", "language_code": "en-IN", "start_s": 0.0, "end_s": 1.0}
        await asyncio.sleep(0.03)
        yield {"type": "transcript.final", "text": "Stop", "language_code": "en-IN", "start_s": 1.2, "end_s": 1.5}
        await asyncio.sleep(0.08)

    async def fake_llm(messages):
        llm_calls.append(messages)
        yield "Returns are accepted within thirty days. "
        await asyncio.sleep(0.5)
        yield "STALE_AFTER_STOP"

    async def fake_tts(text):
        yield b"mp3"
        await asyncio.sleep(0.5)
        yield b"STALE_AUDIO"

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

    # "Stop" must cancel assistant AND must NOT invoke LLM a second time.
    assert len(llm_calls) == 1
    assert any(e["type"] == "interruption.triggered" for e in received)
    assert any(e["type"] == "assistant.cancelled" for e in received)
    assert all("STALE_AFTER_STOP" not in e.get("text", "") for e in received if e["type"] == "assistant.chunk")


def test_scenario_03_new_question_during_assistant_speech():
    dm = RuleBasedDialogueManager()
    decision = dm.classify(
        "What about express shipping?",
        state=ConversationState.ASSISTANT_SPEAKING,
        is_partial=False,
    )
    assert decision.category == "genuine_interruption"
    assert decision.should_interrupt is True
    assert decision.should_call_llm is True


def test_scenario_04_backchannel_does_not_interrupt_or_restart():
    dm = RuleBasedDialogueManager()
    for phrase in ("hmm", "Yeah", "okay", "uh-huh", "Right", "got it"):
        decision = dm.classify(phrase, state=ConversationState.ASSISTANT_SPEAKING, is_partial=False)
        assert decision.category == "backchannel", f"Failed on {phrase!r}"
        assert decision.should_interrupt is False
        assert decision.should_call_llm is False


def test_scenario_05_user_speaks_with_pauses_merges_incomplete_speech(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    llm_calls = []

    async def fake_events():
        yield {"type": "transcript.final", "text": "Can you check my order and", "language_code": "en-IN", "start_s": 0.0, "end_s": 1.0}
        await asyncio.sleep(0.02)
        yield {"type": "transcript.final", "text": "tell me when it ships?", "language_code": "en-IN", "start_s": 1.4, "end_s": 2.4}
        await asyncio.sleep(0.08)

    async def fake_llm(messages):
        llm_calls.append(messages)
        yield "It ships today."

    async def fake_tts(text):
        yield b"mp3"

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

    decisions = [e["category"] for e in received if e["type"] == "dialogue.decision"]
    assert decisions == ["incomplete_speech", "completed_query"]
    assert len(llm_calls) == 1
    assert llm_calls[0][-1]["content"] == "Can you check my order and tell me when it ships?"


@pytest.mark.anyio
async def test_scenario_06_background_speaker_ignored_when_speaker_detection_enabled():
    cfg = SpeakerDetectionConfig(enabled=True, mode="spectral_profile", similarity_threshold=0.92)
    detector = SpectralProfileSpeakerDetector(cfg)
    target_audio = _make_tone(200, amplitude=0.35, freq_hz=180.0)
    background_audio = _make_tone(200, amplitude=0.05, freq_hz=1200.0)

    detector.enroll_reference(target_audio)
    result = await detector.analyze(background_audio)
    assert result.enabled is True
    assert result.is_target_speaker is False
    assert result.label == "background"

    dm = RuleBasedDialogueManager()
    decision = dm.classify(
        "Hey pass me the salt",
        state=ConversationState.ASSISTANT_SPEAKING,
        speaker=result,
    )
    assert decision.category == "background_speech"
    assert decision.should_interrupt is False
    assert decision.should_call_llm is False


@pytest.mark.anyio
async def test_scenario_07_repeated_interruptions_are_safe_and_idempotent():
    sm = ConversationStateMachine(ConversationState.ASSISTANT_SPEAKING)
    tts_cancels = 0

    async def on_tts(gen_id: int, reason: str):
        nonlocal tts_cancels
        tts_cancels += 1

    ctrl = InterruptionController(sm, on_cancel_tts=on_tts)
    ctrl.start_generation()

    r1 = await ctrl.interrupt(reason="first")
    r2 = await ctrl.interrupt(reason="second_immediate")
    r3 = await ctrl.interrupt(reason="third_immediate")

    assert r1.interrupted is True
    assert r2.interrupted is False
    assert r3.interrupted is False
    assert tts_cancels == 1


@pytest.mark.anyio
async def test_scenario_08_interruption_while_llm_is_generating():
    sm = ConversationStateMachine(ConversationState.PROCESSING)
    cancelled = []

    async def on_llm(gen_id: int, reason: str):
        cancelled.append((gen_id, reason))

    ctrl = InterruptionController(sm, on_cancel_llm=on_llm)
    token = ctrl.start_generation()

    res = await ctrl.interrupt(reason="barge_in_during_llm")
    assert res.interrupted is True
    assert token.is_cancelled is True
    assert ctrl.is_generation_active(token.generation_id) is False
    assert len(cancelled) == 1


@pytest.mark.anyio
async def test_scenario_09_interruption_while_tts_is_streaming_blocks_stale_chunks():
    sm = ConversationStateMachine(ConversationState.ASSISTANT_SPEAKING)
    tts_cancelled = asyncio.Event()

    async def on_tts(gen_id: int, reason: str):
        tts_cancelled.set()

    ctrl = InterruptionController(sm, on_cancel_tts=on_tts)
    token = ctrl.start_generation()
    old_gen = token.generation_id

    sent_chunks = []

    async def fake_tts_sender():
        for i in range(10):
            if not ctrl.is_generation_active(old_gen):
                break
            sent_chunks.append(i)
            await asyncio.sleep(0.01)

    task = asyncio.create_task(fake_tts_sender())
    await asyncio.sleep(0.025)
    await ctrl.interrupt(reason="barge_in_during_tts")
    await task

    assert tts_cancelled.is_set()
    assert 0 < len(sent_chunks) < 10


def test_scenario_10_silence_after_vad_detection_returns_speech_end():
    cfg = VADConfig(sample_rate=16000, frame_duration_ms=20, min_speech_ms=60, silence_ms=100)
    vad = WebRTCVADProcessor(cfg, backend="energy_fallback")

    start_evts = vad.process_chunk(_make_tone(80, amplitude=0.25))
    assert any(e.event_type == "speech_start" for e in start_evts)
    assert vad.in_speech is True

    end_evts = vad.process_chunk(_make_silence(140))
    assert any(e.event_type == "speech_end" for e in end_evts)
    assert vad.in_speech is False


def test_scenario_11_short_noises_are_rejected_without_speech_start():
    cfg = VADConfig(sample_rate=16000, frame_duration_ms=20, min_speech_ms=120, silence_ms=200)
    vad = WebRTCVADProcessor(cfg, backend="energy_fallback")

    # 40ms click/cough burst (< 120ms minimum speech duration)
    events = vad.process_chunk(_make_tone(40, amplitude=0.35) + _make_silence(100))
    assert not any(e.event_type == "speech_start" for e in events)
    assert any(e.event_type == "noise_rejected" for e in events)
    assert vad.in_speech is False


@pytest.mark.anyio
async def test_scenario_12_user_speaks_immediately_after_tts_starts():
    sm = ConversationStateMachine(ConversationState.LISTENING)
    ctrl = InterruptionController(sm)

    token = ctrl.start_generation()
    sm.transition(ConversationState.PROCESSING, reason="llm", generation_id=token.generation_id)
    sm.transition(ConversationState.ASSISTANT_SPEAKING, reason="tts_start", generation_id=token.generation_id)

    immediate_speech = SpeechDetectionEvent(
        event_type="speech_start",
        timestamp_s=0.001,
        duration_ms=60,
        confidence=0.95,
        source="acoustic_vad",
    )
    # Raw VAD speech_start must NOT cancel active playback before dialogue classification.
    vad_res = await ctrl.handle_detection_event(immediate_speech)
    assert vad_res is None
    assert token.is_cancelled is False
    assert sm.state == ConversationState.ASSISTANT_SPEAKING

    # Once dialogue manager confirms genuine interruption, controller cancels immediately.
    res = await ctrl.interrupt(reason="final:genuine_interruption", next_state=ConversationState.USER_SPEAKING)
    assert res.interrupted is True
    assert token.is_cancelled is True
    assert sm.state == ConversationState.USER_SPEAKING
    assert res.cancel_latency_ms >= 0.0


def test_websocket_backchannel_with_vad_never_cancels_short_or_long(monkeypatch):
    """Short and long 'hmm', 'okay', or 'yes' during assistant speech must NOT cancel playback."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")

    llm_calls = []

    async def fake_events():
        yield {"type": "transcript.final", "text": "Tell me about my order", "language_code": "en-IN", "start_s": 0.0, "end_s": 1.0}
        await asyncio.sleep(0.03)
        # Backchannels (short and elongated) arrive while assistant is speaking
        for idx, phrase in enumerate(("hmm", "hmmm", "okay", "yes", "yeah okay")):
            yield {"type": "transcript.final", "text": phrase, "language_code": "en-IN", "start_s": 1.5 + idx, "end_s": 1.8 + idx}
            await asyncio.sleep(0.015)
        await asyncio.sleep(0.15)

    async def fake_llm(messages):
        llm_calls.append(messages)
        yield "Your order is packed. "
        await asyncio.sleep(0.08)
        yield "It arrives tomorrow."

    async def fake_tts(text):
        yield b"mp3-bytes"

    mock_sarvam = AsyncMock()
    mock_sarvam.connect = AsyncMock()
    mock_sarvam.send_audio = AsyncMock()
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
                    msg = ws.receive_json()
                except Exception:
                    break
                received.append(msg)
                if msg["type"] == "assistant.audio.start":
                    # Send long speech-like audio (> 1.5s) to prove duration alone never cancels.
                    ws.send_bytes(_make_tone(1800, amplitude=0.25))

    assert len(llm_calls) == 1
    assert not any(e["type"] == "interruption.soft_pause" for e in received)
    assert not any(e["type"] == "interruption.triggered" for e in received)
    assert not any(e["type"] == "assistant.cancelled" for e in received)
    assert any(e["type"] == "assistant.final" for e in received)
    backchannel_decisions = [
        e for e in received if e["type"] == "dialogue.decision" and e["category"] == "backchannel"
    ]
    assert len(backchannel_decisions) == 5


def test_websocket_partial_transcripts_do_not_cause_false_interruptions(monkeypatch):
    """Incomplete ASR partial transcripts must not cancel active assistant speech."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    llm_calls = []

    async def fake_events():
        yield {"type": "transcript.final", "text": "Tell me about shipping", "language_code": "en-IN", "start_s": 0.0, "end_s": 1.0}
        await asyncio.sleep(0.03)
        yield {"type": "transcript.partial", "text": "what about my", "language_code": "en-IN"}
        yield {"type": "transcript.partial", "text": "tell me about", "language_code": "en-IN"}
        yield {"type": "transcript.partial", "text": "okay yeah", "language_code": "en-IN"}
        await asyncio.sleep(0.15)

    async def fake_llm(messages):
        llm_calls.append(messages)
        yield "Standard shipping takes three days. "
        await asyncio.sleep(0.06)
        yield "Express takes one day."

    async def fake_tts(text):
        yield b"mp3-bytes"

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

    assert len(llm_calls) == 1
    assert not any(e["type"] == "interruption.triggered" for e in received)
    assert not any(e["type"] == "assistant.cancelled" for e in received)
    assert any(e["type"] == "assistant.final" for e in received)


def test_websocket_explicit_stop_partial_cancels_immediately_without_llm(monkeypatch):
    """Explicit 'stop' on partial transcript cancels immediately and does not invoke LLM."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    llm_calls = []

    async def fake_events():
        yield {"type": "transcript.final", "text": "Explain return policy", "language_code": "en-IN", "start_s": 0.0, "end_s": 1.0}
        await asyncio.sleep(0.03)
        yield {"type": "transcript.partial", "text": "stop", "language_code": "en-IN"}
        await asyncio.sleep(0.08)

    async def fake_llm(messages):
        llm_calls.append(messages)
        yield "You can return items within thirty days. "
        await asyncio.sleep(0.5)
        yield "STALE_AFTER_STOP"

    async def fake_tts(text):
        yield b"mp3-bytes"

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

    assert len(llm_calls) == 1
    assert any(e["type"] == "interruption.triggered" for e in received)
    assert any(e["type"] == "assistant.cancelled" for e in received)
    assert all("STALE_AFTER_STOP" not in e.get("text", "") for e in received if e["type"] == "assistant.chunk")


def test_websocket_genuine_new_request_interrupts_and_blocks_stale_audio(monkeypatch):
    """A genuine new final request cancels old TTS/LLM and drops stale audio chunks."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    llm_calls = []

    async def fake_events():
        yield {"type": "transcript.final", "text": "First question", "language_code": "en-IN", "start_s": 0.0, "end_s": 0.8}
        await asyncio.sleep(0.03)
        yield {"type": "transcript.final", "text": "Where is my refund?", "language_code": "en-IN", "start_s": 1.0, "end_s": 1.9}
        await asyncio.sleep(0.15)

    async def fake_llm(messages):
        llm_calls.append(messages)
        if len(llm_calls) == 1:
            yield "Old answer sentence one. "
            await asyncio.sleep(0.5)
            yield "Old stale sentence two."
        else:
            yield "Your refund is processing."

    async def fake_tts(text):
        if "Old" in text:
            yield b"old-audio-1"
            await asyncio.sleep(0.5)
            yield b"STALE_AUDIO"
        else:
            yield b"fresh-audio"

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

    assert len(llm_calls) == 2
    assert any(e["type"] == "interruption.triggered" and e["id"] == 1 for e in received)
    assert any(e["type"] == "assistant.cancelled" and e["id"] == 1 for e in received)
    # Turn 1 must not emit audio chunks after its cancellation event.
    cancelled_idx = next(i for i, e in enumerate(received) if e["type"] == "assistant.cancelled" and e["id"] == 1)
    stale_after_cancel = [
        e for e in received[cancelled_idx:]
        if e["type"] == "assistant.audio.chunk" and e["id"] == 1
    ]
    assert stale_after_cancel == []
    assert any(e["type"] == "assistant.final" and e["id"] == 2 for e in received)


def test_websocket_start_greeting_speaks_once_without_calling_llm(monkeypatch):
    """start_greeting emits and speaks a concise formal greeting once per session without LLM."""
    monkeypatch.setenv("SARVAM_API_KEY", "test-key")
    tts_texts = []
    llm_called = False

    async def fake_events():
        await asyncio.sleep(0.15)
        if False:
            yield {}

    async def fake_llm(messages):
        nonlocal llm_called
        llm_called = True
        yield "should not run"

    async def fake_tts(text):
        tts_texts.append(text)
        yield b"greeting-mp3"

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
            ws.send_json({"event": "start_greeting"})
            ws.send_json({"event": "start_greeting"})  # duplicate must be ignored
            while True:
                try:
                    received.append(ws.receive_json())
                except Exception:
                    break

    assert llm_called is False
    assert len(tts_texts) == 1
    assert tts_texts[0] == "Hey, I am Adam. How can I help you?"
    finals = [e for e in received if e["type"] == "assistant.final"]
    assert len(finals) == 1
    assert finals[0]["text"] == tts_texts[0]
    assert any(e["type"] == "assistant.audio.final" for e in received)

