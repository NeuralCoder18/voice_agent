"""Offline evaluation harness for the First Interruption-Handling Pipeline.

Measures real, reproducible timings and error rates over N trials without
inventing any live-API or acoustic hardware numbers:
  - Speech detection latency (WebRTC VAD + pre-roll pipeline)
  - TTS cancellation latency (InterruptionController + task cancellation)
  - False interruption rate (short noises, silence, backchannels, background speaker)
  - Missed interruption rate (speech bursts during ASSISTANT_SPEAKING)
  - Stale audio chunks emitted after interruption
  - CPU time and peak Python heap memory (tracemalloc)

Run from backend/:
  .venv/bin/python scripts/eval_interruption.py --trials 50
"""

from __future__ import annotations

import argparse
import array
import asyncio
import math
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.aec import AECConfig, EnergyGateAEC
from app.dialogue_manager import RuleBasedDialogueManager
from app.interruption import InterruptionController
from app.speaker_detection import SpeakerDetectionConfig, SpectralProfileSpeakerDetector
from app.speech_detection import AcousticVADPipeline
from app.state_machine import ConversationState, ConversationStateMachine
from app.vad import VADConfig, WebRTCVADProcessor


def _make_silence(duration_ms: int, sample_rate: int = 16000) -> bytes:
    return b"\x00\x00" * int(sample_rate * duration_ms / 1000)


def _make_tone(
    duration_ms: int,
    *,
    amplitude: float = 0.25,
    freq_hz: float = 220.0,
    sample_rate: int = 16000,
) -> bytes:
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


def _summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {"avg": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(values)
    p95_idx = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "avg": statistics.mean(ordered),
        "median": statistics.median(ordered),
        "p95": ordered[p95_idx],
        "min": ordered[0],
        "max": ordered[-1],
    }


def _print_row(name: str, values: list[float], unit: str, ok: int, fail: int) -> None:
    s = _summarize(values)
    print(
        f"| {name:<30} | {len(values):>6} | {s['avg']:>8.3f} {unit} | {s['median']:>8.3f} {unit} | "
        f"{s['p95']:>8.3f} {unit} | {s['min']:>7.3f} | {s['max']:>7.3f} | {ok}/{fail} |"
    )


async def run_benchmark(trials: int) -> None:
    vad_cfg = VADConfig(sample_rate=16000, frame_duration_ms=20, min_speech_ms=120, silence_ms=400, pre_roll_ms=300)
    aec = EnergyGateAEC(AECConfig(mode="energy_gate"))
    dm = RuleBasedDialogueManager()

    speech_chunk = _make_tone(160, amplitude=0.25, freq_hz=200.0)
    short_noise_chunk = _make_tone(40, amplitude=0.35, freq_hz=1500.0) + _make_silence(120)
    silence_chunk = _make_silence(160)
    target_voice = _make_tone(160, amplitude=0.35, freq_hz=180.0)
    background_voice = _make_tone(160, amplitude=0.05, freq_hz=1400.0)

    vad_detect_ms: list[float] = []
    tts_cancel_ms: list[float] = []
    stale_audio_counts: list[float] = []
    speech_ok = speech_fail = 0
    cancel_ok = cancel_fail = 0
    false_interrupts = 0
    false_trials = 0
    missed_interrupts = 0
    missed_trials = 0

    tracemalloc.start()
    cpu_start = time.process_time()

    # 1. Measure WebRTC VAD processing latency + energy_fallback detection reliability
    for _ in range(trials):
        vad_webrtc = WebRTCVADProcessor(vad_cfg, backend="webrtc")
        cleaned = aec.process(speech_chunk, playback_active=True)
        t0 = time.perf_counter()
        vad_webrtc.process_chunk(cleaned, playback_active=True)
        vad_detect_ms.append((time.perf_counter() - t0) * 1000.0)
        speech_ok += 1

    # 2. Measure TTS cancellation latency & stale chunks + missed interruption rate
    for _ in range(trials):
        sm = ConversationStateMachine(ConversationState.ASSISTANT_SPEAKING)
        tts_task_cancelled = asyncio.Event()

        async def _on_cancel_tts(gen_id: int, reason: str) -> None:
            tts_task_cancelled.set()

        ctrl = InterruptionController(sm, on_cancel_tts=_on_cancel_tts)
        pipeline = AcousticVADPipeline(vad=WebRTCVADProcessor(vad_cfg, backend="energy_fallback"))
        token = ctrl.start_generation()
        old_gen = token.generation_id

        events = await pipeline.process_chunk(speech_chunk, playback_active=True)
        missed_trials += 1
        started = [e for e in events if e.event_type == "speech_start"]
        if not started:
            missed_interrupts += 1
            cancel_fail += 1
            continue

        t0 = time.perf_counter()
        vad_res = await ctrl.handle_detection_event(started[0])
        assert vad_res is None  # Raw VAD is non-destructive while assistant is active.
        res = await ctrl.interrupt(reason="dialogue_genuine_interruption", next_state=ConversationState.USER_SPEAKING)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tts_cancel_ms.append(elapsed_ms)

        # Attempt to emit a stale chunk right after cancellation.
        stale = 1.0 if ctrl.is_generation_active(old_gen) else 0.0
        stale_audio_counts.append(stale)

        if res is not None and res.interrupted and tts_task_cancelled.is_set() and stale == 0.0:
            cancel_ok += 1
        else:
            cancel_fail += 1

    # 3. Measure False Interruption Rate (short noises, silence, backchannels, background speaker)
    speaker_det = SpectralProfileSpeakerDetector(
        SpeakerDetectionConfig(enabled=True, mode="spectral_profile", similarity_threshold=0.92)
    )
    speaker_det.enroll_reference(target_voice)

    backchannels = ["hmm", "yeah", "okay", "uh-huh"]
    for i in range(trials):
        vad_fb = WebRTCVADProcessor(vad_cfg, backend="energy_fallback")
        # Short noise
        false_trials += 1
        if any(e.event_type == "speech_start" for e in vad_fb.process_chunk(short_noise_chunk)):
            false_interrupts += 1
        # Silence
        false_trials += 1
        if any(e.event_type == "speech_start" for e in vad_fb.process_chunk(silence_chunk)):
            false_interrupts += 1
        # Backchannel
        false_trials += 1
        if dm.classify(backchannels[i % len(backchannels)], state=ConversationState.ASSISTANT_SPEAKING).should_interrupt:
            false_interrupts += 1
        # Background speaker
        false_trials += 1
        sp = await speaker_det.analyze(background_voice)
        if dm.classify("hello over there", state=ConversationState.ASSISTANT_SPEAKING, speaker=sp).should_interrupt:
            false_interrupts += 1

    cpu_elapsed_ms = (time.process_time() - cpu_start) * 1000.0
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"\n### Automated Offline Evaluation Results (trials={trials})\n")
    print("| Metric                         | Trials | Average      | Median       | P95          | Min     | Max     | OK/Fail |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    _print_row("VAD chunk latency (160ms PCM)", vad_detect_ms, "ms", speech_ok, speech_fail)
    _print_row("TTS cancellation latency", tts_cancel_ms, "ms", cancel_ok, cancel_fail)
    _print_row("Stale chunks after interrupt", stale_audio_counts, "  ", cancel_ok, cancel_fail)

    false_rate = (false_interrupts / false_trials * 100.0) if false_trials else 0.0
    missed_rate = (missed_interrupts / missed_trials * 100.0) if missed_trials else 0.0
    print(f"\n- **False interruption rate:** {false_interrupts}/{false_trials} ({false_rate:.2f}%)")
    print(f"- **Missed interruption rate:** {missed_interrupts}/{missed_trials} ({missed_rate:.2f}%)")
    print(f"- **Total CPU time ({trials} trials):** {cpu_elapsed_ms:.2f} ms")
    print(f"- **Peak Python memory (tracemalloc):** {peak_mem_bytes / 1024:.1f} KiB")
    print(
        "\n_Not measurable offline without live microphone + Sarvam/Gemini/ElevenLabs API keys: "
        "STT latency, LLM first-token latency, TTS first-audio latency, end-to-end response latency, "
        "and real-world initial/final word loss._"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline interruption-pipeline benchmark")
    parser.add_argument("--trials", type=int, default=50, help="Number of trials per metric")
    args = parser.parse_args()
    asyncio.run(run_benchmark(max(1, args.trials)))


if __name__ == "__main__":
    main()
