"""Acoustic Voice Activity Detection (WebRTC VAD) with pre-roll buffering.

Processes mono 16-bit signed PCM audio (`linear16`) at 8,000 / 16,000 / 32,000 / 48,000 Hz
using fixed 10, 20, or 30 ms frames. Emits structured VAD events with:
- configurable aggressiveness (0-3) and energy gate threshold
- minimum speech duration before confirming speech_start (rejects short noises)
- configurable silence duration before emitting speech_end
- pre-roll ring buffer to preserve the beginning of user utterances
"""

from __future__ import annotations

import array
import logging
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

logger = logging.getLogger(__name__)

try:
    import webrtcvad  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback only if dependency is missing
    webrtcvad = None

VALID_SAMPLE_RATES = {8000, 16000, 32000, 48000}
VALID_FRAME_DURATIONS_MS = {10, 20, 30}

VADEventType = Literal["speech_start", "speech_frame", "speech_end", "noise_rejected"]


@dataclass(frozen=True)
class VADConfig:
    sample_rate: int = 16000
    frame_duration_ms: int = 20
    aggressiveness: int = 2  # 0 (least aggressive) .. 3 (most aggressive)
    rms_threshold: float = 0.008  # secondary energy floor (0..1 normalized PCM)
    min_speech_ms: int = 120  # consecutive speech needed to confirm speech_start
    silence_ms: int = 500  # consecutive silence needed to emit speech_end
    pre_roll_ms: int = 300  # pre-roll audio preserved before speech_start
    playback_rms_boost: float = 1.5  # slightly stricter energy threshold while TTS plays

    def __post_init__(self) -> None:
        if self.sample_rate not in VALID_SAMPLE_RATES:
            raise ValueError(
                f"Unsupported VAD sample_rate={self.sample_rate}. Must be one of {sorted(VALID_SAMPLE_RATES)}."
            )
        if self.frame_duration_ms not in VALID_FRAME_DURATIONS_MS:
            raise ValueError(
                f"Unsupported VAD frame_duration_ms={self.frame_duration_ms}. "
                f"Must be one of {sorted(VALID_FRAME_DURATIONS_MS)}."
            )
        if not 0 <= self.aggressiveness <= 3:
            raise ValueError(f"VAD aggressiveness must be 0..3, got {self.aggressiveness}.")

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_duration_ms / 1000)

    @property
    def frame_bytes(self) -> int:
        return self.frame_samples * 2  # linear16 = 2 bytes/sample

    @property
    def min_speech_frames(self) -> int:
        return max(1, math.ceil(self.min_speech_ms / self.frame_duration_ms))

    @property
    def silence_frames(self) -> int:
        return max(1, math.ceil(self.silence_ms / self.frame_duration_ms))

    @property
    def pre_roll_frames(self) -> int:
        return max(0, math.ceil(self.pre_roll_ms / self.frame_duration_ms))

    @classmethod
    def from_env(cls) -> "VADConfig":
        return cls(
            sample_rate=int(os.getenv("SARVAM_SAMPLE_RATE", "16000").strip() or "16000"),
            frame_duration_ms=int(os.getenv("VAD_FRAME_DURATION_MS", "20").strip() or "20"),
            aggressiveness=int(os.getenv("VAD_AGGRESSIVENESS", "2").strip() or "2"),
            rms_threshold=float(os.getenv("VAD_RMS_THRESHOLD", "0.008").strip() or "0.008"),
            min_speech_ms=int(os.getenv("VAD_MIN_SPEECH_MS", "120").strip() or "120"),
            silence_ms=int(os.getenv("VAD_SILENCE_MS", "500").strip() or "500"),
            pre_roll_ms=int(os.getenv("VAD_PRE_ROLL_MS", "300").strip() or "300"),
            playback_rms_boost=float(os.getenv("VAD_PLAYBACK_RMS_BOOST", "1.5").strip() or "1.5"),
        )


@dataclass(frozen=True)
class VADEvent:
    event_type: VADEventType
    timestamp_s: float
    duration_ms: float = 0.0
    rms: float = 0.0
    confidence: float = 0.0
    pre_roll_audio: bytes = field(default=b"", repr=False)


def compute_pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute normalized RMS energy [0.0, 1.0] for little-endian Int16 PCM."""
    if len(pcm_bytes) < 2:
        return 0.0
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    if not samples:
        return 0.0
    mean_sq = sum((s / 32768.0) ** 2 for s in samples) / len(samples)
    return math.sqrt(mean_sq)


class WebRTCVADProcessor:
    """Streaming WebRTC VAD with hysteresis, short-noise rejection, and pre-roll buffer."""

    def __init__(self, config: VADConfig | None = None, *, backend: str = "auto") -> None:
        self.config = config or VADConfig.from_env()
        self._frame_bytes = self.config.frame_bytes
        self._remainder = bytearray()

        if backend == "auto":
            self._backend = "webrtc" if webrtcvad is not None else "energy_fallback"
        else:
            self._backend = backend

        if self._backend == "webrtc":
            if webrtcvad is None:
                raise RuntimeError(
                    "webrtcvad is not installed. Install `webrtcvad-wheels` in backend/.venv."
                )
            self._vad = webrtcvad.Vad(self.config.aggressiveness)
        else:
            self._vad = None
            if webrtcvad is None:
                logger.warning("WebRTC VAD unavailable; using energy-only fallback backend.")

        self._pre_roll: deque[bytes] = deque(maxlen=self.config.pre_roll_frames)
        self._pending_speech_frames: list[bytes] = []
        self._in_speech = False
        self._consecutive_speech = 0
        self._consecutive_silence = 0
        self._speech_frames_total = 0

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def _is_frame_speech(self, frame: bytes, *, playback_active: bool) -> tuple[bool, float]:
        rms = compute_pcm16_rms(frame)
        threshold = self.config.rms_threshold * (
            self.config.playback_rms_boost if playback_active else 1.0
        )
        if rms < threshold:
            return False, rms

        if self._vad is not None:
            is_speech = bool(self._vad.is_speech(frame, self.config.sample_rate))
            return is_speech, rms

        # Energy-only fallback (when explicitly requested or webrtcvad missing).
        return True, rms

    def process_chunk(
        self,
        pcm_bytes: bytes,
        *,
        playback_active: bool = False,
        timestamp_s: float | None = None,
    ) -> list[VADEvent]:
        """Feed arbitrary-sized PCM16 bytes and return any emitted VAD events."""
        if not pcm_bytes:
            return []

        now = timestamp_s if timestamp_s is not None else time.monotonic()
        self._remainder.extend(pcm_bytes)
        events: list[VADEvent] = []

        while len(self._remainder) >= self._frame_bytes:
            frame = bytes(self._remainder[: self._frame_bytes])
            del self._remainder[: self._frame_bytes]

            is_speech, rms = self._is_frame_speech(frame, playback_active=playback_active)

            if not self._in_speech:
                if is_speech:
                    self._consecutive_speech += 1
                    self._pending_speech_frames.append(frame)

                    if self._consecutive_speech >= self.config.min_speech_frames:
                        self._in_speech = True
                        self._consecutive_silence = 0
                        self._speech_frames_total = self._consecutive_speech

                        pre_roll_bytes = b"".join(self._pre_roll) + b"".join(
                            self._pending_speech_frames
                        )
                        self._pre_roll.clear()
                        self._pending_speech_frames.clear()

                        duration_ms = self._speech_frames_total * self.config.frame_duration_ms
                        confidence = min(1.0, max(0.5, rms / max(self.config.rms_threshold * 4, 1e-6)))
                        logger.info(
                            "VAD speech_start: backend=%s duration_ms=%.0f rms=%.4f pre_roll_bytes=%d playback=%s",
                            self._backend,
                            duration_ms,
                            rms,
                            len(pre_roll_bytes),
                            playback_active,
                        )
                        events.append(
                            VADEvent(
                                event_type="speech_start",
                                timestamp_s=now,
                                duration_ms=duration_ms,
                                rms=rms,
                                confidence=confidence,
                                pre_roll_audio=pre_roll_bytes,
                            )
                        )
                else:
                    if self._consecutive_speech > 0:
                        rejected_ms = self._consecutive_speech * self.config.frame_duration_ms
                        logger.debug(
                            "VAD noise_rejected: duration_ms=%.0f min_speech_ms=%d rms=%.4f",
                            rejected_ms,
                            self.config.min_speech_ms,
                            rms,
                        )
                        events.append(
                            VADEvent(
                                event_type="noise_rejected",
                                timestamp_s=now,
                                duration_ms=rejected_ms,
                                rms=rms,
                            )
                        )
                        for pending in self._pending_speech_frames:
                            self._pre_roll.append(pending)
                        self._pending_speech_frames.clear()
                        self._consecutive_speech = 0

                    self._pre_roll.append(frame)
            else:
                self._speech_frames_total += 1
                if is_speech:
                    self._consecutive_silence = 0
                    events.append(
                        VADEvent(
                            event_type="speech_frame",
                            timestamp_s=now,
                            duration_ms=self._speech_frames_total * self.config.frame_duration_ms,
                            rms=rms,
                            confidence=1.0,
                        )
                    )
                else:
                    self._consecutive_silence += 1
                    if self._consecutive_silence >= self.config.silence_frames:
                        total_ms = self._speech_frames_total * self.config.frame_duration_ms
                        logger.info(
                            "VAD speech_end: duration_ms=%.0f silence_ms=%d",
                            total_ms,
                            self.config.silence_ms,
                        )
                        events.append(
                            VADEvent(
                                event_type="speech_end",
                                timestamp_s=now,
                                duration_ms=total_ms,
                                rms=rms,
                            )
                        )
                        self._in_speech = False
                        self._consecutive_speech = 0
                        self._consecutive_silence = 0
                        self._speech_frames_total = 0
                        self._pre_roll.append(frame)

        return events

    def get_preroll_audio(self) -> bytes:
        """Return buffered pre-roll PCM bytes without clearing."""
        return b"".join(self._pre_roll)

    def flush_preroll_audio(self) -> bytes:
        """Return and clear buffered pre-roll PCM bytes."""
        data = b"".join(self._pre_roll)
        self._pre_roll.clear()
        return data

    def reset(self) -> None:
        self._remainder.clear()
        self._pre_roll.clear()
        self._pending_speech_frames.clear()
        self._in_speech = False
        self._consecutive_speech = 0
        self._consecutive_silence = 0
        self._speech_frames_total = 0
