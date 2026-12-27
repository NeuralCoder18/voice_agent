"""Common speech-detection interface (pVAD-ready abstraction layer).

Both the Interruption Controller and the WebSocket pipeline depend ONLY on
`SpeechDetector` and `SpeechDetectionEvent`.

To replace WebRTC VAD + optional Speaker Detection with pVAD in the future:
  1. Create a class implementing `SpeechDetector` (e.g. `PVADSpeechDetector`).
  2. Return it from `create_speech_detector()`.
  3. Keep AEC, InterruptionController, DialogueManager, STT, LLM, and TTS unchanged.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

from app.speaker_detection import (
    SpeakerDetectionConfig,
    SpeakerDetectionResult,
    SpeakerDetector,
    create_speaker_detector,
)
from app.vad import VADConfig, VADEvent, WebRTCVADProcessor

logger = logging.getLogger(__name__)

SpeechEventType = Literal[
    "speech_start",
    "speech_frame",
    "speech_end",
    "speaker_update",
    "noise_rejected",
]


@dataclass(frozen=True)
class SpeechDetectionEvent:
    """Normalized speech-detection event emitted by any SpeechDetector backend."""

    event_type: SpeechEventType
    timestamp_s: float
    duration_ms: float = 0.0
    confidence: float = 0.0
    rms: float = 0.0
    pre_roll_audio: bytes = field(default=b"", repr=False)
    speaker: SpeakerDetectionResult | None = None
    source: str = "acoustic_vad"


class SpeechDetector(ABC):
    """Replaceable speech-detection interface (current: WebRTC VAD + optional Speaker ID; future: pVAD)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the active speech-detection backend."""

    @abstractmethod
    async def process_chunk(
        self,
        pcm_bytes: bytes,
        *,
        playback_active: bool = False,
        timestamp_s: float | None = None,
    ) -> list[SpeechDetectionEvent]:
        """Analyze one PCM16 audio chunk and return normalized detection events."""

    @abstractmethod
    def get_preroll_audio(self) -> bytes:
        """Return currently buffered pre-roll audio without clearing."""

    @abstractmethod
    def flush_preroll_audio(self) -> bytes:
        """Return and clear currently buffered pre-roll audio."""

    @abstractmethod
    def reset(self) -> None:
        """Reset all internal buffers and detection state."""


class AcousticVADPipeline(SpeechDetector):
    """First-pipeline implementation: Acoustic WebRTC VAD + optional parallel Speaker Detection.

    Crucial guarantee:
      Acoustic VAD events (`speech_start`, `speech_frame`, `speech_end`, `noise_rejected`)
      are returned immediately without waiting unnecessarily for speaker verification
      when speaker detection runs in parallel.
    """

    def __init__(
        self,
        vad: WebRTCVADProcessor | None = None,
        speaker_detector: SpeakerDetector | None = None,
    ) -> None:
        self._vad = vad or WebRTCVADProcessor()
        self._speaker = speaker_detector or create_speaker_detector()
        self._last_speaker: SpeakerDetectionResult | None = None

    @property
    def name(self) -> str:
        sp = "with_speaker_id" if self._speaker.enabled else "vad_only"
        return f"acoustic_{self._vad.backend_name}_{sp}"

    @property
    def last_speaker_result(self) -> SpeakerDetectionResult | None:
        return self._last_speaker

    @property
    def speaker_detector(self) -> SpeakerDetector:
        return self._speaker

    def enroll_target_speaker(self, pcm_bytes: bytes) -> None:
        self._speaker.enroll_reference(pcm_bytes)

    async def process_chunk(
        self,
        pcm_bytes: bytes,
        *,
        playback_active: bool = False,
        timestamp_s: float | None = None,
    ) -> list[SpeechDetectionEvent]:
        if not pcm_bytes:
            return []

        async def _run_vad() -> list[VADEvent]:
            return self._vad.process_chunk(
                pcm_bytes,
                playback_active=playback_active,
                timestamp_s=timestamp_s,
            )

        if not self._speaker.enabled:
            vad_events = await _run_vad()
            return [self._wrap_vad_event(evt, speaker=None) for evt in vad_events]

        # Run Acoustic VAD and Speaker Detection in parallel so neither stalls the other.
        vad_task = asyncio.create_task(_run_vad())
        speaker_task = asyncio.create_task(self._speaker.analyze(pcm_bytes))

        vad_events = await vad_task

        # Do NOT block interruption-critical speech_start waiting on a slow speaker detector.
        speaker_result: SpeakerDetectionResult | None = None
        if speaker_task.done():
            try:
                speaker_result = speaker_task.result()
                self._last_speaker = speaker_result
            except Exception as exc:
                logger.warning("Speaker detection failed (ignored): %s", exc)
        else:
            # Let speaker task finish in the background and update cached result.
            def _on_speaker_done(task: asyncio.Task[SpeakerDetectionResult]) -> None:
                try:
                    self._last_speaker = task.result()
                except Exception as exc:
                    logger.warning("Background speaker detection failed: %s", exc)

            speaker_task.add_done_callback(_on_speaker_done)
            speaker_result = self._last_speaker

        wrapped = [self._wrap_vad_event(evt, speaker=speaker_result) for evt in vad_events]

        if not vad_events and speaker_result is not None and speaker_result.enabled:
            wrapped.append(
                SpeechDetectionEvent(
                    event_type="speaker_update",
                    timestamp_s=timestamp_s or 0.0,
                    confidence=speaker_result.confidence,
                    speaker=speaker_result,
                    source="speaker_detection",
                )
            )

        return wrapped

    @staticmethod
    def _wrap_vad_event(
        evt: VADEvent, speaker: SpeakerDetectionResult | None
    ) -> SpeechDetectionEvent:
        return SpeechDetectionEvent(
            event_type=evt.event_type,
            timestamp_s=evt.timestamp_s,
            duration_ms=evt.duration_ms,
            confidence=evt.confidence,
            rms=evt.rms,
            pre_roll_audio=evt.pre_roll_audio,
            speaker=speaker,
            source="acoustic_vad",
        )

    def get_preroll_audio(self) -> bytes:
        return self._vad.get_preroll_audio()

    def flush_preroll_audio(self) -> bytes:
        return self._vad.flush_preroll_audio()

    def reset(self) -> None:
        self._vad.reset()
        self._speaker.reset()
        self._last_speaker = None


def create_speech_detector(
    vad_config: VADConfig | None = None,
    speaker_config: SpeakerDetectionConfig | None = None,
) -> SpeechDetector:
    """Factory returning the configured SpeechDetector implementation.

    To swap in pVAD in the future, branch here (e.g. on `SPEECH_DETECTOR_MODE=pvad`)
    and return the new `SpeechDetector` subclass. Do not run both simultaneously.
    """
    vad = WebRTCVADProcessor(vad_config)
    speaker = create_speaker_detector(speaker_config)
    detector = AcousticVADPipeline(vad=vad, speaker_detector=speaker)
    logger.info("Speech detector initialized: %s", detector.name)
    return detector
