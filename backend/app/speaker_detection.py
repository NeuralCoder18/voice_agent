"""Optional, modular Speaker Detection layer.

Kept completely decoupled from WebRTC VAD so that:
- Acoustic VAD can trigger immediate TTS cancellation without waiting on speaker ID.
- Speaker detection runs in parallel when enabled.
- A future pVAD or neural speaker-embedding model (e.g. ECAPA-TDNN / Resemblyzer)
  can implement `SpeakerDetector` or replace the entire speech-detection layer.
"""

from __future__ import annotations

import array
import logging
import math
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SpeakerDetectionResult:
    enabled: bool
    is_target_speaker: bool | None  # None = unknown / inconclusive
    confidence: float = 0.0  # 0.0..1.0
    label: str = "unknown"  # "target" | "background" | "unknown" | "disabled"


@dataclass(frozen=True)
class SpeakerDetectionConfig:
    enabled: bool = False
    mode: str = "disabled"  # "disabled" | "spectral_profile"
    similarity_threshold: float = 0.80
    sample_rate: int = 16000

    @classmethod
    def from_env(cls) -> "SpeakerDetectionConfig":
        raw_enabled = os.getenv("SPEAKER_DETECTION_ENABLED", "false").strip().lower()
        enabled = raw_enabled in {"1", "true", "yes", "on"}
        mode = os.getenv("SPEAKER_DETECTION_MODE", "disabled").strip().lower() or "disabled"
        if enabled and mode == "disabled":
            mode = "spectral_profile"
        threshold = float(os.getenv("SPEAKER_SIMILARITY_THRESHOLD", "0.80").strip() or "0.80")
        sample_rate = int(os.getenv("SARVAM_SAMPLE_RATE", "16000").strip() or "16000")
        return cls(
            enabled=enabled,
            mode=mode,
            similarity_threshold=max(0.0, min(1.0, threshold)),
            sample_rate=sample_rate,
        )


class SpeakerDetector(ABC):
    """Abstract interface for optional speaker verification / background-speaker filtering."""

    @property
    @abstractmethod
    def enabled(self) -> bool:
        """Whether speaker detection is active."""

    @abstractmethod
    async def analyze(self, pcm_bytes: bytes) -> SpeakerDetectionResult:
        """Analyze PCM16 mono audio and classify whether it matches the target user."""

    def enroll_reference(self, pcm_bytes: bytes) -> None:
        """Optionally enroll target user audio to build a voice profile."""

    def reset(self) -> None:
        """Reset any accumulated speaker profile/state."""


class DisabledSpeakerDetector(SpeakerDetector):
    """No-op detector used when speaker detection is disabled (default)."""

    @property
    def enabled(self) -> bool:
        return False

    async def analyze(self, pcm_bytes: bytes) -> SpeakerDetectionResult:
        return SpeakerDetectionResult(
            enabled=False,
            is_target_speaker=None,
            confidence=0.0,
            label="disabled",
        )


def _extract_energy_zcr_features(pcm_bytes: bytes) -> list[float]:
    """Extract a lightweight 4-D acoustic signature (RMS, ZCR, crest factor, diff ratio).

    Zero external ML dependencies / zero paid APIs. Suitable as a fast, modular
    placeholder for distinguishing loud/close target speech from distant or
    tonally distinct background voices once enrolled.
    """
    if len(pcm_bytes) < 4:
        return [0.0, 0.0, 0.0, 0.0]

    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = array.array("h")
    samples.frombytes(pcm_bytes[:usable])
    n = len(samples)
    if n < 2:
        return [0.0, 0.0, 0.0, 0.0]

    norm = [s / 32768.0 for s in samples]
    rms = math.sqrt(sum(x * x for x in norm) / n)
    peak = max(abs(x) for x in norm) or 1e-6
    crest = min(peak / max(rms, 1e-6), 10.0) / 10.0

    zero_crossings = 0
    diff_sum = 0.0
    prev = norm[0]
    for x in norm[1:]:
        if (x >= 0 > prev) or (x < 0 <= prev):
            zero_crossings += 1
        diff_sum += abs(x - prev)
        prev = x

    zcr = zero_crossings / (n - 1)
    diff_ratio = min((diff_sum / (n - 1)) / max(rms, 1e-6), 4.0) / 4.0
    return [min(rms * 5.0, 1.0), zcr, crest, diff_ratio]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


class SpectralProfileSpeakerDetector(SpeakerDetector):
    """Lightweight, dependency-free target-speaker matcher.

    Compares incoming audio feature vectors against an enrolled target profile
    (enrolled explicitly via `enroll_reference()` or lazily from the first
    confirmed user utterance).
    """

    def __init__(self, config: SpeakerDetectionConfig) -> None:
        self.config = config
        self._reference_profile: list[float] | None = None

    @property
    def enabled(self) -> bool:
        return True

    def enroll_reference(self, pcm_bytes: bytes) -> None:
        vec = _extract_energy_zcr_features(pcm_bytes)
        if vec[0] > 0.02:  # Ignore silence
            self._reference_profile = vec
            logger.info("Speaker profile enrolled (features=%s)", [round(v, 3) for v in vec])

    async def analyze(self, pcm_bytes: bytes) -> SpeakerDetectionResult:
        if not pcm_bytes:
            return SpeakerDetectionResult(
                enabled=True, is_target_speaker=None, confidence=0.0, label="unknown"
            )

        vec = _extract_energy_zcr_features(pcm_bytes)
        if vec[0] <= 0.02:
            return SpeakerDetectionResult(
                enabled=True, is_target_speaker=None, confidence=0.0, label="unknown"
            )

        if self._reference_profile is None:
            # First active utterance establishes the target user baseline.
            self._reference_profile = vec
            return SpeakerDetectionResult(
                enabled=True,
                is_target_speaker=True,
                confidence=1.0,
                label="target",
            )

        similarity = _cosine_similarity(vec, self._reference_profile)
        is_target = similarity >= self.config.similarity_threshold
        label = "target" if is_target else "background"
        logger.debug(
            "Speaker check: label=%s similarity=%.3f threshold=%.3f",
            label,
            similarity,
            self.config.similarity_threshold,
        )
        return SpeakerDetectionResult(
            enabled=True,
            is_target_speaker=is_target,
            confidence=similarity,
            label=label,
        )

    def reset(self) -> None:
        self._reference_profile = None


def create_speaker_detector(config: SpeakerDetectionConfig | None = None) -> SpeakerDetector:
    """Factory creating the configured optional SpeakerDetector."""
    cfg = config or SpeakerDetectionConfig.from_env()
    if cfg.enabled and cfg.mode == "spectral_profile":
        logger.info(
            "Speaker detection initialized: mode=spectral_profile threshold=%.2f",
            cfg.similarity_threshold,
        )
        return SpectralProfileSpeakerDetector(cfg)
    logger.info("Speaker detection disabled (set SPEAKER_DETECTION_ENABLED=true to enable)")
    return DisabledSpeakerDetector()
