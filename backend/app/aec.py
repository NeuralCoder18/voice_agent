"""Acoustic Echo Cancellation (AEC) interface and lightweight local processors.

AEC is intentionally kept separate from VAD and Speaker Detection so that:
- Browser WebRTC AEC (`echoCancellation: true`) remains the primary hardware/OS layer.
- A stronger backend AEC (e.g., WebRTC APM, SpeexDSP, RNNoise/DTLN) can be plugged in
  later without touching VAD, interruption control, or dialogue management.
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
class AECConfig:
    mode: str = "passthrough"  # "passthrough" | "energy_gate"
    sample_rate: int = 16000
    echo_attenuation_gain: float = 0.25
    echo_rms_threshold: float = 0.018

    @classmethod
    def from_env(cls) -> "AECConfig":
        mode = os.getenv("AEC_MODE", "passthrough").strip().lower() or "passthrough"
        if mode not in {"passthrough", "energy_gate"}:
            logger.warning("Unknown AEC_MODE=%r, falling back to 'passthrough'", mode)
            mode = "passthrough"

        sample_rate = int(os.getenv("SARVAM_SAMPLE_RATE", "16000").strip() or "16000")
        gain = float(os.getenv("AEC_ECHO_ATTENUATION_GAIN", "0.25").strip() or "0.25")
        rms_threshold = float(os.getenv("AEC_ECHO_RMS_THRESHOLD", "0.018").strip() or "0.018")
        return cls(
            mode=mode,
            sample_rate=sample_rate,
            echo_attenuation_gain=max(0.0, min(1.0, gain)),
            echo_rms_threshold=max(0.0, rms_threshold),
        )


class AECProcessor(ABC):
    """Abstract Acoustic Echo Cancellation processor operating on PCM16 mono audio."""

    @abstractmethod
    def process(self, pcm_bytes: bytes, *, playback_active: bool = False) -> bytes:
        """Process incoming microphone PCM16 bytes and return echo-reduced PCM16 bytes."""

    def reset(self) -> None:
        """Reset any internal filter state."""


class PassthroughAEC(AECProcessor):
    """No-op backend AEC when browser WebRTC echoCancellation handles echo removal."""

    def process(self, pcm_bytes: bytes, *, playback_active: bool = False) -> bytes:
        return pcm_bytes


class EnergyGateAEC(AECProcessor):
    """Lightweight residual-echo attenuator for playback-active frames.

    NOTE: This is NOT a full adaptive filter (NLMS/WebRTC APM). It relies on the
    browser's built-in AEC (`echoCancellation: true`) for linear echo removal and
    gently attenuates very low-energy residual echo frames while the assistant is
    speaking, leaving louder double-talk (genuine user speech) untouched.
    """

    def __init__(self, config: AECConfig) -> None:
        self.config = config

    @staticmethod
    def _compute_rms(pcm_bytes: bytes) -> float:
        if len(pcm_bytes) < 2:
            return 0.0
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        samples = array.array("h")
        samples.frombytes(pcm_bytes[:usable])
        if not samples:
            return 0.0
        sum_sq = sum((s / 32768.0) ** 2 for s in samples)
        return math.sqrt(sum_sq / len(samples))

    @staticmethod
    def _scale_pcm(pcm_bytes: bytes, gain: float) -> bytes:
        if len(pcm_bytes) < 2:
            return pcm_bytes
        usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
        samples = array.array("h")
        samples.frombytes(pcm_bytes[:usable])
        for i, s in enumerate(samples):
            val = int(round(s * gain))
            samples[i] = max(-32768, min(32767, val))
        out = samples.tobytes()
        if usable < len(pcm_bytes):
            out += pcm_bytes[usable:]
        return out

    def process(self, pcm_bytes: bytes, *, playback_active: bool = False) -> bytes:
        if not playback_active or not pcm_bytes:
            return pcm_bytes
        rms = self._compute_rms(pcm_bytes)
        if rms < self.config.echo_rms_threshold:
            return self._scale_pcm(pcm_bytes, self.config.echo_attenuation_gain)
        return pcm_bytes


def create_aec_processor(config: AECConfig | None = None) -> AECProcessor:
    """Factory creating the configured AEC processor."""
    cfg = config or AECConfig.from_env()
    if cfg.mode == "energy_gate":
        logger.info("AEC initialized: mode=energy_gate threshold=%.4f gain=%.2f", cfg.echo_rms_threshold, cfg.echo_attenuation_gain)
        return EnergyGateAEC(cfg)
    logger.info("AEC initialized: mode=passthrough (relying on browser echoCancellation)")
    return PassthroughAEC()
