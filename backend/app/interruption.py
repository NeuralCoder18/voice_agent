"""VAD-independent Interruption Controller with generation IDs and cancellation tokens.

Coordinates:
- Cancelling TTS first, invalidating the old generation, then cancelling outdated LLM generations
- Dropping stale TTS/LLM chunks via generation IDs & CancellationToken
- Safe handling of repeated / concurrent interruptions
- Non-destructive raw VAD handling (speech_start begins capture without cancelling playback;
  interruption authority rests with the dialogue-management layer / explicit user commands)
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from app.speech_detection import SpeechDetectionEvent
from app.state_machine import ConversationState, ConversationStateMachine

logger = logging.getLogger(__name__)


class CancellationToken:
    """Cooperative cancellation token scoped to a single assistant turn/generation."""

    def __init__(self, generation_id: int) -> None:
        self.generation_id = generation_id
        self._cancelled = False
        self._reason: str | None = None
        self._event = asyncio.Event()

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    @property
    def reason(self) -> str | None:
        return self._reason

    def cancel(self, reason: str = "interrupted") -> None:
        if not self._cancelled:
            self._cancelled = True
            self._reason = reason
            self._event.set()

    async def wait(self) -> None:
        await self._event.wait()


@dataclass(frozen=True)
class InterruptionResult:
    interrupted: bool
    cancelled_generation_id: int
    new_generation_id: int
    reason: str
    cancel_latency_ms: float


CancelCallback = Callable[[int, str], Awaitable[None]]


class InterruptionController:
    """Controls assistant interruption independently of any specific VAD implementation.

    Consumes only normalized `SpeechDetectionEvent` objects from `SpeechDetector`
    or explicit user commands ("stop", button press, new transcript, disconnect).
    """

    def __init__(
        self,
        state_machine: ConversationStateMachine,
        *,
        on_cancel_tts: CancelCallback | None = None,
        on_cancel_llm: CancelCallback | None = None,
    ) -> None:
        self._sm = state_machine
        self._on_cancel_tts = on_cancel_tts
        self._on_cancel_llm = on_cancel_llm
        self._generation_counter = 0
        self._active_generation_id = 0
        self._active_token: CancellationToken | None = None
        self._interruption_count = 0
        self._cancel_lock = asyncio.Lock()

    @property
    def active_generation_id(self) -> int:
        return self._active_generation_id

    @property
    def active_token(self) -> CancellationToken | None:
        return self._active_token

    @property
    def interruption_count(self) -> int:
        return self._interruption_count

    def is_generation_active(self, generation_id: int) -> bool:
        return (
            generation_id == self._active_generation_id
            and self._active_token is not None
            and not self._active_token.is_cancelled
        )

    def start_generation(self) -> CancellationToken:
        """Issue a new generation ID and fresh CancellationToken for an assistant turn."""
        self._generation_counter += 1
        gen_id = self._generation_counter
        token = CancellationToken(generation_id=gen_id)
        self._active_generation_id = gen_id
        self._active_token = token
        return token

    async def interrupt(
        self,
        *,
        reason: str = "user_speech",
        next_state: ConversationState = ConversationState.USER_SPEAKING,
        only_if_active: bool = True,
    ) -> InterruptionResult:
        """Immediately invalidate the active generation and cancel TTS + LLM tasks.

        Idempotent and safe under repeated/concurrent calls.
        """
        started_at = time.perf_counter()

        async with self._cancel_lock:
            has_active_token = self._active_token is not None and not self._active_token.is_cancelled
            assistant_active = self._sm.is_assistant_active or has_active_token

            if only_if_active and not assistant_active:
                return InterruptionResult(
                    interrupted=False,
                    cancelled_generation_id=0,
                    new_generation_id=self._active_generation_id,
                    reason=reason,
                    cancel_latency_ms=0.0,
                )

            cancelled_id = self._active_generation_id
            if self._active_token is not None:
                self._active_token.cancel(reason=reason)

            # Advance generation ID immediately so any in-flight chunks are dropped instantly.
            self._generation_counter += 1
            self._active_generation_id = self._generation_counter
            self._active_token = None
            self._interruption_count += 1

            self._sm.transition(
                ConversationState.INTERRUPTED,
                reason=reason,
                generation_id=cancelled_id,
            )

            # Cancel TTS FIRST for lowest perceived playback stop latency.
            if self._on_cancel_tts is not None:
                await self._on_cancel_tts(cancelled_id, reason)

            cancel_latency_ms = (time.perf_counter() - started_at) * 1000.0
            logger.info(
                "Interruption executed: cancelled_gen=%d new_gen=%d reason=%s tts_cancel_ms=%.3f",
                cancelled_id,
                self._active_generation_id,
                reason,
                cancel_latency_ms,
            )

            if self._on_cancel_llm is not None:
                await self._on_cancel_llm(cancelled_id, reason)

            if next_state != ConversationState.INTERRUPTED:
                self._sm.transition(
                    next_state,
                    reason=f"post_interrupt:{reason}",
                    generation_id=self._active_generation_id,
                )

            return InterruptionResult(
                interrupted=True,
                cancelled_generation_id=cancelled_id,
                new_generation_id=self._active_generation_id,
                reason=reason,
                cancel_latency_ms=cancel_latency_ms,
            )

    async def handle_detection_event(self, event: SpeechDetectionEvent) -> InterruptionResult | None:
        """React to a normalized SpeechDetectionEvent from any SpeechDetector backend."""
        if event.event_type == "noise_rejected":
            logger.debug("Ignoring rejected short noise (duration_ms=%.0f)", event.duration_ms)
            return None

        if event.event_type == "speaker_update":
            return None

        if event.event_type == "speech_start":
            # Keep speaker detection filtering for confidently identified background speakers.
            if (
                event.speaker is not None
                and event.speaker.enabled
                and event.speaker.is_target_speaker is False
            ):
                logger.info(
                    "Background speaker ignored on speech_start (confidence=%.2f)",
                    event.speaker.confidence,
                )
                return None

            # Raw VAD speech_start is non-destructive: while the assistant is active,
            # do NOT cancel TTS/LLM here. Speech is captured and forwarded to STT so
            # the dialogue-management layer decides whether it is a backchannel,
            # background speech, incomplete phrase, stop command, or genuine interruption.
            if self._sm.is_assistant_active or (
                self._active_token is not None and not self._active_token.is_cancelled
            ):
                logger.debug(
                    "Raw VAD speech_start observed while assistant is active; awaiting dialogue classification"
                )
                return None

            self._sm.transition(
                ConversationState.USER_SPEAKING,
                reason="vad_speech_start",
                generation_id=self._active_generation_id,
            )
            return None

        if event.event_type == "speech_end":
            if self._sm.state == ConversationState.USER_SPEAKING:
                self._sm.transition(
                    ConversationState.LISTENING,
                    reason="vad_speech_end",
                    generation_id=self._active_generation_id,
                )
            return None

        return None

    def reset(self) -> None:
        if self._active_token is not None:
            self._active_token.cancel(reason="reset")
        self._active_token = None
        self._active_generation_id = 0
        self._generation_counter = 0
        self._interruption_count = 0
