"""Explicit conversation state machine for the real-time voice agent.

Maintains strict states and prevents conflicting assistant responses:
  - IDLE
  - LISTENING
  - USER_SPEAKING
  - PROCESSING
  - ASSISTANT_SPEAKING
  - INTERRUPTED
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ConversationState(str, Enum):
    IDLE = "IDLE"
    LISTENING = "LISTENING"
    USER_SPEAKING = "USER_SPEAKING"
    PROCESSING = "PROCESSING"
    ASSISTANT_SPEAKING = "ASSISTANT_SPEAKING"
    INTERRUPTED = "INTERRUPTED"


ALLOWED_TRANSITIONS: dict[ConversationState, frozenset[ConversationState]] = {
    ConversationState.IDLE: frozenset({
        ConversationState.IDLE,
        ConversationState.LISTENING,
        ConversationState.USER_SPEAKING,
    }),
    ConversationState.LISTENING: frozenset({
        ConversationState.LISTENING,
        ConversationState.USER_SPEAKING,
        ConversationState.PROCESSING,
        ConversationState.ASSISTANT_SPEAKING,
        ConversationState.INTERRUPTED,
        ConversationState.IDLE,
    }),
    ConversationState.USER_SPEAKING: frozenset({
        ConversationState.USER_SPEAKING,
        ConversationState.LISTENING,
        ConversationState.PROCESSING,
        ConversationState.INTERRUPTED,
        ConversationState.IDLE,
    }),
    ConversationState.PROCESSING: frozenset({
        ConversationState.PROCESSING,
        ConversationState.ASSISTANT_SPEAKING,
        ConversationState.INTERRUPTED,
        ConversationState.USER_SPEAKING,
        ConversationState.LISTENING,
        ConversationState.IDLE,
    }),
    ConversationState.ASSISTANT_SPEAKING: frozenset({
        ConversationState.ASSISTANT_SPEAKING,
        ConversationState.INTERRUPTED,
        ConversationState.USER_SPEAKING,
        ConversationState.LISTENING,
        ConversationState.IDLE,
    }),
    ConversationState.INTERRUPTED: frozenset({
        ConversationState.INTERRUPTED,
        ConversationState.USER_SPEAKING,
        ConversationState.LISTENING,
        ConversationState.PROCESSING,
        ConversationState.IDLE,
    }),
}


@dataclass(frozen=True)
class StateTransition:
    previous: ConversationState
    current: ConversationState
    reason: str
    generation_id: int
    timestamp_s: float


class ConversationStateMachine:
    """Tracks and validates conversation state transitions with structured logging."""

    def __init__(self, initial: ConversationState = ConversationState.IDLE) -> None:
        self._state = initial
        self._history: list[StateTransition] = []

    @property
    def state(self) -> ConversationState:
        return self._state

    @property
    def history(self) -> list[StateTransition]:
        return list(self._history)

    @property
    def is_assistant_active(self) -> bool:
        return self._state in {
            ConversationState.PROCESSING,
            ConversationState.ASSISTANT_SPEAKING,
        }

    def transition(
        self,
        new_state: ConversationState,
        *,
        reason: str = "",
        generation_id: int = 0,
    ) -> StateTransition | None:
        prev = self._state
        if new_state == prev:
            return None

        allowed = ALLOWED_TRANSITIONS.get(prev, frozenset())
        if new_state not in allowed:
            logger.warning(
                "Invalid state transition blocked: %s -> %s (reason=%s gen=%d)",
                prev.value,
                new_state.value,
                reason,
                generation_id,
            )
            return None

        self._state = new_state
        event = StateTransition(
            previous=prev,
            current=new_state,
            reason=reason,
            generation_id=generation_id,
            timestamp_s=time.monotonic(),
        )
        self._history.append(event)
        logger.info(
            "State transition: %s -> %s (reason=%s gen=%d)",
            prev.value,
            new_state.value,
            reason,
            generation_id,
        )
        return event

    def reset(self) -> None:
        self._state = ConversationState.IDLE
        self._history.clear()
