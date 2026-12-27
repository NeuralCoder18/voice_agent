"""Rule-Based Dialogue Manager for classifying user speech.

Classifies utterances into exactly five categories without using an extra LLM:
  1. genuine_interruption  — stop command or new request while assistant is active
  2. backchannel           — brief acknowledgements ("hmm", "yeah", "okay", ...)
  3. incomplete_speech     — trailing conjunctions, fillers, or unfinished clauses
  4. background_speech     — non-target speaker identified by optional speaker detector
  5. completed_query       — full query ready to send to the existing LLM
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Literal

from app.speaker_detection import SpeakerDetectionResult
from app.state_machine import ConversationState

logger = logging.getLogger(__name__)

DialogueCategory = Literal[
    "genuine_interruption",
    "backchannel",
    "incomplete_speech",
    "background_speech",
    "completed_query",
]

_NORMALIZE_RE = re.compile(r"[^\w\s']+")

BACKCHANNEL_PHRASES = frozenset({
    "hmm",
    "hm",
    "hmmm",
    "mhm",
    "mmhmm",
    "mm",
    "mmm",
    "uh huh",
    "uh-huh",
    "uhhuh",
    "yeah",
    "yep",
    "yup",
    "yes",
    "ya",
    "ok",
    "okay",
    "k",
    "right",
    "sure",
    "got it",
    "gotcha",
    "i see",
    "aha",
    "ah",
    "oh",
    "cool",
    "nice",
    "alright",
    "fine",
    "interesting",
    "haan",
    "han",
    "ha",
    "acha",
    "accha",
    "theek",
    "thik",
    "ji",
})

STOP_COMMANDS = frozenset({
    "stop",
    "stop it",
    "stop please",
    "cancel",
    "cancel that",
    "hold on",
    "wait",
    "wait a second",
    "wait a minute",
    "pause",
    "be quiet",
    "quiet",
    "shut up",
    "never mind",
    "nevermind",
    "forget it",
    "enough",
    "thats enough",
    "that's enough",
})

TRAILING_INCOMPLETE_WORDS = frozenset({
    "and",
    "but",
    "or",
    "because",
    "since",
    "so",
    "if",
    "when",
    "while",
    "although",
    "though",
    "unless",
    "until",
    "that",
    "which",
    "who",
    "whom",
    "whose",
    "where",
    "about",
    "with",
    "for",
    "from",
    "into",
    "onto",
    "to",
    "of",
    "at",
    "in",
    "on",
    "by",
    "like",
    "uh",
    "um",
    "er",
    "ah",
    "hmm",
    "the",
    "a",
    "an",
    "my",
    "your",
    "this",
    "these",
    "those",
})

QUESTION_OR_REQUEST_STARTERS = frozenset({
    "what",
    "where",
    "when",
    "why",
    "who",
    "how",
    "which",
    "can",
    "could",
    "would",
    "will",
    "should",
    "do",
    "does",
    "did",
    "is",
    "are",
    "tell",
    "show",
    "give",
    "find",
    "check",
    "help",
    "explain",
    "repeat",
    "cancel",
    "change",
    "update",
})


@dataclass(frozen=True)
class DialogueDecision:
    category: DialogueCategory
    should_interrupt: bool
    should_call_llm: bool
    normalized_text: str
    reason: str
    is_stop_command: bool = False


def normalize_utterance(text: str) -> str:
    cleaned = _NORMALIZE_RE.sub(" ", (text or "").lower())
    return " ".join(cleaned.split())


class RuleBasedDialogueManager:
    """Deterministic, zero-LLM dialogue classifier."""

    def classify(
        self,
        text: str,
        *,
        state: ConversationState,
        speaker: SpeakerDetectionResult | None = None,
        is_partial: bool = False,
    ) -> DialogueDecision:
        raw = (text or "").strip()
        norm = normalize_utterance(raw)
        words = norm.split()

        if not norm:
            return DialogueDecision(
                category="incomplete_speech",
                should_interrupt=False,
                should_call_llm=False,
                normalized_text="",
                reason="empty_utterance",
            )

        # 1. Background speech check (only when optional speaker detection is enabled & confident).
        if speaker is not None and speaker.enabled and speaker.is_target_speaker is False:
            logger.info(
                "DialogueManager: background_speech text=%r confidence=%.2f",
                raw,
                speaker.confidence,
            )
            return DialogueDecision(
                category="background_speech",
                should_interrupt=False,
                should_call_llm=False,
                normalized_text=norm,
                reason=f"non_target_speaker(conf={speaker.confidence:.2f})",
            )

        assistant_active = state in {
            ConversationState.PROCESSING,
            ConversationState.ASSISTANT_SPEAKING,
            ConversationState.INTERRUPTED,
        }

        # 2. Explicit stop/cancel commands -> genuine interruption, do NOT call LLM.
        if norm in STOP_COMMANDS:
            logger.info("DialogueManager: genuine_interruption (stop_command) text=%r", raw)
            return DialogueDecision(
                category="genuine_interruption",
                should_interrupt=True,
                should_call_llm=False,
                normalized_text=norm,
                reason="stop_command",
                is_stop_command=True,
            )

        # 3. Backchannel detection ("hmm", "yeah", "okay", "yes", "uh-huh", ...).
        if norm in BACKCHANNEL_PHRASES or (
            len(words) <= 3 and all(w in BACKCHANNEL_PHRASES for w in words)
        ):
            logger.info("DialogueManager: backchannel text=%r state=%s", raw, state.value)
            return DialogueDecision(
                category="backchannel",
                should_interrupt=False,
                should_call_llm=False,
                normalized_text=norm,
                reason="backchannel_phrase",
            )

        # 4. Incomplete speech detection (ellipsis, dash, or trailing conjunction/filler).
        ends_with_open_punct = raw.endswith(("...", "…", "-", ",", "—"))
        last_word = words[-1] if words else ""
        if ends_with_open_punct or (
            not raw.endswith(("?", "!")) and last_word in TRAILING_INCOMPLETE_WORDS
        ):
            logger.info("DialogueManager: incomplete_speech text=%r", raw)
            return DialogueDecision(
                category="incomplete_speech",
                should_interrupt=False,
                should_call_llm=False,
                normalized_text=norm,
                reason="trailing_incomplete_token" if last_word in TRAILING_INCOMPLETE_WORDS else "open_punctuation",
            )

        if is_partial:
            # Do NOT generally interrupt on incomplete ASR partial transcripts.
            # Explicit stop commands are already handled above with is_stop_command=True.
            return DialogueDecision(
                category="incomplete_speech",
                should_interrupt=False,
                should_call_llm=False,
                normalized_text=norm,
                reason="partial_in_progress",
            )

        # 5. Substantive final utterance while assistant is active -> genuine interruption + call LLM.
        if assistant_active:
            logger.info("DialogueManager: genuine_interruption (new_request) text=%r", raw)
            return DialogueDecision(
                category="genuine_interruption",
                should_interrupt=True,
                should_call_llm=True,
                normalized_text=norm,
                reason="new_query_during_assistant",
            )

        # 6. Normal completed query.
        if len(words) >= 2 or words[0] in QUESTION_OR_REQUEST_STARTERS or raw.endswith("?"):
            logger.info("DialogueManager: completed_query text=%r", raw)
            return DialogueDecision(
                category="completed_query",
                should_interrupt=False,
                should_call_llm=True,
                normalized_text=norm,
                reason="completed_utterance",
            )

        # Single non-stop, non-backchannel word (e.g., "orders", "hello", "shipping") -> send to LLM.
        logger.info("DialogueManager: completed_query (single_word) text=%r", raw)
        return DialogueDecision(
            category="completed_query",
            should_interrupt=False,
            should_call_llm=True,
            normalized_text=norm,
            reason="single_word_query",
        )
