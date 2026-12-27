"""10-conversation Before (Sequential) vs After (LLM-to-TTS Streaming) benchmark.

Uses realistic simulated LLM token & ElevenLabs chunk cadence to compare pipeline
architecture overhead and overlap without requiring live paid API calls during CI.
Pricing rates below come from published provider docs (clearly labeled as estimates):
  - Gemini 3.5 Flash-Lite (paid tier): $0.30 / 1M input tokens, $2.50 / 1M output tokens
    (Google AI Studio free tier: $0.00 with rate limits)
  - ElevenLabs eleven_flash_v2_5: $0.04 / 1,000 characters ($40.00 / 1M characters)

Run from backend/:
  .venv/bin/python scripts/eval_streaming.py
"""

from __future__ import annotations

import asyncio
import math
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.tts import SentenceBuffer

GEMINI_INPUT_USD_PER_1M = 0.30
GEMINI_OUTPUT_USD_PER_1M = 2.50
ELEVENLABS_USD_PER_1K_CHARS = 0.04

CONVERSATIONS = [
    ("Where is my order number 4821?", "Your order is packed, and it is scheduled to arrive tomorrow evening."),
    ("Can I return my running shoes?", "Yes, returns are accepted within thirty days of delivery if unworn."),
    ("Do you offer express shipping?", "Certainly, express shipping delivers within one business day for a small fee."),
    ("What payment methods do you accept?", "We accept major credit cards, debit cards, UPI, and net banking."),
    ("Is the wireless headset in stock?", "Yes, the wireless headset is currently in stock and ready to ship."),
    ("Can I change my delivery address?", "Of course, please share your updated address before the package is dispatched."),
    ("When will I receive my refund?", "Refunds are processed within five to seven business days after inspection."),
    ("Does this laptop include a warranty?", "Yes, it includes a standard one-year manufacturer hardware warranty."),
    ("How do I cancel my subscription?", "You can cancel anytime from your account settings under active plans."),
    ("Can I apply a promo code after ordering?", "Unfortunately promo codes must be applied at checkout before payment is completed."),
]

# Controlled pipeline stage timings for apples-to-apples architectural comparison.
SIM_LLM_TTFT_S = 0.040
SIM_LLM_TOKEN_INTERVAL_S = 0.018
SIM_TTS_FIRST_CHUNK_S = 0.045
SIM_TTS_CHUNK_INTERVAL_S = 0.012
SIM_TTS_CHUNKS_PER_SEGMENT = 3


def _chunks_from_text(text: str, words_per_chunk: int = 2) -> list[str]:
    words = text.split(" ")
    out = []
    for i in range(0, len(words), words_per_chunk):
        piece = " ".join(words[i : i + words_per_chunk])
        if i + words_per_chunk < len(words):
            piece += " "
        out.append(piece)
    return out


async def _sim_tts_stream(segment: str):
    await asyncio.sleep(SIM_TTS_FIRST_CHUNK_S)
    yield b"chunk-0"
    for i in range(1, SIM_TTS_CHUNKS_PER_SEGMENT):
        await asyncio.sleep(SIM_TTS_CHUNK_INTERVAL_S)
        yield f"chunk-{i}".encode()


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))
    return ordered[idx]


def _stats(values: list[float]) -> dict[str, float]:
    return {
        "avg": statistics.mean(values),
        "p50": _pct(values, 0.50),
        "p90": _pct(values, 0.90),
        "p95": _pct(values, 0.95),
    }


def _estimate_cost(user_text: str, assistant_text: str) -> dict[str, float]:
    # Approximate token count (~4 chars/token) — clearly labeled as estimate.
    in_tokens = max(1, round(len(user_text) / 4))
    out_tokens = max(1, round(len(assistant_text) / 4))
    tts_chars = len(assistant_text)
    llm_cost = (in_tokens / 1_000_000) * GEMINI_INPUT_USD_PER_1M + (
        out_tokens / 1_000_000
    ) * GEMINI_OUTPUT_USD_PER_1M
    tts_cost = (tts_chars / 1_000) * ELEVENLABS_USD_PER_1K_CHARS
    return {
        "in_tokens": in_tokens,
        "out_tokens": out_tokens,
        "tts_chars": tts_chars,
        "llm_cost": llm_cost,
        "tts_cost": tts_cost,
        "total_cost": llm_cost + tts_cost,
    }


async def run_sequential(user_text: str, assistant_text: str) -> dict[str, float]:
    t0 = time.perf_counter()
    llm_ttft = None
    full_chunks = []
    for chunk in _chunks_from_text(assistant_text):
        await asyncio.sleep(SIM_LLM_TTFT_S if llm_ttft is None else SIM_LLM_TOKEN_INTERVAL_S)
        if llm_ttft is None:
            llm_ttft = (time.perf_counter() - t0) * 1000.0
        full_chunks.append(chunk)

    full_text = "".join(full_chunks)
    first_seg_ms = (time.perf_counter() - t0) * 1000.0

    tts_req_at = time.perf_counter()
    tts_first_at = None
    last_chunk_at = None
    gaps = []
    async for _ in _sim_tts_stream(full_text):
        now = time.perf_counter()
        if tts_first_at is None:
            tts_first_at = now
        if last_chunk_at is not None:
            gaps.append((now - last_chunk_at) * 1000.0)
        last_chunk_at = now

    total_ms = (time.perf_counter() - t0) * 1000.0
    cost = _estimate_cost(user_text, assistant_text)
    return {
        "llm_ttft_ms": llm_ttft or 0.0,
        "first_seg_ms": first_seg_ms,
        "tts_handoff_ms": 0.0,
        "tts_first_ms": ((tts_first_at or tts_req_at) - tts_req_at) * 1000.0,
        "ttfa_ms": ((tts_first_at or time.perf_counter()) - t0) * 1000.0,
        "total_ms": total_ms,
        "avg_gap_ms": statistics.mean(gaps) if gaps else 0.0,
        **cost,
    }


async def run_streaming(user_text: str, assistant_text: str) -> dict[str, float]:
    t0 = time.perf_counter()
    buf = SentenceBuffer(eager_first_chunk=True)
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    llm_ttft = None
    first_seg_at = None
    tts_req_at = None
    tts_first_at = None
    last_chunk_at = None
    gaps: list[float] = []

    async def consumer():
        nonlocal tts_req_at, tts_first_at, last_chunk_at
        while True:
            seg = await queue.get()
            if seg is None:
                break
            if tts_req_at is None:
                tts_req_at = time.perf_counter()
            async for _ in _sim_tts_stream(seg):
                now = time.perf_counter()
                if tts_first_at is None:
                    tts_first_at = now
                if last_chunk_at is not None:
                    gaps.append((now - last_chunk_at) * 1000.0)
                last_chunk_at = now

    tts_task = asyncio.create_task(consumer())

    for chunk in _chunks_from_text(assistant_text):
        await asyncio.sleep(SIM_LLM_TTFT_S if llm_ttft is None else SIM_LLM_TOKEN_INTERVAL_S)
        if llm_ttft is None:
            llm_ttft = (time.perf_counter() - t0) * 1000.0
        for seg in buf.push(chunk):
            if first_seg_at is None:
                first_seg_at = time.perf_counter()
            await queue.put(seg)

    tail = buf.flush()
    if tail:
        if first_seg_at is None:
            first_seg_at = time.perf_counter()
        await queue.put(tail)
    await queue.put(None)
    await tts_task

    total_ms = (time.perf_counter() - t0) * 1000.0
    cost = _estimate_cost(user_text, assistant_text)
    return {
        "llm_ttft_ms": llm_ttft or 0.0,
        "first_seg_ms": ((first_seg_at or time.perf_counter()) - t0) * 1000.0,
        "tts_handoff_ms": ((tts_req_at or first_seg_at or t0) - (first_seg_at or t0)) * 1000.0,
        "tts_first_ms": ((tts_first_at or tts_req_at or t0) - (tts_req_at or t0)) * 1000.0,
        "ttfa_ms": ((tts_first_at or time.perf_counter()) - t0) * 1000.0,
        "total_ms": total_ms,
        "avg_gap_ms": statistics.mean(gaps) if gaps else 0.0,
        **cost,
    }


async def main() -> None:
    before = [await run_sequential(u, a) for u, a in CONVERSATIONS]
    after = [await run_streaming(u, a) for u, a in CONVERSATIONS]

    def show_table(title: str, rows: list[dict[str, float]]) -> None:
        print(f"\n### {title} (n={len(rows)} conversations)\n")
        print("| Metric | Avg | P50 | P90 | P95 |")
        print("| :--- | ---: | ---: | ---: | ---: |")
        for key, label in [
            ("llm_ttft_ms", "LLM TTFT (ms)"),
            ("first_seg_ms", "Time to First Text Segment (ms)"),
            ("tts_handoff_ms", "LLM-to-TTS Handoff (ms)"),
            ("tts_first_ms", "TTS First Audio Chunk (ms)"),
            ("ttfa_ms", "End-to-End TTFA (ms)"),
            ("total_ms", "Total Response Time (ms)"),
            ("avg_gap_ms", "Avg Audio Chunk Gap (ms)"),
        ]:
            s = _stats([r[key] for r in rows])
            print(f"| {label} | {s['avg']:.2f} | {s['p50']:.2f} | {s['p90']:.2f} | {s['p95']:.2f} |")

    show_table("Before — Sequential", before)
    show_table("After — Streaming (Eager First Chunk)", after)

    avg_in = statistics.mean(r["in_tokens"] for r in after)
    avg_out = statistics.mean(r["out_tokens"] for r in after)
    avg_chars = statistics.mean(r["tts_chars"] for r in after)
    b_llm_cost = statistics.mean(r["llm_cost"] for r in before)
    b_tts_cost = statistics.mean(r["tts_cost"] for r in before)
    a_llm_cost = statistics.mean(r["llm_cost"] for r in after)
    a_tts_cost = statistics.mean(r["tts_cost"] for r in after)

    print("\n### Before vs After Summary\n")
    print("| Metric | Before | After | Delta |")
    print("| :--- | ---: | ---: | ---: |")
    for key, label in [
        ("ttfa_ms", "TTFA (avg ms)"),
        ("llm_ttft_ms", "LLM TTFT (avg ms)"),
        ("tts_first_ms", "TTS first audio (avg ms)"),
        ("total_ms", "Total response latency (avg ms)"),
    ]:
        bv = statistics.mean(r[key] for r in before)
        av = statistics.mean(r[key] for r in after)
        pct = ((av - bv) / bv * 100.0) if bv else 0.0
        print(f"| {label} | {bv:.2f} | {av:.2f} | {pct:+.1f}% |")

    print(f"| LLM cost per turn (est. USD) | ${b_llm_cost:.6f} | ${a_llm_cost:.6f} | 0.0% |")
    print(f"| TTS cost per turn (est. USD) | ${b_tts_cost:.6f} | ${a_tts_cost:.6f} | 0.0% |")
    print(f"| Total cost per turn (est. USD) | ${b_llm_cost + b_tts_cost:.6f} | ${a_llm_cost + a_tts_cost:.6f} | 0.0% |")
    print(f"| Est. cost per 1,000 turns (USD) | ${(b_llm_cost + b_tts_cost)*1000:.4f} | ${(a_llm_cost + a_tts_cost)*1000:.4f} | 0.0% |")
    print(f"\n_Usage averages: ~{avg_in:.1f} input tokens, ~{avg_out:.1f} output tokens, {avg_chars:.1f} TTS chars/turn._")


if __name__ == "__main__":
    asyncio.run(main())
