# Project Documentation — AI Voice Agent

## Real-Time Speech-to-Text (STT)

```text
Browser Mic (getUserMedia, Float32 @ 48 kHz)
  → AudioWorklet (audio-processor.js: mono + resample to 16 kHz + Int16 PCM, 100 ms chunks)
  → Frontend WebSocket (raw binary frames)
  → FastAPI Backend (/ws/stt)
  → Sarvam AI Realtime STT (wss://api.sarvam.ai/speech-to-text-realtime/ws, saaras:v4)
  → JSON events: transcript.partial, transcript.final, error
```

- **Auth:** `Api-Subscription-Key` header (backend-only via `backend/.env`)
- **Audio format:** Mono, 16,000 Hz, `linear16` (16-bit signed PCM), 100 ms chunks (3,200 bytes)

## Streaming LLM (Gemini) + Streaming TTS (ElevenLabs)

```text
Sarvam transcript.final (unique check)
  ├──► Browser immediately renders "You" block
  └──► Active turn task (turn_id) in backend/app/websocket.py
         ├──► app/llm.py → app/providers/gemini.py (google-genai async stream)
         │      → WebSocket: assistant.start → assistant.chunk* → assistant.final
         └──► SentenceBuffer (app/tts.py) → asyncio.Queue → TTS worker
                → app/providers/elevenlabs.py (POST /v1/text-to-speech/{voice_id}/stream)
                → WebSocket: assistant.audio.start → assistant.audio.chunk*
                             → assistant.audio.segment_end → assistant.audio.final
                → Browser central audioPlayer.js (FIFO non-overlapping MP3 auto-play)
```

### Key Behaviors
- **Sentence buffering:** Complete sentences (minimum 12 chars) are queued for TTS instead of single tokens, keeping low TTFA and natural prosody.
- **Error isolation:** TTS errors emit `assistant.audio.error` without dropping the LLM text response.
- **Interruption / barge-in:** New speech (`transcript.partial` ≥ 2 chars or `transcript.final`), clicking **Stop**, **Clear**, or disconnect advances `active_turn_id`, cancels both LLM & TTS tasks, closes underlying async streams (`aclose()`), emits `assistant.cancelled`, and stops browser audio immediately.
- **Atomic history:** `history` stores only completed `(user, assistant)` pairs; interrupted turns never pollute context.
- **Voice controls:** `Voice On/Off` (`set_voice_enabled`), `Mute/Unmute`, `Stop` (`interrupt`), `Clear` (`clear_history`).

### Troubleshooting
- **`SSL: CERTIFICATE_VERIFY_FAILED` on macOS Python 3.14:** Fixed in `stt.py` and `elevenlabs.py` with `ssl.create_default_context(cafile=certifi.where())`.
- **ElevenLabs `HTTP 402 paid_plan_required`:** Community library voices require a paid plan via API. Use a premade/default voice ID in `ELEVENLABS_VOICE_ID` on free plans.
- **`ModuleNotFoundError: No module named 'app'` in pytest:** Run `python -m pytest -v` from `backend/`.
- **Gemini model errors / timeouts:** Change `GEMINI_MODEL` in `backend/.env` without editing code (tested working: `gemini-3.5-flash-lite`).
