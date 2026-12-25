# Project Documentation — AI E-commerce Voice Agent

## Phase 1: Real-Time Speech-to-Text (STT)

### Pipeline
```text
Browser Mic (getUserMedia, Float32 @ 48 kHz)
  → AudioWorklet (audio-processor.js: mono + resample to 16 kHz + Int16 PCM, 100 ms chunks)
  → Frontend WebSocket (raw binary frames)
  → FastAPI Backend (/ws/stt)
  → Sarvam AI Realtime STT (wss://api.sarvam.ai/speech-to-text-realtime/ws, saaras:v4)
  → JSON transcript events (transcript.partial, transcript.final, error)
```

### Sarvam API Contract
- **Endpoint:** `wss://api.sarvam.ai/speech-to-text-realtime/ws`
- **Auth:** `Api-Subscription-Key` header (backend-only via `backend/.env`)
- **Query params:** `language_code` (`auto`), `model` (`saaras:v4`), `stream_type` (`balanced`), `sample_rate` (`16000`), `encoding` (`linear16`)
- **Audio format:** Mono, 16,000 Hz, 16-bit signed little-endian PCM (`linear16`), 100 ms chunks (1,600 samples = 3,200 bytes)
- **Events handled:** `session.begin`, `transcript.partial`, `transcript.final`, `error`

---

## Phase 2: Streaming LLM Integration (Gemini)

### Pipeline Extension
```text
Sarvam transcript.final (unique check)
  ├──► Browser immediately renders "You" block
  └──► Non-blocking asyncio.Task in backend/app/websocket.py
         → app/llm.py (provider-independent interface)
         → app/providers/gemini.py (google-genai async streaming)
         → WebSocket events: assistant.start → assistant.chunk* → assistant.final | assistant.error
         → React appends chunks into one "Assistant" block
```

### Gemini Configuration (`backend/.env`)
- `GEMINI_API_KEY` *(required)* — kept backend-only
- `GEMINI_MODEL` *(required, never hardcoded)* — e.g., `gemini-3.5-flash-lite`

### Key Behaviors
- **Only finalized transcripts** trigger LLM generation (`transcript.partial` never calls the LLM).
- **Duplicate prevention:** Consecutive identical `(text, start_s, end_s)` final events are ignored.
- **In-memory session history:** Per-WebSocket `history` list gives multi-turn context without a database.
- **Non-blocking & cancellable:** Running LLM tasks are cancelled on a new user turn, **Clear** (`clear_history`), or disconnect.
- **Provider swappability:** Add/swap providers (e.g., Ollama/Qwen) inside `backend/app/providers/` and wire them in `backend/app/llm.py`.

---

## Key File Responsibilities
| File | Responsibility |
| :--- | :--- |
| `frontend/public/audio-processor.js` | Dedicated audio-thread downmixing, resampling, Float32 → Int16 PCM conversion |
| `frontend/src/services/websocket.js` | Browser WebSocket client (binary audio out, JSON events & `clear_history` in/out) |
| `frontend/src/components/Microphone.jsx` | Mic start/stop button and live device metadata |
| `frontend/src/components/Transcript.jsx` | User ("You") and Assistant conversation blocks + live partial line |
| `frontend/src/App.jsx` | Orchestrates mic, `AudioContext`, worklet, WebSocket, messages, errors, cleanup |
| `backend/app/main.py` | FastAPI app setup, CORS, `/health`, `/ws/stt` route |
| `backend/app/websocket.py` | Client ↔ Sarvam forwarding, LLM task spawning, dedupe, session history |
| `backend/app/stt.py` | Sarvam config, URL builder, TLS WebSocket client, event parser |
| `backend/app/llm.py` | Provider-independent LLM interface & default system prompt |
| `backend/app/providers/gemini.py` | Gemini streaming implementation via `google-genai` |
| `backend/tests/test_stt.py` | STT event parsing & WebSocket tests (9 tests) |
| `backend/tests/test_llm.py` | Gemini config, streaming, dedupe, history & error tests (5 tests) |

## Troubleshooting Notes
- **`SSL: CERTIFICATE_VERIFY_FAILED` on macOS Python 3.14:** Fixed in `backend/app/stt.py` using `ssl.create_default_context(cafile=certifi.where())`.
- **`ModuleNotFoundError: No module named 'app'` in pytest:** Run `python -m pytest -v` from `backend/`.
- **Gemini model errors / timeouts:** Switch `GEMINI_MODEL` in `backend/.env` without editing code (tested working: `gemini-3.5-flash-lite`).
- **Backend `.env` loading:** Start uvicorn with `--env-file backend/.env` (or from inside `backend/`).

## Next Phase (Not Yet Built)
- **Phase 3:** Text-to-Speech (TTS) audio streaming back to the browser
