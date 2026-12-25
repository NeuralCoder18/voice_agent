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
  → React Transcript UI
```

### Sarvam API Contract
- **Endpoint:** `wss://api.sarvam.ai/speech-to-text-realtime/ws`
- **Auth:** `Api-Subscription-Key` header (backend-only via `backend/.env`)
- **Query params:** `language_code` (`auto`), `model` (`saaras:v4`), `stream_type` (`balanced`), `sample_rate` (`16000`), `encoding` (`linear16`)
- **Audio format:** Mono, 16,000 Hz, 16-bit signed little-endian PCM (`linear16`), 100 ms chunks (1,600 samples = 3,200 bytes)
- **Events handled:** `session.begin`, `transcript.partial`, `transcript.final`, `error`

### Key File Responsibilities
| File | Responsibility |
| :--- | :--- |
| `frontend/public/audio-processor.js` | Dedicated audio-thread downmixing, resampling, Float32 → Int16 PCM conversion |
| `frontend/src/services/websocket.js` | Browser WebSocket client (binary audio out, JSON events in) |
| `frontend/src/components/Microphone.jsx` | Mic start/stop button and live device metadata |
| `frontend/src/components/Transcript.jsx` | Partial (in-progress) vs. finalized transcript display + Clear |
| `frontend/src/App.jsx` | Orchestrates mic, `AudioContext`, worklet, WebSocket, errors, cleanup |
| `backend/app/main.py` | FastAPI app setup, CORS, `/health`, `/ws/stt` route |
| `backend/app/websocket.py` | Client ↔ Sarvam bidirectional forwarding & lifecycle cleanup |
| `backend/app/stt.py` | Sarvam config, URL builder, TLS WebSocket client, event parser |
| `backend/tests/test_stt.py` | Unit & WebSocket lifecycle tests (9 tests) |

### Engineering Decisions
- **Backend proxy:** Keeps `SARVAM_API_KEY` off the browser.
- **AudioWorklet:** Runs off the main UI thread so React renders never cause audio glitches.
- **Binary WebSocket frames:** Avoids ~33% base64 size overhead every 100 ms.
- **No speaker output:** `sourceNode.connect(workletNode)` only — prevents microphone echo/feedback.
- **Partial vs. final separation:** Replaces the active partial line and appends final utterances once to avoid duplicates.
- **Zero-copy buffer transfer:** `postMessage(chunk.buffer, [chunk.buffer])` transfers ownership without copying.

### Troubleshooting Notes
- **`SSL: CERTIFICATE_VERIFY_FAILED` on macOS Python 3.14:** Fixed securely in `backend/app/stt.py` using `ssl.create_default_context(cafile=certifi.where())` instead of disabling TLS verification.
- **`ModuleNotFoundError: No module named 'app'` in pytest:** Run `python -m pytest -v` from `backend/`.
- **Backend `.env` loading:** Start uvicorn with `--env-file backend/.env` (or from inside `backend/`).

### Next Phases (Not Yet Built)
- **Phase 2:** LLM response generation (e-commerce customer support logic)
- **Phase 3:** Text-to-Speech (TTS) audio streaming back to the browser
