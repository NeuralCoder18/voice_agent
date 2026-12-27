# AI Voice Agent

A browser-based, real-time AI voice agent built with **React + Vite**, **AudioWorklet**, **FastAPI**, **WebSockets**, **Sarvam AI Realtime Speech-to-Text**, and **Google Gemini** streaming responses.

Click the microphone, speak naturally, and see live transcripts alongside progressively streamed AI replies.

## Features

- **Real-time speech-to-text:** Streams live microphone audio to Sarvam AI (`saaras:v4`) with both partial (in-progress) and finalized transcripts.
- **Browser-side audio processing:** Uses `AudioWorklet` on a dedicated audio thread to mix to mono, resample to 16 kHz, and convert audio to `linear16` (16-bit signed PCM) in 100 ms chunks.
- **Streaming LLM responses:** Sends finalized transcripts to Google Gemini and streams text chunks back to the UI over the existing WebSocket connection.
- **Streaming Text-to-Speech (TTS):** Buffers LLM tokens into complete sentences and streams MP3 audio chunks from ElevenLabs (`/stream`) directly to a single central browser audio playback manager.
- **Interruption and barge-in:** Cancels active LLM and TTS streams (closing underlying async iterators), stops browser playback, blocks stale chunks via turn ID, and keeps only completed turns in history.
- **Conversational voice controls:** Voice On/Off toggle, Mute/Unmute, Stop/Interrupt button, speaking indicator, and audio loading state without per-message audio players.
- **In-memory session context:** Maintains multi-turn conversation history per WebSocket session without requiring a database.
- **Modular provider layer:** Separates general interfaces (`llm.py`, `tts.py`) from provider modules (`providers/gemini.py`, `providers/elevenlabs.py`).
- **Backend-only API keys:** Keeps Sarvam, Gemini, and ElevenLabs credentials exclusively on the server via environment variables.
- **Resource cleanup:** Flushes trailing audio, releases microphone tracks, closes `AudioContext`, cancels active LLM tasks, and shuts down WebSockets cleanly on stop, clear, or disconnect.

## Technology Stack

- **Frontend:** React 19, Vite 6, Web Audio API (`AudioWorklet`), WebSockets
- **Backend:** Python, FastAPI, Uvicorn, `websockets`, `certifi`, `python-dotenv`
- **Speech-to-Text:** Sarvam AI Realtime Streaming API (`saaras:v4`)
- **LLM:** Google Gemini via `google-genai` SDK
- **Text-to-Speech:** ElevenLabs Streaming REST API (`httpx`)
- **Testing:** `pytest` (backend unit and WebSocket lifecycle tests)

## System Architecture

```text
Browser Microphone (getUserMedia, Float32, echoCancellation: true)
  → AudioWorklet (audio-processor.js: mono, 16 kHz, Int16 PCM, 100 ms chunks)
  → WebSocket client (raw binary audio frames)
  → FastAPI Backend (/ws/stt)
      └── AEC (app/aec.py — separate from VAD)
            ├── Acoustic VAD (app/vad.py — WebRTC VAD + pre-roll buffer)
            └── Optional Speaker Detection (app/speaker_detection.py — parallel, non-blocking)
                  └── SpeechDetector Interface (app/speech_detection.py — pVAD-ready)
                        └── Interruption Controller (app/interruption.py — gen IDs + CancellationToken)
                              ├── Immediate TTS cancellation (interruption.triggered)
                              └── Audio Buffer → Sarvam Realtime STT
                                    └── Rule-Based Dialogue Manager (app/dialogue_manager.py)
                                          ├── genuine_interruption / completed_query → Gemini LLM → ElevenLabs TTS
                                          ├── backchannel / background_speech → ignored (no restart)
                                          └── incomplete_speech → buffered until completed
      └── Conversation State Machine (app/state_machine.py)
            IDLE | LISTENING | USER_SPEAKING | PROCESSING | ASSISTANT_SPEAKING | INTERRUPTED
  → React Conversation UI ("You" and "Assistant" message blocks + central audioPlayer.js)
```

## Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app setup, CORS, /health, /ws/stt route
│   │   ├── aec.py                   # Separate AEC interface (passthrough / energy_gate)
│   │   ├── vad.py                   # WebRTC VAD with pre-roll buffer & noise rejection
│   │   ├── speaker_detection.py     # Optional modular SpeakerDetector (parallel, non-blocking)
│   │   ├── speech_detection.py      # Common pVAD-ready SpeechDetector interface
│   │   ├── state_machine.py         # Explicit 6-state conversation state machine
│   │   ├── interruption.py          # VAD-agnostic InterruptionController + CancellationToken
│   │   ├── dialogue_manager.py      # Rule-based classifier (5 utterance categories)
│   │   ├── stt.py                   # Sarvam Realtime STT client, URL builder, event parser
│   │   ├── llm.py                   # Provider-independent LLM streaming interface
│   │   ├── tts.py                   # Provider-independent TTS interface + SentenceBuffer
│   │   ├── providers/
│   │   │   ├── gemini.py            # Gemini streaming provider (env-configured)
│   │   │   └── elevenlabs.py        # ElevenLabs streaming TTS provider (env-configured)
│   │   └── websocket.py             # WebSocket bridge integrating the full pipeline
│   ├── scripts/
│   │   └── eval_interruption.py     # Offline interruption benchmark & metrics harness
│   ├── tests/
│   │   ├── test_stt.py              # STT config, parsing, health, and WS tests
│   │   ├── test_llm.py              # Gemini, LLM interface, and WS streaming tests
│   │   ├── test_tts.py              # ElevenLabs, SentenceBuffer, and TTS streaming tests
│   │   └── test_interruption_pipeline.py  # All 12 interruption scenarios + pVAD swap-in test
│   ├── requirements.txt             # Python dependencies
│   └── .env.example                 # Environment variable template
├── frontend/
│   ├── public/
│   │   └── audio-processor.js       # AudioWorklet resampling and PCM16 conversion
│   ├── src/
│   │   ├── components/
│   │   │   ├── Microphone.jsx       # Microphone start/stop control and device info
│   │   │   └── Transcript.jsx       # Conversation view ("You" and "Assistant" blocks)
│   │   ├── services/
│   │   │   ├── websocket.js         # Browser WebSocket helper (binary out, JSON in/out)
│   │   │   └── audioPlayer.js       # Central FIFO MP3 playback manager
│   │   ├── App.jsx                  # Audio, WebSocket, interruption & message state
│   │   ├── App.css                  # UI styles
│   │   └── main.jsx                 # React entry point
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
├── DOCS.md                          # Concise technical notes
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.10+ (tested on Python 3.14)
- Node.js 18+ and npm
- A Sarvam AI API key
- A Google Gemini API key

### 1. Backend Setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `backend/.env` and add your credentials and chosen Gemini model name.

### 2. Frontend Setup

```bash
cd frontend
npm install
```

## Environment Variables

Configure these variables in `backend/.env`:

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `SARVAM_API_KEY` | Yes | — | Sarvam AI API subscription key |
| `SARVAM_MODEL` | No | `saaras:v4` | Sarvam realtime STT model |
| `SARVAM_LANGUAGE_CODE` | No | `auto` | BCP-47 language code (`auto`, `en-IN`, `hi-IN`, etc.) |
| `SARVAM_STREAM_TYPE` | No | `balanced` | Streaming latency/accuracy mode (`fast`, `balanced`, `simulated`) |
| `SARVAM_SAMPLE_RATE` | No | `16000` | Input audio sample rate (`16000` or `8000`) |
| `FRONTEND_ORIGIN` | No | `http://localhost:5173` | Allowed CORS origin for the frontend |
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key |
| `GEMINI_MODEL` | Yes | — | Gemini model identifier (never hardcoded in application code) |
| `ELEVENLABS_API_KEY` | Yes | — | ElevenLabs API key |
| `ELEVENLABS_VOICE_ID` | Yes | — | ElevenLabs voice ID (free plans require premade voices, not library voices) |
| `ELEVENLABS_MODEL_ID` | Yes | — | ElevenLabs model ID (e.g., `eleven_flash_v2_5`) |
| `AEC_MODE` | No | `passthrough` | Backend AEC mode (`passthrough` or `energy_gate`) |
| `VAD_FRAME_DURATION_MS` | No | `20` | WebRTC VAD frame length (`10`, `20`, or `30` ms) |
| `VAD_AGGRESSIVENESS` | No | `2` | WebRTC VAD aggressiveness (`0`–`3`) |
| `VAD_RMS_THRESHOLD` | No | `0.008` | Secondary normalized RMS energy floor |
| `VAD_MIN_SPEECH_MS` | No | `120` | Consecutive speech duration required before `speech_start` |
| `VAD_SILENCE_MS` | No | `500` | Consecutive silence duration before `speech_end` |
| `VAD_PRE_ROLL_MS` | No | `300` | Pre-roll audio retained before `speech_start` |
| `VAD_GATE_STT_AUDIO` | No | `false` | When `true`, gate STT audio until `speech_start` (flushes pre-roll) |
| `SPEAKER_DETECTION_ENABLED` | No | `false` | Enable optional parallel speaker detection |
| `SPEAKER_DETECTION_MODE` | No | `disabled` | Speaker detector mode (`disabled` or `spectral_profile`) |
| `SPEAKER_SIMILARITY_THRESHOLD` | No | `0.80` | Cosine similarity threshold for target speaker match |

Optional frontend variable (`frontend/.env`):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `VITE_WS_URL` | `ws://localhost:8000/ws/stt` | Backend WebSocket endpoint |

## Running the Application

Start the backend from `backend/` (with the virtual environment activated):

```bash
uvicorn app.main:app --env-file .env --reload --port 8000
```

Health check: `http://localhost:8000/health`

In a second terminal, start the frontend from `frontend/`:

```bash
npm run dev
```

Open `http://localhost:5173`, click the microphone button, allow browser microphone access, and start speaking.

## Running Tests and Build Checks

Backend tests:

```bash
cd backend
source .venv/bin/activate
python -m pytest -v
```

Frontend production build:

```bash
cd frontend
npm run build
```

## Current Capabilities and Limitations

### Current Capabilities

- Live microphone capture with `AudioWorklet` downmixing, resampling to 16 kHz, and `linear16` PCM streaming.
- Real-time partial and finalized speech transcription via Sarvam AI (`saaras:v4`).
- Concurrent streaming text replies from Gemini and sentence-buffered streaming MP3 speech from ElevenLabs.
- Single central browser audio playback manager with ordered, non-overlapping auto-play, Voice On/Off, Mute/Unmute, and Stop/Interrupt controls.
- Turn-ID interruption handling with atomic completed-turn session history.

### Current Limitations

- **No persistent storage:** Conversation history lives in memory for the duration of a single WebSocket session and clears on disconnect or refresh.
- **Single active provider per stage:** Gemini (LLM) and ElevenLabs (TTS) are currently the only configured providers.
- **No authentication or multi-user management:** Intended for local development and single-user testing.
- **ElevenLabs plan restriction:** Free-tier accounts cannot use community library voices via the API (`HTTP 402`).
- **macOS Python SSL note:** Outbound TLS connections explicitly use `certifi`'s CA bundle in `stt.py` and `elevenlabs.py`.
- **AEC & Speaker Detection scope:** Backend `EnergyGateAEC` is a lightweight residual-echo attenuator (not a full adaptive NLMS filter) and `SpectralProfileSpeakerDetector` uses 4-D energy/ZCR features rather than neural speaker embeddings. Both are intentionally modular so stronger implementations can plug in cleanly.

## Interruption-Handling Evaluation Results

Automated offline benchmark (`backend/.venv/bin/python scripts/eval_interruption.py --trials 50`, synthetic PCM16 signals on Python 3.14 arm64):

| Metric | Trials | Average | Median | P95 | Min | Max | OK/Fail |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VAD chunk latency (160ms PCM) | 50 | 0.567 ms | 0.575 ms | 0.612 ms | 0.339 ms | 0.737 ms | 50/0 |
| TTS cancellation latency | 50 | 0.017 ms | 0.016 ms | 0.027 ms | 0.015 ms | 0.051 ms | 50/0 |
| Stale chunks after interrupt | 50 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 50/0 |

- **False interruption rate:** `0/200` (`0.00%`) across short noise bursts, silence, backchannels, and background speaker trials.
- **Missed interruption rate:** `0/50` (`0.00%`) across simulated speech bursts during `ASSISTANT_SPEAKING`.
- **Total CPU time (50 trials):** `323.87 ms`
- **Peak Python memory (`tracemalloc`):** `131.4 KiB`
- **Test suite:** `46/46` passed (`pytest`).
- **Not measurable offline** (require live microphone + Sarvam/Gemini/ElevenLabs API keys): STT latency, LLM first-token latency, TTS first-audio latency, end-to-end response latency, and real-world initial/final word loss.

## Future pVAD Integration

The speech-detection layer sits behind the abstract `SpeechDetector` interface in `backend/app/speech_detection.py`. To experiment with **pVAD** later without rewriting AEC, `InterruptionController`, `ConversationStateMachine`, `RuleBasedDialogueManager`, STT, LLM, or TTS:

1. Implement a subclass of `SpeechDetector` (e.g., `PVADSpeechDetector`) emitting normalized `SpeechDetectionEvent` objects.
2. Return it from `create_speech_detector()` in `backend/app/speech_detection.py` (selected via config — do not run both pipelines simultaneously).
3. Reuse `scripts/eval_interruption.py` to compare metrics directly against this first WebRTC VAD pipeline.
