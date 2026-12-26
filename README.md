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
Browser Microphone (getUserMedia, Float32)
  → AudioWorklet (audio-processor.js: mono, 16 kHz, Int16 PCM, 100 ms chunks)
  → WebSocket client (raw binary audio frames)
  → FastAPI Backend (/ws/stt)
      ├── Sarvam AI Realtime STT (wss://api.sarvam.ai/speech-to-text-realtime/ws)
      │     → transcript.partial  → forwarded immediately to UI preview
      │     → transcript.final    → forwarded to UI + triggers LLM task
      └── LLM Layer (app/llm.py → app/providers/gemini.py)
            → assistant.start / assistant.chunk / assistant.final / assistant.error
  → React Conversation UI ("You" and "Assistant" message blocks)
```

## Project Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app setup, CORS, /health, /ws/stt route
│   │   ├── stt.py                   # Sarvam Realtime STT client, URL builder, event parser
│   │   ├── llm.py                   # Provider-independent LLM streaming interface
│   │   ├── providers/
│   │   │   └── gemini.py            # Gemini streaming provider (env-configured)
│   │   └── websocket.py             # WebSocket bridge, LLM task spawning, session history
│   ├── tests/
│   │   ├── test_stt.py              # STT config, parsing, health, and WS tests
│   │   └── test_llm.py              # Gemini, LLM interface, and WS streaming tests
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
│   │   │   └── websocket.js         # Browser WebSocket helper (binary out, JSON in/out)
│   │   ├── App.jsx                  # Audio, WebSocket, message state, and error handling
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
