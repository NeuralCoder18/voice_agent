# AI-Powered E-commerce Customer Support Voice Agent

## Phase 1 — Real-Time Speech-to-Text (STT)

Browser-based real-time speech-to-text powered by **React + Vite**, **AudioWorklet**, **FastAPI**, **WebSockets**, and **Sarvam AI Realtime STT (`saaras:v4`)**.

```text
Browser Microphone
  → AudioWorklet (audio-processor.js: mono + resample to 16 kHz + Float32→Int16 PCM, 100 ms chunks)
  → Frontend WebSocket (raw binary frames)
  → FastAPI Backend (/ws/stt)
  → Sarvam AI Realtime STT (wss://api.sarvam.ai/speech-to-text-realtime/ws, saaras:v4)
  → Partial & Final JSON transcript events
  → Live Transcript UI
```

## Project Structure

```text
ecommerce_voice/
├── frontend/
│   ├── public/
│   │   └── audio-processor.js     # AudioWorklet resampling & PCM16 conversion
│   ├── src/
│   │   ├── components/
│   │   │   ├── Microphone.jsx     # Mic controls & live hardware info
│   │   │   └── Transcript.jsx     # Partial & final transcript display
│   │   ├── services/
│   │   │   └── websocket.js       # WebSocket client (binary audio + JSON events)
│   │   ├── App.jsx                # Lifecycle orchestration & error handling
│   │   ├── App.css                # UI styles
│   │   └── main.jsx               # React entry point
│   ├── index.html
│   └── package.json
├── backend/
│   ├── app/
│   │   ├── main.py                # FastAPI app, CORS, /health, /ws/stt
│   │   ├── websocket.py           # WebSocket bridge & bidirectional forwarding
│   │   └── stt.py                 # Sarvam Realtime API client & event parser
│   ├── tests/
│   │   └── test_stt.py            # Backend unit & WebSocket lifecycle tests
│   ├── requirements.txt
│   └── .env.example
├── .gitignore
└── README.md
```

## Setup & Running

### 1. Backend (FastAPI + Sarvam)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set your SARVAM_API_KEY
uvicorn app.main:app --reload --port 8000
```

Health check: `http://localhost:8000/health`

### 2. Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`, click the microphone button, allow access, and speak naturally.

## Environment Variables (`backend/.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SARVAM_API_KEY` | *(required)* | Your Sarvam AI API subscription key (never exposed to browser) |
| `SARVAM_MODEL` | `saaras:v4` | Sarvam realtime STT model |
| `SARVAM_LANGUAGE_CODE` | `auto` | BCP-47 language code (`auto`, `en-IN`, `hi-IN`, etc.) |
| `SARVAM_STREAM_TYPE` | `balanced` | Streaming mode (`fast`, `balanced`, `simulated`) |
| `SARVAM_SAMPLE_RATE` | `16000` | Audio sample rate (`16000` or `8000`) |
| `FRONTEND_ORIGIN` | `http://localhost:5173` | Allowed CORS origin for the frontend |

## Running Tests & Build Checks

Backend tests:
```bash
cd backend
source .venv/bin/activate
python -m pytest -v
```

Frontend build:
```bash
cd frontend
npm run build
```

## Notes

- **Security:** `SARVAM_API_KEY` stays strictly in `backend/.env` (gitignored).
- **Audio format:** Mono, 16,000 Hz, `linear16` (16-bit signed little-endian PCM), sent in ~100 ms raw binary frames (3,200 bytes/frame).
- **Resource cleanup:** Stopping recording or closing/unmounting the page flushes trailing audio, stops microphone tracks, disconnects the AudioWorklet, closes `AudioContext`, and closes both WebSockets.
