import { useCallback, useEffect, useRef, useState } from 'react';
import Microphone from './components/Microphone.jsx';
import Transcript from './components/Transcript.jsx';
import { createSTTWebSocket } from './services/websocket.js';

const TARGET_SAMPLE_RATE = 16000;
const WS_URL = import.meta.env.VITE_WS_URL || 'ws://localhost:8000/ws/stt';

function formatMicrophoneError(err) {
  if (!err) {
    return 'Unable to access microphone.';
  }
  switch (err.name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return 'Microphone permission was denied. Allow microphone access in your browser settings and try again.';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'No microphone was detected. Connect a microphone and try again.';
    case 'NotReadableError':
    case 'TrackStartError':
      return 'Your microphone is already in use by another application.';
    case 'OverconstrainedError':
      return 'The requested audio constraints are not supported by your microphone.';
    default:
      return err.message || 'Unable to access microphone.';
  }
}

function App() {
  const [status, setStatus] = useState('idle'); // idle | requesting | recording | error
  const [connectionState, setConnectionState] = useState('disconnected'); // disconnected | connecting | connected | error
  const [errorMessage, setErrorMessage] = useState('');
  const [micInfo, setMicInfo] = useState(null);
  const [messages, setMessages] = useState([]);
  const [partialText, setPartialText] = useState('');

  const mediaStreamRef = useRef(null);
  const audioContextRef = useRef(null);
  const sourceNodeRef = useRef(null);
  const workletNodeRef = useRef(null);
  const wsClientRef = useRef(null);
  const nextMessageIdRef = useRef(1);

  const cleanupAudioAndSocket = useCallback((sendFlush = false) => {
    const worklet = workletNodeRef.current;
    if (worklet) {
      if (sendFlush) {
        try {
          worklet.port.postMessage({ type: 'flush' });
        } catch {
          // Ignore if port is already closed.
        }
      }
      worklet.port.onmessage = null;
      try {
        worklet.disconnect();
      } catch {
        // Already disconnected.
      }
      workletNodeRef.current = null;
    }

    const source = sourceNodeRef.current;
    if (source) {
      try {
        source.disconnect();
      } catch {
        // Already disconnected.
      }
      sourceNodeRef.current = null;
    }

    const audioCtx = audioContextRef.current;
    if (audioCtx) {
      audioCtx.close().catch(() => {});
      audioContextRef.current = null;
    }

    const stream = mediaStreamRef.current;
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      mediaStreamRef.current = null;
    }

    const wsClient = wsClientRef.current;
    if (wsClient) {
      if (sendFlush) {
        wsClient.sendFlush();
      }
      wsClient.close();
      wsClientRef.current = null;
    }

    setMicInfo(null);
    setConnectionState('disconnected');
  }, []);

  const handleStopRecording = useCallback(() => {
    cleanupAudioAndSocket(true);
    setStatus('idle');
    setPartialText('');
  }, [cleanupAudioAndSocket]);

  const handleStartRecording = useCallback(async () => {
    setErrorMessage('');

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setStatus('error');
      setErrorMessage(
        'Your browser does not support getUserMedia audio capture. Use a modern browser on localhost or HTTPS.'
      );
      return;
    }

    if (!window.AudioContext && !window.webkitAudioContext) {
      setStatus('error');
      setErrorMessage('Your browser does not support the Web Audio API.');
      return;
    }

    // Ensure no lingering resources exist before starting a new session.
    cleanupAudioAndSocket(false);
    setStatus('requesting');

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
        video: false,
      });

      mediaStreamRef.current = stream;

      const [audioTrack] = stream.getAudioTracks();
      const settings = audioTrack ? audioTrack.getSettings() : {};

      if (audioTrack) {
        audioTrack.onended = () => {
          cleanupAudioAndSocket(false);
          setStatus('idle');
          setErrorMessage('Microphone stream ended unexpectedly.');
        };
      }

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioContext = new AudioCtx();
      audioContextRef.current = audioContext;

      if (audioContext.state === 'suspended') {
        await audioContext.resume();
      }

      await audioContext.audioWorklet.addModule('/audio-processor.js');

      const sourceNode = audioContext.createMediaStreamSource(stream);
      sourceNodeRef.current = sourceNode;

      const workletNode = new AudioWorkletNode(audioContext, 'pcm16-resampler-processor', {
        processorOptions: {
          targetSampleRate: TARGET_SAMPLE_RATE,
          chunkSize: Math.round(TARGET_SAMPLE_RATE * 0.1), // 100 ms chunks = 1600 samples = 3200 bytes
        },
      });
      workletNodeRef.current = workletNode;

      setConnectionState('connecting');

      const wsClient = createSTTWebSocket({
        url: WS_URL,
        onOpen: () => {
          // Wait for backend "status: connected" confirming Sarvam handshake succeeded.
        },
        onEvent: (event) => {
          if (event.type === 'status' && event.state === 'connected') {
            setConnectionState('connected');
            return;
          }
          if (event.type === 'session.begin') {
            setConnectionState('connected');
            return;
          }
          if (event.type === 'transcript.partial') {
            setPartialText(event.text || '');
            return;
          }
          if (event.type === 'transcript.final') {
            const text = (event.text || '').trim();
            if (text) {
              const id = `user-${nextMessageIdRef.current++}`;
              setMessages((prev) => [...prev, { id, role: 'user', text, status: 'done' }]);
            }
            setPartialText('');
            return;
          }
          if (event.type === 'assistant.start') {
            const id = `assistant-${event.id}`;
            setMessages((prev) => {
              if (prev.some((msg) => msg.id === id)) {
                return prev;
              }
              return [...prev, { id, role: 'assistant', text: '', status: 'streaming' }];
            });
            return;
          }
          if (event.type === 'assistant.chunk') {
            const id = `assistant-${event.id}`;
            const chunk = event.text || '';
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === id ? { ...msg, text: msg.text + chunk, status: 'streaming' } : msg
              )
            );
            return;
          }
          if (event.type === 'assistant.final') {
            const id = `assistant-${event.id}`;
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === id
                  ? { ...msg, text: event.text ?? msg.text, status: 'done' }
                  : msg
              )
            );
            return;
          }
          if (event.type === 'assistant.error') {
            const id = `assistant-${event.id}`;
            const message = event.message || 'Failed to generate assistant response.';
            setMessages((prev) => {
              if (prev.some((msg) => msg.id === id)) {
                return prev.map((msg) =>
                  msg.id === id ? { ...msg, text: message, status: 'error' } : msg
                );
              }
              return [...prev, { id, role: 'assistant', text: message, status: 'error' }];
            });
            return;
          }
          if (event.type === 'error') {
            setErrorMessage(event.message || 'Transcription error occurred.');
            if (event.is_fatal) {
              cleanupAudioAndSocket(false);
              setConnectionState('error');
              setStatus('error');
            }
          }
        },
        onError: (msg) => {
          setErrorMessage(msg);
          setConnectionState('error');
        },
        onClose: ({ intentional }) => {
          if (!intentional) {
            cleanupAudioAndSocket(false);
            setStatus('error');
            setConnectionState('disconnected');
            setErrorMessage((prev) => prev || 'Disconnected from transcription backend.');
          }
        },
      });
      wsClientRef.current = wsClient;

      workletNode.port.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
          wsClient.sendAudioChunk(event.data);
        }
      };

      // Connect source -> worklet only (do NOT connect to audioContext.destination to avoid echo).
      sourceNode.connect(workletNode);

      setMicInfo({
        label: audioTrack?.label || 'Default Microphone',
        sampleRate: audioContext.sampleRate || settings.sampleRate || null,
        channelCount: settings.channelCount ?? 1,
      });
      setStatus('recording');
    } catch (err) {
      cleanupAudioAndSocket(false);
      setStatus('error');
      setErrorMessage(formatMicrophoneError(err));
    }
  }, [cleanupAudioAndSocket]);

  const handleClearTranscript = useCallback(() => {
    setMessages([]);
    setPartialText('');
    if (wsClientRef.current) {
      wsClientRef.current.sendClearHistory();
    }
  }, []);

  useEffect(() => {
    return () => {
      cleanupAudioAndSocket(false);
    };
  }, [cleanupAudioAndSocket]);

  const isRecording = status === 'recording';
  const isStarting = status === 'requesting';

  const connectionLabel = {
    disconnected: 'STT: Offline',
    connecting: 'STT: Connecting...',
    connected: 'STT: Live (saaras:v4)',
    error: 'STT: Error',
  }[connectionState];

  return (
    <main className="app-shell">
      <header className="app-header">
        <div>
          <p className="eyebrow">AI E-commerce Voice Agent • Phase 1</p>
          <h1>Real-Time Speech-to-Text</h1>
        </div>

        <div className="status-group">
          <span className={`status-pill status-pill--${isRecording ? 'live' : status === 'error' ? 'error' : 'idle'}`}>
            <span className="status-dot" aria-hidden="true" />
            {isRecording ? 'Listening' : isStarting ? 'Starting' : status === 'error' ? 'Error' : 'Ready'}
          </span>
          <span className={`status-pill status-pill--${connectionState === 'connected' ? 'connected' : connectionState === 'error' ? 'error' : 'neutral'}`}>
            {connectionLabel}
          </span>
        </div>
      </header>

      {errorMessage && (
        <div className="error-banner" role="alert">
          {errorMessage}
        </div>
      )}

      <Microphone
        isRecording={isRecording}
        isStarting={isStarting}
        disabled={false}
        micInfo={micInfo}
        onStart={handleStartRecording}
        onStop={handleStopRecording}
      />

      <Transcript
        messages={messages}
        partialText={partialText}
        onClear={handleClearTranscript}
      />
    </main>
  );
}

export default App;
