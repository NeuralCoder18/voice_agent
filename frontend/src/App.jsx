import { useCallback, useEffect, useRef, useState } from 'react';
import Microphone from './components/Microphone.jsx';
import Transcript from './components/Transcript.jsx';
import { createAudioPlayer } from './services/audioPlayer.js';
import { createSTTWebSocket } from './services/websocket.js';
import EvaluationDashboard from './EvaluationDashboard.jsx';
import './components/EvaluationDashboard.css';

const TARGET_SAMPLE_RATE = 16000;
const MAX_EVALUATION_METRICS = 100;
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
  const [voiceEnabled, setVoiceEnabled] = useState(true);
  const [isMuted, setIsMuted] = useState(false);
  const [audioPlayback, setAudioPlayback] = useState({ state: 'idle', turnId: null });
  const [evaluationMetrics, setEvaluationMetrics] = useState([]);
  const [interruptionStats, setInterruptionStats] = useState({
    totalInterruptions: 0,
    cancelledTurns: 0,
    interruptedTurns: 0,
    staleChunksDiscarded: 0,
  });

  const mediaStreamRef = useRef(null);
  const audioContextRef = useRef(null);
  const sourceNodeRef = useRef(null);
  const workletNodeRef = useRef(null);
  const wsClientRef = useRef(null);
  const audioPlayerRef = useRef(null);
  const activeAssistantTurnIdRef = useRef(null);
  const pendingAssistantTextRef = useRef(new Map());
  const voiceEnabledRef = useRef(true);
  const nextMessageIdRef = useRef(1);

  const revealAssistantText = useCallback((turnId) => {
    const entry = pendingAssistantTextRef.current.get(turnId);
    if (!entry || entry.revealed) {
      return;
    }
    entry.revealed = true;
    const textToShow = entry.isFinal ? entry.finalText ?? entry.bufferedText : entry.bufferedText;
    const nextStatus = entry.isFinal ? 'done' : 'streaming';
    const id = `assistant-${turnId}`;
    setMessages((prev) =>
      prev.map((msg) =>
        msg.id === id && msg.status !== 'cancelled'
          ? { ...msg, text: textToShow, status: nextStatus }
          : msg
      )
    );
  }, []);

  useEffect(() => {
    voiceEnabledRef.current = voiceEnabled;
  }, [voiceEnabled]);

  useEffect(() => {
    const player = createAudioPlayer({
      onStateChange: (nextState) => {
        setAudioPlayback(nextState);
      },
      onPlaybackStarted: (turnId) => {
        if (turnId === null || turnId === undefined) {
          return;
        }
        wsClientRef.current?.sendPlaybackStarted(turnId);
        revealAssistantText(turnId);
      },
    });
    audioPlayerRef.current = player;
    return () => {
      player.stop();
      audioPlayerRef.current = null;
    };
  }, [revealAssistantText]);

  const cleanupAudioAndSocket = useCallback((sendFlush = false) => {
    audioPlayerRef.current?.stop();
    activeAssistantTurnIdRef.current = null;
    pendingAssistantTextRef.current.clear();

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
    setEvaluationMetrics([]);
    setInterruptionStats({
      totalInterruptions: 0,
      cancelledTurns: 0,
      interruptedTurns: 0,
      staleChunksDiscarded: 0,
    });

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
          wsClient.sendVoiceEnabled(voiceEnabledRef.current);
          wsClient.sendStartGreeting();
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
            const turnId = event.id;
            activeAssistantTurnIdRef.current = turnId;
            // Hold text until audio actually starts speaking when voice is enabled
            // so chat does not appear ahead of voice playback.
            pendingAssistantTextRef.current.set(turnId, {
              bufferedText: '',
              finalText: null,
              isFinal: false,
              revealed: !event.voice_enabled,
            });
            const id = `assistant-${turnId}`;
            setMessages((prev) => {
              const updated = prev.map((msg) =>
                msg.role === 'assistant' && msg.status === 'streaming'
                  ? { ...msg, status: 'cancelled' }
                  : msg
              );
              if (updated.some((msg) => msg.id === id)) {
                return updated;
              }
              return [
                ...updated,
                { id, turnId, role: 'assistant', text: '', status: 'streaming', audioError: '' },
              ];
            });
            if (event.voice_enabled) {
              audioPlayerRef.current?.startTurn(turnId);
            } else {
              audioPlayerRef.current?.stop();
            }
            return;
          }
          if (event.type === 'assistant.chunk') {
            if (event.id !== activeAssistantTurnIdRef.current) {
              return;
            }
            const id = `assistant-${event.id}`;
            const chunk = event.text || '';
            const entry = pendingAssistantTextRef.current.get(event.id);
            if (entry && !entry.revealed) {
              entry.bufferedText += chunk;
              return;
            }
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === id ? { ...msg, text: msg.text + chunk, status: 'streaming' } : msg
              )
            );
            return;
          }
          if (event.type === 'assistant.final') {
            if (event.id !== activeAssistantTurnIdRef.current) {
              return;
            }
            const entry = pendingAssistantTextRef.current.get(event.id);
            if (entry && !entry.revealed) {
              entry.finalText = event.text ?? entry.bufferedText;
              entry.isFinal = true;
              return;
            }
            const id = `assistant-${event.id}`;
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === id ? { ...msg, text: event.text ?? msg.text, status: 'done' } : msg
              )
            );
            return;
          }
          if (event.type === 'interruption.triggered') {
            pendingAssistantTextRef.current.delete(event.id);
            if (event.id === activeAssistantTurnIdRef.current) {
              activeAssistantTurnIdRef.current = null;
            }
            if (audioPlayerRef.current?.isActiveFor(event.id)) {
              audioPlayerRef.current.stop();
            }
            return;
          }
          if (event.type === 'assistant.cancelled') {
            pendingAssistantTextRef.current.delete(event.id);
            if (event.id === activeAssistantTurnIdRef.current) {
              activeAssistantTurnIdRef.current = null;
            }
            if (audioPlayerRef.current?.isActiveFor(event.id)) {
              audioPlayerRef.current.stop();
            }
            const id = `assistant-${event.id}`;
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === id && msg.status !== 'done'
                  ? { ...msg, status: 'cancelled' }
                  : msg
              )
            );
            return;
          }
          if (event.type === 'assistant.error') {
            if (event.id !== activeAssistantTurnIdRef.current) {
              return;
            }
            audioPlayerRef.current?.stop();
            const id = `assistant-${event.id}`;
            const message = event.message || 'Failed to generate assistant response.';
            setMessages((prev) => {
              if (prev.some((msg) => msg.id === id)) {
                return prev.map((msg) =>
                  msg.id === id ? { ...msg, text: message, status: 'error' } : msg
                );
              }
              return [
                ...prev,
                { id, turnId: event.id, role: 'assistant', text: message, status: 'error' },
              ];
            });
            return;
          }
          if (event.type === 'assistant.audio.start') {
            if (event.id !== activeAssistantTurnIdRef.current) {
              return;
            }
            if (!audioPlayerRef.current?.isActiveFor(event.id)) {
              audioPlayerRef.current?.startTurn(event.id);
            }
            return;
          }
          if (event.type === 'assistant.audio.chunk') {
            if (event.id !== activeAssistantTurnIdRef.current) {
              return;
            }
            audioPlayerRef.current?.addChunk({
              turnId: event.id,
              segment: event.segment,
              audio: event.audio,
            });
            return;
          }
          if (event.type === 'assistant.audio.segment_end') {
            if (event.id !== activeAssistantTurnIdRef.current) {
              return;
            }
            audioPlayerRef.current?.endSegment({
              turnId: event.id,
              segment: event.segment,
            });
            return;
          }
          if (event.type === 'assistant.audio.final') {
            if (event.id !== activeAssistantTurnIdRef.current) {
              return;
            }
            // Fallback: reveal text if audio stream finished without emitting 'speaking'.
            revealAssistantText(event.id);
            audioPlayerRef.current?.finishTurn(event.id);
            return;
          }
          if (event.type === 'assistant.audio.error') {
            if (event.id !== activeAssistantTurnIdRef.current) {
              return;
            }
            // Ensure user still receives the text reply when TTS fails.
            revealAssistantText(event.id);
            audioPlayerRef.current?.stop();
            const id = `assistant-${event.id}`;
            const audioError = event.message || 'Speech synthesis failed.';
            setMessages((prev) =>
              prev.map((msg) => (msg.id === id ? { ...msg, audioError } : msg))
            );
            return;
          }
          if (event.type === 'assistant.metrics') {
            setEvaluationMetrics((prev) => {
              const existingIndex = prev.findIndex((item) => item.id === event.id);
              if (existingIndex !== -1) {
                const updated = [...prev];
                updated[existingIndex] = { ...updated[existingIndex], ...event };
                return updated;
              }
              return [event, ...prev].slice(0, MAX_EVALUATION_METRICS);
            });
            return;
          }
          if (event.type === 'assistant.metrics.update') {
            setEvaluationMetrics((prev) => {
              const existingIndex = prev.findIndex((item) => item.id === event.id);
              if (existingIndex === -1) {
                return prev;
              }
              const updated = [...prev];
              updated[existingIndex] = {
                ...updated[existingIndex],
                ...(event.browser_playback_start_ms !== undefined
                  ? { browser_playback_start_ms: event.browser_playback_start_ms }
                  : {}),
                ...(event.speech_end_to_browser_playback_ms !== undefined
                  ? { speech_end_to_browser_playback_ms: event.speech_end_to_browser_playback_ms }
                  : {}),
              };
              return updated;
            });
            return;
          }
          if (event.type === 'evaluation.interruption') {
            setInterruptionStats((prev) => ({
              totalInterruptions:
                typeof event.total_interruptions === 'number'
                  ? event.total_interruptions
                  : prev.totalInterruptions + 1,
              cancelledTurns:
                typeof event.cancelled_turns === 'number'
                  ? event.cancelled_turns
                  : prev.cancelledTurns,
              interruptedTurns:
                typeof event.interrupted_turns === 'number'
                  ? event.interrupted_turns
                  : prev.interruptedTurns,
              staleChunksDiscarded:
                typeof event.stale_chunks_discarded === 'number'
                  ? event.stale_chunks_discarded
                  : prev.staleChunksDiscarded,
            }));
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

  const handleToggleVoice = useCallback(() => {
    setVoiceEnabled((prev) => {
      const next = !prev;
      voiceEnabledRef.current = next;
      if (!next) {
        audioPlayerRef.current?.stop();
      }
      wsClientRef.current?.sendVoiceEnabled(next);
      return next;
    });
  }, []);

  const handleToggleMute = useCallback(() => {
    setIsMuted((prev) => {
      const next = !prev;
      audioPlayerRef.current?.setMuted(next);
      return next;
    });
  }, []);

  const handleInterrupt = useCallback(() => {
    audioPlayerRef.current?.stop();
    wsClientRef.current?.sendInterrupt();
    const activeId = activeAssistantTurnIdRef.current;
    activeAssistantTurnIdRef.current = null;
    if (activeId !== null) {
      setMessages((prev) =>
        prev.map((msg) =>
          msg.id === `assistant-${activeId}` && msg.status !== 'done'
            ? { ...msg, status: 'cancelled' }
            : msg
        )
      );
    }
  }, []);

  const handleClearTranscript = useCallback(() => {
    audioPlayerRef.current?.stop();
    activeAssistantTurnIdRef.current = null;
    pendingAssistantTextRef.current.clear();
    setMessages([]);
    setPartialText('');
    wsClientRef.current?.sendClearHistory();
  }, []);

  useEffect(() => {
    return () => {
      cleanupAudioAndSocket(false);
    };
  }, [cleanupAudioAndSocket]);

  const isRecording = status === 'recording';
  const isStarting = status === 'requesting';
  const isAssistantActive =
    messages.some((msg) => msg.role === 'assistant' && msg.status === 'streaming') ||
    audioPlayback.state !== 'idle';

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
          <p className="eyebrow">AI Voice Agent</p>
          <h1>Real-Time Voice Assistant</h1>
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
        voiceEnabled={voiceEnabled}
        isMuted={isMuted}
        isAssistantActive={isAssistantActive}
        audioPlayback={audioPlayback}
        onToggleVoice={handleToggleVoice}
        onToggleMute={handleToggleMute}
        onInterrupt={handleInterrupt}
        onClear={handleClearTranscript}
      />

      <EvaluationDashboard
        metrics={evaluationMetrics}
        interruptionStats={interruptionStats}
        interruptionCount={interruptionStats.totalInterruptions}
      />
    </main>
  );
}

export default App;
