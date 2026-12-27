const DEFAULT_WS_URL = 'ws://localhost:8000/ws/stt';

/**
 * Manages a single WebSocket connection to the FastAPI backend STT endpoint.
 * - Sends raw Int16 PCM binary frames (avoids ~33% base64 overhead).
 * - Receives structured JSON transcript & status events from the backend.
 */
export function createSTTWebSocket({ url = DEFAULT_WS_URL, onEvent, onOpen, onClose, onError }) {
  const socket = new WebSocket(url);
  socket.binaryType = 'arraybuffer';

  let intentionallyClosed = false;

  socket.onopen = () => {
    onOpen?.();
  };

  socket.onmessage = (event) => {
    if (typeof event.data !== 'string') {
      return;
    }
    try {
      const payload = JSON.parse(event.data);
      onEvent?.(payload);
    } catch {
      onError?.('Received malformed message from transcription server.');
    }
  };

  socket.onerror = () => {
    if (!intentionallyClosed) {
      onError?.('WebSocket connection error. Is the backend running on port 8000?');
    }
  };

  socket.onclose = (event) => {
    onClose?.({ code: event.code, reason: event.reason, intentional: intentionallyClosed });
  };

  return {
    sendAudioChunk(arrayBuffer) {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(arrayBuffer);
      }
    },

    sendFlush() {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ event: 'flush' }));
      }
    },

    sendClearHistory() {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ event: 'clear_history' }));
      }
    },

    sendInterrupt() {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ event: 'interrupt' }));
      }
    },

    sendVoiceEnabled(enabled) {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ event: 'set_voice_enabled', enabled: Boolean(enabled) }));
      }
    },

    sendStartGreeting() {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ event: 'start_greeting' }));
      }
    },

    sendPlaybackStarted(turnId) {
      if (socket.readyState === WebSocket.OPEN && turnId !== null && turnId !== undefined) {
        socket.send(JSON.stringify({ event: 'playback_started', turn_id: turnId }));
      }
    },

    close() {
      intentionallyClosed = true;
      if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
        socket.close(1000, 'client stopped recording');
      }
    },
  };
}
