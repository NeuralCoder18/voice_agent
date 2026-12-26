/**
 * Central conversational audio playback manager.
 *
 * - Auto-plays incoming streamed MP3 sentence segments in strict FIFO order.
 * - Guarantees zero overlapping audio (one active HTMLAudioElement at a time).
 * - Drops any stale chunk whose turnId does not match the active turn.
 * - Stops immediately and clears all buffers on interruption or disconnect.
 */

function base64ToBytes(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

export function createAudioPlayer({ onStateChange } = {}) {
  let activeTurnId = null;
  let muted = false;
  let isPlaying = false;
  let streamFinished = false;
  let currentAudio = null;
  let currentUrl = null;
  let playbackState = 'idle'; // idle | waiting | speaking

  const segmentChunks = new Map(); // segmentIndex -> Uint8Array[]
  const readyQueue = []; // { turnId, url }

  function emitState(nextState, turnId = activeTurnId) {
    if (playbackState === nextState && nextState === 'idle') {
      return;
    }
    playbackState = nextState;
    onStateChange?.({ state: nextState, turnId });
  }

  function releaseCurrentAudio() {
    if (currentAudio) {
      currentAudio.onended = null;
      currentAudio.onerror = null;
      try {
        currentAudio.pause();
      } catch {
        // Ignore pause errors during teardown.
      }
      currentAudio.src = '';
      currentAudio = null;
    }
    if (currentUrl) {
      URL.revokeObjectURL(currentUrl);
      currentUrl = null;
    }
  }

  function playNext() {
    if (isPlaying) {
      return;
    }

    const next = readyQueue.shift();
    if (!next) {
      if (streamFinished || activeTurnId === null) {
        emitState('idle', null);
      } else {
        emitState('waiting', activeTurnId);
      }
      return;
    }

    // Extra stale-turn guard right before playback begins.
    if (next.turnId !== activeTurnId) {
      URL.revokeObjectURL(next.url);
      playNext();
      return;
    }

    isPlaying = true;
    const audio = new Audio(next.url);
    audio.muted = muted;
    currentAudio = audio;
    currentUrl = next.url;

    const handleDone = () => {
      releaseCurrentAudio();
      isPlaying = false;
      playNext();
    };

    audio.onended = handleDone;
    audio.onerror = handleDone;

    emitState('speaking', next.turnId);
    audio.play().catch(() => {
      // Browser autoplay restriction or interrupted play(); move on cleanly.
      handleDone();
    });
  }

  function stop() {
    activeTurnId = null;
    streamFinished = false;
    isPlaying = false;
    releaseCurrentAudio();

    segmentChunks.clear();
    while (readyQueue.length > 0) {
      const item = readyQueue.shift();
      URL.revokeObjectURL(item.url);
    }

    emitState('idle', null);
  }

  return {
    startTurn(turnId) {
      stop();
      activeTurnId = turnId;
      streamFinished = false;
      emitState('waiting', turnId);
    },

    addChunk({ turnId, segment, audio }) {
      if (turnId !== activeTurnId || !audio) {
        return;
      }
      const chunks = segmentChunks.get(segment) || [];
      chunks.push(base64ToBytes(audio));
      segmentChunks.set(segment, chunks);
    },

    endSegment({ turnId, segment }) {
      if (turnId !== activeTurnId) {
        return;
      }
      const chunks = segmentChunks.get(segment);
      segmentChunks.delete(segment);
      if (!chunks || chunks.length === 0) {
        return;
      }
      const blob = new Blob(chunks, { type: 'audio/mpeg' });
      const url = URL.createObjectURL(blob);
      readyQueue.push({ turnId, url });
      playNext();
    },

    finishTurn(turnId) {
      if (turnId !== activeTurnId) {
        return;
      }
      streamFinished = true;
      if (!isPlaying && readyQueue.length === 0) {
        emitState('idle', null);
      }
    },

    setMuted(nextMuted) {
      muted = Boolean(nextMuted);
      if (currentAudio) {
        currentAudio.muted = muted;
      }
    },

    stop,

    isActiveFor(turnId) {
      return turnId !== null && turnId === activeTurnId;
    },
  };
}
