/**
 * Central conversational audio playback manager.
 *
 * - Prefers MediaSource Extensions (MSE) for true chunk-level MP3 playback:
 *   starts speaking as soon as the FIRST audio chunk arrives and appends
 *   subsequent segments into a single continuous stream with no inter-segment gaps.
 * - Falls back automatically to ordered Blob/HTMLAudioElement playback when
 *   MSE (`audio/mpeg`) is unavailable in the browser.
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

function supportsMSEAudioMpeg() {
  return (
    typeof window !== 'undefined' &&
    typeof window.MediaSource !== 'undefined' &&
    typeof window.MediaSource.isTypeSupported === 'function' &&
    window.MediaSource.isTypeSupported('audio/mpeg')
  );
}

export function createAudioPlayer({ onStateChange, onPlaybackStarted } = {}) {
  let activeTurnId = null;
  let muted = false;
  let isPlaying = false;
  let isPaused = false;
  let streamFinished = false;
  let currentAudio = null;
  let currentUrl = null;
  let playbackState = 'idle'; // idle | waiting | speaking | paused
  let reportedPlaybackTurnId = null;

  // MSE streaming state
  let useMSE = false;
  let mediaSource = null;
  let sourceBuffer = null;
  let mseOpen = false;
  let mseEnded = false;
  let mseStartedPlayback = false;
  const mseAppendQueue = []; // Uint8Array[]

  // Blob fallback state
  const segmentChunks = new Map(); // segmentIndex -> Uint8Array[]
  const readyQueue = []; // { turnId, url }

  function emitState(nextState, turnId = activeTurnId) {
    if (playbackState === nextState && nextState === 'idle') {
      return;
    }
    playbackState = nextState;
    onStateChange?.({ state: nextState, turnId });
  }

  function handleActualPlaybackStart(turnId) {
    if (turnId === null || turnId !== activeTurnId) {
      return;
    }
    if (reportedPlaybackTurnId !== turnId) {
      reportedPlaybackTurnId = turnId;
      onPlaybackStarted?.(turnId);
    }
    if (!isPaused) {
      emitState('speaking', turnId);
    }
  }

  function releaseCurrentAudio() {
    if (currentAudio) {
      currentAudio.onplaying = null;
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

  function cleanupMSE() {
    mseOpen = false;
    mseEnded = false;
    mseStartedPlayback = false;
    mseAppendQueue.length = 0;

    if (sourceBuffer) {
      sourceBuffer.onupdateend = null;
      sourceBuffer.onerror = null;
      if (mediaSource && mediaSource.readyState === 'open') {
        try {
          if (sourceBuffer.updating) {
            sourceBuffer.abort();
          }
          mediaSource.removeSourceBuffer(sourceBuffer);
        } catch {
          // Ignore teardown errors when MediaSource is already closing.
        }
      }
      sourceBuffer = null;
    }

    if (mediaSource) {
      mediaSource.onsourceopen = null;
      mediaSource.onsourceended = null;
      mediaSource.onsourceclose = null;
      mediaSource = null;
    }
    useMSE = false;
  }

  function pumpMSEQueue() {
    if (!useMSE || !mediaSource || !sourceBuffer || !mseOpen) {
      return;
    }
    if (mediaSource.readyState !== 'open' || sourceBuffer.updating) {
      return;
    }

    if (mseAppendQueue.length > 0) {
      const nextChunk = mseAppendQueue.shift();
      try {
        sourceBuffer.appendBuffer(nextChunk);
      } catch {
        // If append fails (e.g., quota or corrupt frame), avoid locking the queue.
        if (mseAppendQueue.length > 0) {
          pumpMSEQueue();
        }
        return;
      }

      if (!mseStartedPlayback && !isPaused && currentAudio && activeTurnId !== null) {
        mseStartedPlayback = true;
        isPlaying = true;
        currentAudio.play().catch(() => {
          // Autoplay restriction or immediate interruption.
          if (activeTurnId !== null) {
            isPlaying = false;
          }
        });
      }
      return;
    }

    if (streamFinished && !mseEnded && mediaSource.readyState === 'open') {
      mseEnded = true;
      try {
        mediaSource.endOfStream();
      } catch {
        // Ignore if already ended.
      }
    }
  }

  function initMSE(turnId) {
    if (!supportsMSEAudioMpeg()) {
      return false;
    }
    try {
      const ms = new window.MediaSource();
      const url = URL.createObjectURL(ms);
      const audio = new Audio(url);
      audio.muted = muted;

      useMSE = true;
      mediaSource = ms;
      currentAudio = audio;
      currentUrl = url;
      mseOpen = false;
      mseEnded = false;
      mseStartedPlayback = false;

      audio.onplaying = () => {
        handleActualPlaybackStart(turnId);
      };

      audio.onended = () => {
        if (turnId !== activeTurnId) {
          return;
        }
        cleanupMSE();
        releaseCurrentAudio();
        isPlaying = false;
        emitState('idle', null);
      };

      audio.onerror = () => {
        if (turnId !== activeTurnId) {
          return;
        }
        cleanupMSE();
        releaseCurrentAudio();
        isPlaying = false;
        emitState('idle', null);
      };

      ms.onsourceopen = () => {
        if (turnId !== activeTurnId || mediaSource !== ms) {
          return;
        }
        try {
          const sb = ms.addSourceBuffer('audio/mpeg');
          sb.mode = 'sequence';
          sourceBuffer = sb;
          mseOpen = true;
          sb.onupdateend = () => {
            if (turnId !== activeTurnId) {
              return;
            }
            pumpMSEQueue();
          };
          sb.onerror = () => {
            if (turnId !== activeTurnId) {
              return;
            }
            pumpMSEQueue();
          };
          pumpMSEQueue();
        } catch {
          // Fall back cleanly if browser rejects audio/mpeg SourceBuffer creation.
          cleanupMSE();
          releaseCurrentAudio();
        }
      };

      return true;
    } catch {
      cleanupMSE();
      releaseCurrentAudio();
      return false;
    }
  }

  function playNext() {
    if (isPlaying || isPaused) {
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

    audio.onplaying = () => {
      handleActualPlaybackStart(next.turnId);
    };
    audio.onended = handleDone;
    audio.onerror = handleDone;

    audio.play().catch(() => {
      // Browser autoplay restriction or interrupted play(); move on cleanly.
      handleDone();
    });
  }

  function stop() {
    activeTurnId = null;
    reportedPlaybackTurnId = null;
    streamFinished = false;
    isPlaying = false;
    isPaused = false;
    cleanupMSE();
    releaseCurrentAudio();

    segmentChunks.clear();
    while (readyQueue.length > 0) {
      const item = readyQueue.shift();
      URL.revokeObjectURL(item.url);
    }

    emitState('idle', null);
  }

  function pause() {
    if (activeTurnId === null || isPaused) {
      return;
    }
    isPaused = true;
    if (currentAudio) {
      try {
        currentAudio.pause();
      } catch {
        // Ignore pause errors.
      }
    }
    emitState('paused', activeTurnId);
  }

  function resume() {
    if (activeTurnId === null || !isPaused) {
      return;
    }
    isPaused = false;
    if (currentAudio) {
      currentAudio.play().catch(() => {
        if (useMSE) {
          isPlaying = false;
          return;
        }
        releaseCurrentAudio();
        isPlaying = false;
        playNext();
      });
    } else if (useMSE) {
      pumpMSEQueue();
    } else {
      playNext();
    }
  }

  return {
    startTurn(turnId) {
      stop();
      activeTurnId = turnId;
      reportedPlaybackTurnId = null;
      streamFinished = false;
      emitState('waiting', turnId);
      initMSE(turnId);
    },

    addChunk({ turnId, segment, audio }) {
      if (turnId !== activeTurnId || !audio) {
        return;
      }
      const bytes = base64ToBytes(audio);
      if (useMSE) {
        mseAppendQueue.push(bytes);
        pumpMSEQueue();
        return;
      }
      const chunks = segmentChunks.get(segment) || [];
      chunks.push(bytes);
      segmentChunks.set(segment, chunks);
    },

    endSegment({ turnId, segment }) {
      if (turnId !== activeTurnId) {
        return;
      }
      if (useMSE) {
        // MSE plays continuously across segments; just ensure queue stays pumped.
        pumpMSEQueue();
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
      if (useMSE) {
        pumpMSEQueue();
        if (!mseStartedPlayback && mseAppendQueue.length === 0) {
          cleanupMSE();
          releaseCurrentAudio();
          emitState('idle', null);
        }
        return;
      }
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

    pause,

    resume,

    stop,

    isActiveFor(turnId) {
      return turnId !== null && turnId === activeTurnId;
    },
  };
}
