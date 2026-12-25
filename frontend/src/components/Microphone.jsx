function Microphone({ isRecording, isStarting, disabled, micInfo, onStart, onStop }) {
  const handleClick = () => {
    if (isRecording) {
      onStop();
    } else {
      onStart();
    }
  };

  return (
    <div className="mic-panel">
      <button
        type="button"
        className={`mic-button ${isRecording ? 'mic-button--active' : ''}`}
        onClick={handleClick}
        disabled={disabled || isStarting}
        aria-label={isRecording ? 'Stop recording' : 'Start recording'}
        aria-pressed={isRecording}
      >
        <span className="mic-button__pulse" aria-hidden="true" />
        <svg
          className="mic-button__icon"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          {isRecording ? (
            <rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor" />
          ) : (
            <>
              <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
              <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
              <line x1="12" y1="19" x2="12" y2="22" />
            </>
          )}
        </svg>
      </button>

      <p className="mic-label">
        {isStarting
          ? 'Requesting microphone access...'
          : isRecording
            ? 'Listening — click to stop'
            : 'Click the microphone to start speaking'}
      </p>

      {micInfo && (
        <div className="mic-meta" aria-live="polite">
          <span>Device: {micInfo.label}</span>
          <span>Rate: {micInfo.sampleRate ? `${micInfo.sampleRate} Hz` : 'browser default'}</span>
          <span>Channels: {micInfo.channelCount ?? 'auto'}</span>
        </div>
      )}
    </div>
  );
}

export default Microphone;
