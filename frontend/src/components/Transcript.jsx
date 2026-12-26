function Transcript({
  messages,
  partialText,
  voiceEnabled,
  isMuted,
  isAssistantActive,
  audioPlayback,
  onToggleVoice,
  onToggleMute,
  onInterrupt,
  onClear,
}) {
  const hasContent = messages.length > 0 || partialText.length > 0;

  return (
    <section className="transcript-card" aria-label="Conversation">
      <div className="transcript-card__header">
        <h2>Conversation</h2>

        <div className="voice-controls">
          <button
            type="button"
            className={`control-button ${voiceEnabled ? 'control-button--active' : ''}`}
            onClick={onToggleVoice}
            aria-pressed={voiceEnabled}
          >
            {voiceEnabled ? 'Voice On' : 'Voice Off'}
          </button>

          <button
            type="button"
            className={`control-button ${isMuted ? 'control-button--muted' : ''}`}
            onClick={onToggleMute}
            aria-pressed={isMuted}
          >
            {isMuted ? 'Unmute' : 'Mute'}
          </button>

          {isAssistantActive && (
            <button
              type="button"
              className="control-button control-button--interrupt"
              onClick={onInterrupt}
            >
              Stop
            </button>
          )}

          <button
            type="button"
            className="clear-button"
            onClick={onClear}
            disabled={!hasContent}
          >
            Clear
          </button>
        </div>
      </div>

      <div className="transcript-card__body" aria-live="polite">
        {!hasContent ? (
          <p className="transcript-placeholder">
            Click the microphone button and start speaking — your speech and the assistant&apos;s replies will appear and play automatically here.
          </p>
        ) : (
          <div className="message-list">
            {messages.map((message) => {
              const isAudioTurn =
                message.role === 'assistant' && message.turnId === audioPlayback.turnId;
              const isWaitingAudio = isAudioTurn && audioPlayback.state === 'waiting';
              const isSpeaking = isAudioTurn && audioPlayback.state === 'speaking';

              return (
                <article
                  key={message.id}
                  className={`message-block message-block--${message.role} ${
                    message.status === 'error' ? 'message-block--error' : ''
                  } ${message.status === 'cancelled' ? 'message-block--cancelled' : ''}`}
                >
                  <div className="message-block__meta">
                    <span className="message-block__role">
                      {message.role === 'user' ? 'You' : 'Assistant'}
                    </span>

                    {isWaitingAudio && (
                      <span className="audio-badge audio-badge--waiting">
                        Preparing audio...
                      </span>
                    )}
                    {isSpeaking && (
                      <span className="audio-badge audio-badge--speaking">
                        <span className="speaking-bars" aria-hidden="true">
                          <span />
                          <span />
                          <span />
                        </span>
                        Speaking
                      </span>
                    )}
                    {message.status === 'cancelled' && (
                      <span className="audio-badge audio-badge--cancelled">Interrupted</span>
                    )}
                  </div>

                  <p className="message-block__text">
                    {message.text ||
                      (message.status === 'streaming'
                        ? 'Thinking...'
                        : message.status === 'cancelled'
                          ? 'Response interrupted.'
                          : '')}
                    {message.status === 'streaming' && message.text && (
                      <span className="typing-dot" aria-hidden="true" />
                    )}
                  </p>

                  {message.audioError && (
                    <p className="message-audio-error">Audio unavailable: {message.audioError}</p>
                  )}
                </article>
              );
            })}

            {partialText && (
              <article className="message-block message-block--user message-block--partial">
                <div className="message-block__meta">
                  <span className="message-block__role">You (listening...)</span>
                </div>
                <p className="message-block__text transcript-partial">
                  {partialText}
                  <span className="typing-dot" aria-hidden="true" />
                </p>
              </article>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

export default Transcript;
