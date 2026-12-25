function Transcript({ messages, partialText, onClear }) {
  const hasContent = messages.length > 0 || partialText.length > 0;

  return (
    <section className="transcript-card" aria-label="Conversation">
      <div className="transcript-card__header">
        <h2>Conversation</h2>
        <button
          type="button"
          className="clear-button"
          onClick={onClear}
          disabled={!hasContent}
        >
          Clear
        </button>
      </div>

      <div className="transcript-card__body" aria-live="polite">
        {!hasContent ? (
          <p className="transcript-placeholder">
            Click the microphone button and start speaking — your speech and the assistant&apos;s replies will appear here in real time.
          </p>
        ) : (
          <div className="message-list">
            {messages.map((message) => (
              <article
                key={message.id}
                className={`message-block message-block--${message.role} ${
                  message.status === 'error' ? 'message-block--error' : ''
                }`}
              >
                <span className="message-block__role">
                  {message.role === 'user' ? 'You' : 'Assistant'}
                </span>
                <p className="message-block__text">
                  {message.text || (message.status === 'streaming' ? 'Thinking...' : '')}
                  {message.status === 'streaming' && message.text && (
                    <span className="typing-dot" aria-hidden="true" />
                  )}
                </p>
              </article>
            ))}

            {partialText && (
              <article className="message-block message-block--user message-block--partial">
                <span className="message-block__role">You (listening...)</span>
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
