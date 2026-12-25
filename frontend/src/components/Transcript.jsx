function Transcript({ finalSegments, partialText, onClear }) {
  const hasContent = finalSegments.length > 0 || partialText.length > 0;

  return (
    <section className="transcript-card" aria-label="Live transcript">
      <div className="transcript-card__header">
        <h2>Live Transcript</h2>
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
            Click the microphone button and start speaking — your words will appear here in real time.
          </p>
        ) : (
          <div className="transcript-lines">
            {finalSegments.map((segment) => (
              <p key={segment.id} className="transcript-final">
                {segment.text}
              </p>
            ))}
            {partialText && (
              <p className="transcript-partial">
                {partialText}
                <span className="typing-dot" aria-hidden="true" />
              </p>
            )}
          </div>
        )}
      </div>
    </section>
  );
}

export default Transcript;
