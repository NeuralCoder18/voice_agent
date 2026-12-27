
function validNumbers(values) {
  return values.filter((value) => typeof value === 'number' && Number.isFinite(value));
}

function average(values) {
  const valid = validNumbers(values);
  if (!valid.length) return null;
  return valid.reduce((sum, value) => sum + value, 0) / valid.length;
}

function maximum(values) {
  const valid = validNumbers(values);
  if (!valid.length) return null;
  return Math.max(...valid);
}

function percentile(values, p) {
  const valid = validNumbers(values).sort((a, b) => a - b);

  if (!valid.length) return null;

  const index = Math.ceil((p / 100) * valid.length) - 1;
  return valid[Math.max(0, index)];
}

function formatMs(value) {
  return typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(1)} ms` : '—';
}

function formatCount(value, decimals = 0) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return decimals > 0 ? value.toFixed(decimals) : String(Math.round(value));
}

function Metric({ label, value }) {
  return (
    <div className="eval-metric">
      <span>{label}</span>
      <strong>{formatMs(value)}</strong>
    </div>
  );
}

export default function EvaluationDashboard({
  metrics = [],
  interruptionStats = null,
  interruptionCount = 0,
}) {
  const latest = metrics[0];
  const totalInterruptions =
    typeof interruptionStats?.totalInterruptions === 'number'
      ? interruptionStats.totalInterruptions
      : interruptionCount;
  const cancelledTurns =
    typeof interruptionStats?.cancelledTurns === 'number'
      ? interruptionStats.cancelledTurns
      : 0;
  const staleChunksDiscarded =
    typeof interruptionStats?.staleChunksDiscarded === 'number'
      ? interruptionStats.staleChunksDiscarded
      : 0;

  const ttfaValues = metrics.map((item) => item.ttfa_ms);
  const speechEndToPlaybackValues = metrics.map(
    (item) => item.speech_end_to_browser_playback_ms
  );
  const sttFinalizationValues = metrics.map((item) => item.stt_finalization_ms);
  const llmTtftValues = metrics.map((item) => item.llm_ttft_ms);
  const ttsFirstAudioValues = metrics.map((item) => item.tts_first_audio_ms);
  const audioGapAvgValues = metrics.map((item) => item.avg_audio_gap_ms);
  const audioGapMaxValues = metrics.map((item) => item.max_audio_gap_ms);
  const estInputTokenValues = metrics.map((item) => item.est_input_tokens);
  const estOutputTokenValues = metrics.map((item) => item.est_output_tokens);

  const rollingMetrics = [
    { key: 'ttfa_ms', label: 'Time to first audio' },
    { key: 'speech_end_to_browser_playback_ms', label: 'Speech end to playback' },
    { key: 'llm_ttft_ms', label: 'LLM first token' },
    { key: 'total_ms', label: 'Backend total time' },
  ];

  return (
    <section className="evaluation-panel">
      <div className="evaluation-heading">
        <div>
          <p className="eyebrow">Performance monitoring</p>
          <h2>Adam Evaluation</h2>
        </div>
        <span className="eval-live-indicator">● Live</span>
      </div>

      {!latest && totalInterruptions === 0 ? (
        <p className="eval-empty">
          Start a conversation. Metrics will appear after Adam completes a turn.
        </p>
      ) : (
        <>
          {latest && (
            <p className="eval-turn">
              Latest completed turn: #{latest.id} · Total turns measured: {metrics.length}
            </p>
          )}

          <h3>Latency averages</h3>
          <div className="eval-grid">
            <Metric label="Average TTFA" value={average(ttfaValues)} />
            <Metric label="P50 TTFA" value={percentile(ttfaValues, 50)} />
            <Metric label="P90 TTFA" value={percentile(ttfaValues, 90)} />
            <Metric label="P95 TTFA" value={percentile(ttfaValues, 95)} />
            <Metric
              label="Avg speech-end to playback"
              value={average(speechEndToPlaybackValues)}
            />
            <Metric label="Avg STT finalization" value={average(sttFinalizationValues)} />
            <Metric label="Avg LLM TTFT" value={average(llmTtftValues)} />
            <Metric label="Avg TTS first audio" value={average(ttsFirstAudioValues)} />
          </div>

          <h3>Audio & usage</h3>
          <div className="eval-grid">
            <Metric label="Average audio gap" value={average(audioGapAvgValues)} />
            <Metric label="Maximum audio gap" value={maximum(audioGapMaxValues)} />
            <div className="eval-metric">
              <span>Avg est. input tokens</span>
              <strong>{formatCount(average(estInputTokenValues), 1)}</strong>
            </div>
            <div className="eval-metric">
              <span>Avg est. output tokens</span>
              <strong>{formatCount(average(estOutputTokenValues), 1)}</strong>
            </div>
          </div>

          <div className="eval-extra">
            <span>Total turns measured: <strong>{metrics.length}</strong></span>
            <span>Total interruptions: <strong>{totalInterruptions}</strong></span>
            <span>Cancelled turns: <strong>{cancelledTurns}</strong></span>
            <span>Stale chunks discarded: <strong>{staleChunksDiscarded}</strong></span>
            {latest && (
              <>
                <span>Latest TTS chars: <strong>{latest.tts_chars ?? '—'}</strong></span>
                <span>Latest output chars: <strong>{latest.output_chars ?? '—'}</strong></span>
                <span>
                  Latest browser playback: <strong>{formatMs(latest.browser_playback_start_ms)}</strong>
                </span>
              </>
            )}
          </div>

          {metrics.length > 0 && (
            <>
              <h3>Rolling performance</h3>
              <p className="eval-caption">
                Calculated from valid measurements across the last {metrics.length} completed turns.
                Token counts are character-based estimates.
              </p>

              <div className="eval-table-wrap">
                <table className="eval-table">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>P50</th>
                      <th>P90</th>
                      <th>P95</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rollingMetrics.map(({ key, label }) => {
                      const values = metrics.map((item) => item[key]);

                      return (
                        <tr key={key}>
                          <td>{label}</td>
                          <td>{formatMs(percentile(values, 50))}</td>
                          <td>{formatMs(percentile(values, 90))}</td>
                          <td>{formatMs(percentile(values, 95))}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </>
      )}
    </section>
  );
}
