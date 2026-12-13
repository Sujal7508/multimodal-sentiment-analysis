import type { Sentiment } from "../types";

const COLORS: Record<Sentiment, string> = { positive: "#16a34a", negative: "#dc2626", neutral: "#6b7280" };

export function ScoreBars({ scores }: { scores: Record<Sentiment, number> }) {
  return (
    <div className="bars">
      {(Object.keys(COLORS) as Sentiment[]).map((s) => (
        <div key={s} className="bar-row">
          <span className="bar-label">{s}</span>
          <div className="bar-track">
            <div
              className="bar-fill"
              role="meter"
              aria-label={`${s} score`}
              aria-valuenow={Math.round((scores[s] ?? 0) * 100)}
              style={{ width: `${(scores[s] ?? 0) * 100}%`, background: COLORS[s] }}
            />
          </div>
          <span className="bar-value">{((scores[s] ?? 0) * 100).toFixed(1)}%</span>
        </div>
      ))}
    </div>
  );
}
