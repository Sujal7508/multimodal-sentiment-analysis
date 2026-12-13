import type { PredictResponse } from "../types";
import { ScoreBars } from "./ScoreBars";

export function ResultCard({ result }: { result: PredictResponse }) {
  return (
    <section className="card" aria-label="Result">
      <h2>
        Sentiment: <span data-testid="result-label" className={`tag ${result.label}`}>{result.label}</span>
        <small> ({(result.confidence * 100).toFixed(1)}% confidence)</small>
      </h2>
      <ScoreBars scores={result.scores} />
      <h3>Per modality</h3>
      <ul className="modalities">
        {result.per_modality.map((m) => (
          <li key={m.modality}>
            <strong>{m.modality}</strong>: <span className={`tag ${m.label}`}>{m.label}</span>
          </li>
        ))}
      </ul>
      {result.explanation && <p className="explanation">{result.explanation}</p>}
    </section>
  );
}
