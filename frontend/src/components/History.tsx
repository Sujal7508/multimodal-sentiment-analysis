import { useState } from "react";
import { deletePrediction, getStats, listPredictions } from "../api";
import { useAsync } from "../hooks";

export function History({ refreshKey }: { refreshKey: number }) {
  const [filter, setFilter] = useState("");
  const items = useAsync(() => listPredictions(filter || undefined), [filter, refreshKey]);
  const stats = useAsync(getStats, [refreshKey]);

  async function remove(id: number) {
    await deletePrediction(id);
    void items.reload();
    void stats.reload();
  }

  return (
    <section className="card" aria-label="History">
      <div className="history-head">
        <h2>History</h2>
        {stats.data && (
          <span data-testid="stats">
            {stats.data.total} total · {stats.data.by_label.positive ?? 0} positive · {stats.data.by_label.negative ?? 0} negative
          </span>
        )}
        <select aria-label="Filter by label" value={filter} onChange={(e) => setFilter(e.target.value)}>
          <option value="">All</option>
          <option value="positive">Positive</option>
          <option value="negative">Negative</option>
          <option value="neutral">Neutral</option>
        </select>
      </div>
      {items.error && <p role="alert" className="error">{items.error}</p>}
      <table>
        <thead>
          <tr><th>When</th><th>Modalities</th><th>Label</th><th>Confidence</th><th /></tr>
        </thead>
        <tbody>
          {items.data?.map((p) => (
            <tr key={p.id}>
              <td>{new Date(p.created_at).toLocaleString()}</td>
              <td>{p.modalities.join(", ")}</td>
              <td><span className={`tag ${p.label}`}>{p.label}</span></td>
              <td>{(p.confidence * 100).toFixed(1)}%</td>
              <td><button className="link" onClick={() => remove(p.id)} aria-label={`Delete prediction ${p.id}`}>Delete</button></td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
