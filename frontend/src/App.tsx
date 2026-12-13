import { useState } from "react";
import { History } from "./components/History";
import { PredictForm } from "./components/PredictForm";
import { ResultCard } from "./components/ResultCard";
import type { PredictResponse } from "./types";

export default function App() {
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [refreshKey, setRefreshKey] = useState(0);

  return (
    <main>
      <h1>Multimodal Sentiment Analysis</h1>
      <p className="sub">Text · Face image · Speech, fused with a LangGraph pipeline</p>
      <div className="grid">
        <PredictForm onResult={(r) => { setResult(r); setRefreshKey((k) => k + 1); }} />
        {result && <ResultCard result={result} />}
      </div>
      <History refreshKey={refreshKey} />
    </main>
  );
}
