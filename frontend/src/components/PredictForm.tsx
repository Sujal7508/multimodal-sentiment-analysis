import { useState, type FormEvent } from "react";
import { predict } from "../api";
import type { PredictResponse } from "../types";

interface Props {
  onResult: (r: PredictResponse) => void;
}

export function PredictForm({ onResult }: Props) {
  const [text, setText] = useState("");
  const [image, setImage] = useState<File | null>(null);
  const [audio, setAudio] = useState<File | null>(null);
  const [explain, setExplain] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const empty = !text.trim() && !image && !audio;

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      onResult(await predict({ text: text.trim(), image, audio, explain }));
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <form className="card" onSubmit={submit} aria-label="Analyze sentiment">
      <label>
        Text
        <textarea value={text} onChange={(e) => setText(e.target.value)} placeholder="How are you feeling?" rows={4} />
      </label>
      <label>
        Face image
        <input type="file" accept="image/png,image/jpeg,image/webp" onChange={(e) => setImage(e.target.files?.[0] ?? null)} />
      </label>
      <label>
        Speech audio
        <input type="file" accept="audio/*" onChange={(e) => setAudio(e.target.files?.[0] ?? null)} />
      </label>
      <label className="inline">
        <input type="checkbox" checked={explain} onChange={(e) => setExplain(e.target.checked)} />
        Explain with LLM (RAG)
      </label>
      <button type="submit" disabled={empty || busy}>
        {busy ? "Analyzing…" : "Analyze"}
      </button>
      {error && <p role="alert" className="error">{error}</p>}
    </form>
  );
}
