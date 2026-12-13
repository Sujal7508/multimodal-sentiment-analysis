import type { Prediction, PredictResponse, Stats } from "./types";

const BASE = "/api/v1";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail ?? `Request failed (${res.status})`);
  }
  return res.status === 204 ? (undefined as T) : res.json();
}

export interface PredictInput {
  text?: string;
  image?: File | null;
  audio?: File | null;
  explain?: boolean;
}

export function predict({ text, image, audio, explain }: PredictInput): Promise<PredictResponse> {
  const form = new FormData();
  if (text) form.append("text", text);
  if (image) form.append("image", image);
  if (audio) form.append("audio", audio);
  form.append("explain", String(Boolean(explain)));
  return request("/predict/multimodal", { method: "POST", body: form });
}

export const listPredictions = (label?: string) =>
  request<Prediction[]>(`/predictions${label ? `?label=${label}` : ""}`);
export const getStats = () => request<Stats>("/predictions/stats");
export const deletePrediction = (id: number) => request<void>(`/predictions/${id}`, { method: "DELETE" });
