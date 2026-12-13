export type Sentiment = "positive" | "negative" | "neutral";
export type Modality = "text" | "image" | "audio";

export interface ModalityResult {
  modality: Modality;
  label: Sentiment;
  scores: Record<Sentiment, number>;
}

export interface Prediction {
  id: number;
  label: Sentiment;
  confidence: number;
  scores: Record<Sentiment, number>;
  modalities: Modality[];
  explanation: string | null;
  created_at: string;
}

export interface PredictResponse extends Prediction {
  per_modality: ModalityResult[];
}

export interface Stats {
  total: number;
  by_label: Partial<Record<Sentiment, number>>;
}
