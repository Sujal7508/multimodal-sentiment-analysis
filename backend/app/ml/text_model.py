from transformers import pipeline

from app.ml.base import SentimentModel
from app.ml.labels import to_sentiment


class TextSentimentModel(SentimentModel):
    """Fine-tuned transformer (DistilRoBERTa/BERT) emotion classifier."""

    modality = "text"

    def __init__(self, model_name: str):
        self.pipe = pipeline("text-classification", model=model_name, top_k=None, truncation=True)

    def predict(self, data: str) -> dict[str, float]:
        results = self.pipe(data)[0]
        return to_sentiment({r["label"]: r["score"] for r in results})
