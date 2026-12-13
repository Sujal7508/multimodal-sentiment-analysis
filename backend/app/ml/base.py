import hashlib
from abc import ABC, abstractmethod

from app.ml.labels import SENTIMENTS


class SentimentModel(ABC):
    modality: str

    @abstractmethod
    def predict(self, data) -> dict[str, float]:
        """Return a probability distribution over SENTIMENTS."""


class MockModel(SentimentModel):
    """Deterministic, dependency-free stand-in used in tests and CI."""

    def __init__(self, modality: str):
        self.modality = modality

    def predict(self, data) -> dict[str, float]:
        raw = data.encode() if isinstance(data, str) else bytes(data)
        if isinstance(data, str):
            low = data.lower()
            if any(w in low for w in ("love", "great", "happy", "awesome")):
                return {"positive": 0.8, "negative": 0.1, "neutral": 0.1}
            if any(w in low for w in ("hate", "bad", "sad", "terrible")):
                return {"positive": 0.1, "negative": 0.8, "neutral": 0.1}
        digest = hashlib.md5(raw).digest()
        vals = [b + 1 for b in digest[:3]]
        total = sum(vals)
        return {s: v / total for s, v in zip(SENTIMENTS, vals, strict=False)}
