import io

import torchaudio
from transformers import pipeline

from app.ml.base import SentimentModel
from app.ml.labels import to_sentiment

TARGET_SR = 16_000


class AudioSentimentModel(SentimentModel):
    """wav2vec2 speech-emotion-recognition model mapped to sentiment."""

    modality = "audio"

    def __init__(self, model_name: str):
        self.pipe = pipeline("audio-classification", model=model_name, top_k=None)

    def predict(self, data: bytes) -> dict[str, float]:
        waveform, sr = torchaudio.load(io.BytesIO(data))
        waveform = waveform.mean(dim=0)  # stereo -> mono
        if sr != TARGET_SR:
            waveform = torchaudio.functional.resample(waveform, sr, TARGET_SR)
        results = self.pipe({"raw": waveform.numpy(), "sampling_rate": TARGET_SR})
        return to_sentiment({r["label"]: r["score"] for r in results})
