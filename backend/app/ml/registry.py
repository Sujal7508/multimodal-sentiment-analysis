from functools import lru_cache

from app.config import get_settings
from app.ml.base import MockModel, SentimentModel


@lru_cache
def get_model(modality: str) -> SentimentModel:
    s = get_settings()
    if s.model_backend == "mock":
        return MockModel(modality)
    if modality == "text":
        from app.ml.text_model import TextSentimentModel

        return TextSentimentModel(s.text_model)
    if modality == "image":
        from app.ml.image_model import ImageSentimentModel

        return ImageSentimentModel(s.image_model)
    if modality == "audio":
        from app.ml.audio_model import AudioSentimentModel

        return AudioSentimentModel(s.audio_model)
    raise ValueError(f"unknown modality: {modality}")
