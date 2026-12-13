import io

from PIL import Image
from transformers import pipeline

from app.ml.base import SentimentModel
from app.ml.labels import to_sentiment


class ImageSentimentModel(SentimentModel):
    """Facial-expression classifier (ViT) mapped to sentiment."""

    modality = "image"

    def __init__(self, model_name: str):
        self.pipe = pipeline("image-classification", model=model_name, top_k=None)

    def predict(self, data: bytes) -> dict[str, float]:
        image = Image.open(io.BytesIO(data)).convert("RGB")
        return to_sentiment({r["label"]: r["score"] for r in self.pipe(image)})
