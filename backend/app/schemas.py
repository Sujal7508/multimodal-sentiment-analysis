from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

LABELS = ["positive", "negative", "neutral"]


class ModalityResult(BaseModel):
    modality: str
    label: str
    scores: dict[str, float]


class PredictionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    label: str
    confidence: float = Field(ge=0, le=1)
    scores: dict[str, float]
    modalities: list[str]
    explanation: str | None = None
    created_at: datetime


class PredictResponse(PredictionOut):
    per_modality: list[ModalityResult]


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=5000)


class StatsOut(BaseModel):
    total: int
    by_label: dict[str, int]
