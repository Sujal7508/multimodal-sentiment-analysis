from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Multimodal Sentiment API"
    database_url: str = "postgresql+psycopg2://postgres:postgres@localhost:5432/sentiment"
    # "hf" loads real HuggingFace models, "mock" returns deterministic outputs (tests / CI)
    model_backend: str = "hf"
    text_model: str = "j-hartmann/emotion-english-distilroberta-base"
    image_model: str = "trpakov/vit-face-expression"
    audio_model: str = "superb/wav2vec2-base-superb-er"
    fusion_weights: dict[str, float] = {"text": 0.5, "image": 0.3, "audio": 0.2}
    openai_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    s3_bucket: str | None = None
    aws_region: str = "ap-south-1"
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
