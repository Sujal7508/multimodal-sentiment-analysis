"""Map fine-grained emotion labels from each model onto 3-class sentiment."""

EMOTION_TO_SENTIMENT = {
    "joy": "positive",
    "happy": "positive",
    "hap": "positive",
    "surprise": "positive",
    "love": "positive",
    "anger": "negative",
    "angry": "negative",
    "ang": "negative",
    "disgust": "negative",
    "fear": "negative",
    "sadness": "negative",
    "sad": "negative",
    "neutral": "neutral",
    "neu": "neutral",
}
SENTIMENTS = ("positive", "negative", "neutral")


def to_sentiment(emotion_scores: dict[str, float]) -> dict[str, float]:
    out = dict.fromkeys(SENTIMENTS, 0.0)
    for emotion, score in emotion_scores.items():
        out[EMOTION_TO_SENTIMENT.get(emotion.lower(), "neutral")] += score
    total = sum(out.values()) or 1.0
    return {k: v / total for k, v in out.items()}
