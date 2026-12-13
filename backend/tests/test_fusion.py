import pytest

from app.ml.fusion import late_fusion, top_label
from app.ml.labels import to_sentiment


def test_to_sentiment_maps_and_normalises():
    out = to_sentiment({"joy": 0.6, "anger": 0.2, "neutral": 0.2})
    assert out["positive"] == pytest.approx(0.6)
    assert sum(out.values()) == pytest.approx(1.0)


def test_unknown_emotion_falls_back_to_neutral():
    assert to_sentiment({"confused": 1.0})["neutral"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "results,expected",
    [
        ({"text": {"positive": 0.9, "negative": 0.05, "neutral": 0.05}}, "positive"),
        (
            {
                "text": {"positive": 0.2, "negative": 0.7, "neutral": 0.1},
                "image": {"positive": 0.6, "negative": 0.3, "neutral": 0.1},
            },
            "negative",
        ),
    ],
)
def test_late_fusion_label(results, expected):
    fused = late_fusion(results, {"text": 0.5, "image": 0.3, "audio": 0.2})
    assert top_label(fused)[0] == expected
    assert sum(fused.values()) == pytest.approx(1.0)


def test_weights_renormalise_for_missing_modalities():
    fused = late_fusion({"audio": {"positive": 1.0, "negative": 0.0, "neutral": 0.0}}, {"text": 0.5, "audio": 0.2})
    assert fused["positive"] == pytest.approx(1.0)


def test_empty_results_raise():
    with pytest.raises(ValueError):
        late_fusion({}, {})
