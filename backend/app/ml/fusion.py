"""Late fusion: weighted average of per-modality sentiment distributions."""

from app.ml.labels import SENTIMENTS


def late_fusion(results: dict[str, dict[str, float]], weights: dict[str, float]) -> dict[str, float]:
    if not results:
        raise ValueError("at least one modality is required")
    active = {m: weights.get(m, 1.0) for m in results}
    norm = sum(active.values()) or 1.0
    fused = dict.fromkeys(SENTIMENTS, 0.0)
    for modality, scores in results.items():
        w = active[modality] / norm
        for s in SENTIMENTS:
            fused[s] += w * scores.get(s, 0.0)
    return fused


def top_label(scores: dict[str, float]) -> tuple[str, float]:
    label = max(scores, key=scores.get)
    return label, scores[label]
