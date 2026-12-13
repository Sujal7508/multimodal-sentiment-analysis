from app.agents.graph import route, sentiment_graph


def test_route_selects_present_modalities():
    assert route({"text": "hi", "audio": b"x"}) == ["text", "audio"]


def test_graph_text_only():
    state = sentiment_graph.invoke({"text": "I love this", "explain": True})
    assert state["label"] == "positive"
    assert list(state["per_modality"]) == ["text"]
    assert "positive" in state["explanation"]


def test_graph_all_modalities():
    state = sentiment_graph.invoke({"text": "terrible day", "image": b"\x01\x02", "audio": b"\x03\x04"})
    assert set(state["per_modality"]) == {"text", "image", "audio"}
    assert abs(sum(state["fused"].values()) - 1) < 1e-6
