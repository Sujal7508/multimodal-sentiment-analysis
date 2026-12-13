"""LangGraph workflow: route inputs -> per-modality inference -> fusion -> explanation."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.ml.fusion import late_fusion, top_label
from app.ml.registry import get_model


class SentimentState(TypedDict, total=False):
    text: str | None
    image: bytes | None
    audio: bytes | None
    explain: bool
    per_modality: dict[str, dict[str, float]]
    fused: dict[str, float]
    label: str
    confidence: float
    explanation: str | None


def _run(modality: str):
    def node(state: SentimentState) -> SentimentState:
        scores = get_model(modality).predict(state[modality])
        return {"per_modality": {**state.get("per_modality", {}), modality: scores}}

    return node


def route(state: SentimentState) -> list[str]:
    targets = [m for m in ("text", "image", "audio") if state.get(m)]
    return targets or [END]


def fuse(state: SentimentState) -> SentimentState:
    fused = late_fusion(state["per_modality"], get_settings().fusion_weights)
    label, conf = top_label(fused)
    return {"fused": fused, "label": label, "confidence": conf}


def explain(state: SentimentState) -> SentimentState:
    from app.agents.rag import build_question, get_rag_chain

    question = build_question(state["label"], state["per_modality"], state.get("text"))
    return {"explanation": get_rag_chain().invoke(question)}


def template_explain(state: SentimentState) -> SentimentState:
    agree = len({max(s, key=s.get) for s in state["per_modality"].values()}) == 1
    msg = f"Predicted {state['label']} with {state['confidence']:.0%} confidence. "
    msg += "All modalities agree." if agree else "Modalities disagree; fusion weights decided the result."
    return {"explanation": msg}


def choose_explainer(state: SentimentState) -> str:
    if state.get("explain") and get_settings().openai_api_key:
        return "explain"
    return "template_explain"


def build_graph():
    # Sequential modality nodes keep state merging simple; fan-out is decided by `route`.
    g = StateGraph(SentimentState)
    g.add_node("text", _run("text"))
    g.add_node("image", _run("image"))
    g.add_node("audio", _run("audio"))
    g.add_node("fuse", fuse)
    g.add_node("explain", explain)
    g.add_node("template_explain", template_explain)

    g.add_conditional_edges(START, lambda s: route(s)[0], ["text", "image", "audio", END])
    g.add_conditional_edges("text", lambda s: "image" if s.get("image") else ("audio" if s.get("audio") else "fuse"))
    g.add_conditional_edges("image", lambda s: "audio" if s.get("audio") else "fuse")
    g.add_edge("audio", "fuse")
    g.add_conditional_edges("fuse", choose_explainer, ["explain", "template_explain"])
    g.add_edge("explain", END)
    g.add_edge("template_explain", END)
    return g.compile()


sentiment_graph = build_graph()
