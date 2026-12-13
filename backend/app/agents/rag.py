"""LangChain RAG chain that explains a fused prediction using an emotion-cue knowledge base."""

from functools import lru_cache
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter

from app.config import get_settings

KB_DIR = Path(__file__).parent / "knowledge"

PROMPT = ChatPromptTemplate.from_template(
    """You explain the output of a multimodal sentiment model.
Use ONLY the context below. Keep it to 2-3 sentences.

Context:
{context}

Question:
{question}"""
)


def _format_docs(docs) -> str:
    return "\n\n".join(d.page_content for d in docs)


@lru_cache
def get_retriever(k: int = 3):
    splitter = MarkdownHeaderTextSplitter([("#", "h1"), ("##", "h2")])
    docs = []
    for path in KB_DIR.glob("*.md"):
        docs.extend(splitter.split_text(path.read_text()))
    store = FAISS.from_documents(docs, OpenAIEmbeddings(api_key=get_settings().openai_api_key))
    return store.as_retriever(search_kwargs={"k": k})


@lru_cache
def get_rag_chain():
    s = get_settings()
    llm = ChatOpenAI(model=s.llm_model, temperature=0, api_key=s.openai_api_key)
    return (
        {"context": get_retriever() | _format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )


def build_question(label: str, per_modality: dict[str, dict[str, float]], text: str | None) -> str:
    parts = [f"Final sentiment: {label}."]
    for m, scores in per_modality.items():
        top = max(scores, key=scores.get)
        parts.append(f"{m} model predicted {top} ({scores[top]:.0%}).")
    if text:
        parts.append(f'Input text: "{text[:300]}"')
    parts.append("Why is this the sentiment, and do the modalities agree?")
    return " ".join(parts)
