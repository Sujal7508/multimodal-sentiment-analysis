"""Evaluate the explanation RAG chain with RAGAS.

Usage: OPENAI_API_KEY=... python -m evals.ragas_eval
"""

import json
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

from app.agents.rag import get_rag_chain, get_retriever

GOLDEN = json.loads((Path(__file__).parent / "golden_set.json").read_text())


def build_dataset() -> Dataset:
    chain, retriever = get_rag_chain(), get_retriever()
    rows = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for item in GOLDEN:
        rows["question"].append(item["question"])
        rows["answer"].append(chain.invoke(item["question"]))
        rows["contexts"].append([d.page_content for d in retriever.invoke(item["question"])])
        rows["ground_truth"].append(item["ground_truth"])
    return Dataset.from_dict(rows)


def main(threshold: float = 0.7) -> None:
    result = evaluate(build_dataset(), metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
    df = result.to_pandas()
    df.to_csv(Path(__file__).parent / "ragas_report.csv", index=False)
    print(result)
    if result["faithfulness"] < threshold:
        raise SystemExit(f"faithfulness below {threshold}")


if __name__ == "__main__":
    main()
