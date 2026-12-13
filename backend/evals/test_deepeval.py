"""DeepEval tests for the explanation chain. Run: deepeval test run evals/test_deepeval.py"""

import json
from pathlib import Path

import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, GEval, HallucinationMetric
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from app.agents.rag import get_rag_chain, get_retriever

GOLDEN = json.loads((Path(__file__).parent / "golden_set.json").read_text())

agreement_metric = GEval(
    name="Modality agreement",
    criteria="The output must correctly state whether the modalities agree or disagree, as given in the input.",
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    threshold=0.7,
)


@pytest.mark.eval
@pytest.mark.parametrize("item", GOLDEN, ids=lambda i: i["question"][:40])
def test_explanation_quality(item):
    contexts = [d.page_content for d in get_retriever().invoke(item["question"])]
    case = LLMTestCase(
        input=item["question"],
        actual_output=get_rag_chain().invoke(item["question"]),
        expected_output=item["ground_truth"],
        retrieval_context=contexts,
        context=contexts,
    )
    assert_test(
        case,
        [
            AnswerRelevancyMetric(threshold=0.7),
            FaithfulnessMetric(threshold=0.7),
            HallucinationMetric(threshold=0.5),
            agreement_metric,
        ],
    )
