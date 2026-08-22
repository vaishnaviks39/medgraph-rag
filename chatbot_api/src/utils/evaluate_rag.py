import os
import sys
import time
sys.path.append("/Users/vaishnavi/Documents/Projects/medgraph-rag/chatbot_api/src")

from dotenv import load_dotenv
load_dotenv()

from deepeval import evaluate
from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)
from deepeval.test_case import LLMTestCase

from chains.hospital_review_chain import reviews_vector_chain
from agents.hospital_rag_agent import hospital_rag_agent_executor


# -- Load golden dataset --

import json

with open("/Users/vaishnavi/Documents/Projects/medgraph-rag/golden_dataset.json", "r") as f:
    test_cases_data = json.load(f)


# Only evaluate review/RAG questions

test_cases_data = [
    item
    for item in test_cases_data
    if item["category"] == "review"
]

# -- Get retrieval context --

def get_retrieval_context(question: str) -> list[str]:
    docs = reviews_vector_chain.retriever.invoke(question)
    return [doc.page_content for doc in docs]


# -- Build and run evaluation --

def run_evaluation():
    test_cases = []

    for item in test_cases_data:
        question = item["input"]
        expected = item["expected_output"]

        print(f"Running agent for: {question}")

        result = hospital_rag_agent_executor.invoke({
            "input": question
        })

        actual_output = result["output"]

        # Get the context retrieved by the RAG pipeline
        retrieval_context = get_retrieval_context(question)

        test_case = LLMTestCase(
            input=question,
            actual_output=actual_output,
            expected_output=expected,
            retrieval_context=retrieval_context,
        )

        test_cases.append(test_case)
        time.sleep(5)

    # DeepEval metrics

    metrics = [
        ContextualRecallMetric(threshold=0.5, model="gpt-4o-mini", include_reason=True),
        ContextualPrecisionMetric(threshold=0.5, model="gpt-4o-mini", include_reason=True),
        FaithfulnessMetric(threshold=0.5, model="gpt-4o-mini", include_reason=True),
        AnswerRelevancyMetric(threshold=0.5, model="gpt-4o-mini", include_reason=True),
    ]

    evaluate(
        test_cases=test_cases,
        metrics=metrics,
    )


if __name__ == "__main__":
    run_evaluation()