import json
from pathlib import Path

import pytest
from google import genai

from app.config import settings
from app.eval.judge import generate_answer, judge_generation
from app.knowledge.retriever import KnowledgeRetriever
from app.knowledge.vector_store import ProjectVectorStore
from app.schemas import ProjectSectionCategory


@pytest.mark.eval
def test_golden_dataset_quality_gate() -> None:
    """Blocks production deployment if RAG Faithfulness or Correctness drops."""
    assert settings.qdrant_url, "QDRANT_URL must be set to run CI eval gate against Qdrant Cloud"
    assert settings.google_api_key and settings.google_api_key != "dummy-test-key", (
        "Real GOOGLE_API_KEY from Secret Manager is required for LLM-as-a-Judge evals"
    )

    golden_path = Path("data/eval/golden_edelivery.json")
    cases = json.loads(golden_path.read_text(encoding="utf-8"))

    store = ProjectVectorStore()
    retriever = KnowledgeRetriever(vector_store=store)
    client = genai.Client(api_key=settings.google_api_key)

    faithfulness_scores: list[int] = []
    correctness_scores: list[int] = []
    failures: list[str] = []

    try:
        for case in cases:
            cats = (
                [ProjectSectionCategory(c) for c in case["filter_categories"]]
                if case.get("filter_categories")
                else None
            )
            bundle = retriever.retrieve(
                query=case["query"],
                project_id="proj_edelivery_demo",
                categories=cats,
                has_diagram=case.get("filter_has_diagram"),
                has_table=case.get("filter_has_table"),
                limit=4,
            )
            answer = generate_answer(client, case["query"], bundle.formatted_context)
            verdict = judge_generation(
                client=client,
                query=case["query"],
                formatted_context=bundle.formatted_context,
                ground_truth=case["ground_truth"],
                generated_answer=answer,
            )

            faithfulness_scores.append(verdict.faithfulness)
            correctness_scores.append(verdict.correctness)

            if case["category_tag"] == "negative_unanswerable" and verdict.faithfulness < 4:
                failures.append(f"{case['id']} (Negative Refusal Failed): {verdict.reasoning}")

            if verdict.faithfulness < 3 or verdict.correctness < 3:
                failures.append(
                    f"{case['id']} (Faith={verdict.faithfulness}, Corr={verdict.correctness}): {verdict.reasoning}"
                )
    finally:
        store.close()

    avg_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores)
    avg_correctness = sum(correctness_scores) / len(correctness_scores)

    print(f"\n[EVAL GATE] Avg Faithfulness: {avg_faithfulness:.2f}/5.0 | Avg Correctness: {avg_correctness:.2f}/5.0")

    assert not failures, "Critical eval case failures:\n" + "\n".join(failures)
    assert avg_faithfulness >= 4.0, f"Faithfulness {avg_faithfulness:.2f} below 4.0 production threshold"
    assert avg_correctness >= 4.0, f"Correctness {avg_correctness:.2f} below 4.0 production threshold"
