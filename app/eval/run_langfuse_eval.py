import json
import os
from datetime import datetime
from pathlib import Path

from google import genai
from langfuse import Evaluation, get_client

from app.config import settings
from app.eval.component_metrics import diagnose_root_cause, evaluate_components
from app.eval.judge import generate_answer, judge_generation
from app.knowledge.chunker import MarkdownChunker
from app.knowledge.retriever import KnowledgeRetriever
from app.knowledge.vector_store import ProjectVectorStore
from app.schemas import ParsedDocument, ProjectSectionCategory, SourceType


def run_eval_experiment(experiment_name: str = "v1-rag-component-baseline") -> None:
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        os.environ["LANGFUSE_PUBLIC_KEY"] = settings.langfuse_public_key
        os.environ["LANGFUSE_SECRET_KEY"] = settings.langfuse_secret_key
        os.environ["LANGFUSE_BASE_URL"] = settings.langfuse_base_url
        os.environ["LANGFUSE_HOST"] = settings.langfuse_base_url

    langfuse = get_client()
    store = ProjectVectorStore()
    retriever = KnowledgeRetriever(vector_store=store)
    genai_client = genai.Client(api_key=settings.google_api_key)

    # Stage 1 & 2 artifact load: inspect raw parsed markdown + chunker output
    md_file = next(Path("data/parsed").glob("*.md"))
    raw_markdown = md_file.read_text(encoding="utf-8")
    parsed_doc = ParsedDocument(
        doc_id=md_file.stem,
        project_id="proj_edelivery_demo",
        title="eDelivery Access Point Architecture",
        source_type=SourceType.PDF,
        source_uri=str(md_file),
        markdown_content=raw_markdown,
    )
    chunks = MarkdownChunker().chunk_document(parsed_doc)

    raw_cases = json.loads(Path("data/eval/golden_edelivery.json").read_text(encoding="utf-8"))
    dataset = [
        {
            "input": {
                "id": c["id"],
                "category_tag": c["category_tag"],
                "query": c["query"],
                "filter_categories": c.get("filter_categories") or [],
                "filter_has_diagram": c.get("filter_has_diagram"),
                "filter_has_table": c.get("filter_has_table"),
            },
            "expected_output": {
                "expected_sections": c.get("expected_sections", []),
                "expected_images": c.get("expected_images", []),
                "expected_needles": c.get("expected_needles", []),
                "ground_truth": c["ground_truth"],
            },
        }
        for c in raw_cases
    ]

    local_report: list[dict] = []

    def rag_pipeline_task(*, item, **kwargs) -> dict:
        inp = item["input"]
        cats = [ProjectSectionCategory(c) for c in inp["filter_categories"]] if inp["filter_categories"] else None
        bundle = retriever.retrieve(
            query=inp["query"],
            project_id="proj_edelivery_demo",
            categories=cats,
            has_diagram=inp["filter_has_diagram"],
            has_table=inp["filter_has_table"],
            limit=4,
        )
        answer = generate_answer(genai_client, inp["query"], bundle.formatted_context)
        return {
            "id": inp["id"],
            "query": inp["query"],
            "filter_categories": inp["filter_categories"],
            "retrieved_sections": [s.section_heading for s in bundle.sources],
            "retrieved_images": [img for s in bundle.sources for img in s.image_uris],
            "formatted_context": bundle.formatted_context,
            "used_fallback": bundle.used_fallback,
            "generated_answer": answer,
        }

    def full_component_evaluator(*, input, output, expected_output, **kwargs) -> list[Evaluation]:
        triage = evaluate_components(
            raw_markdown=raw_markdown,
            chunks=chunks,
            retrieved_sections=output["retrieved_sections"],
            retrieved_images=output["retrieved_images"],
            formatted_context=output["formatted_context"],
            used_fallback=output["used_fallback"],
            expected_sections=expected_output["expected_sections"],
            expected_categories=input["filter_categories"],
            expected_images=expected_output["expected_images"],
            expected_needles=expected_output["expected_needles"],
        )

        verdict = judge_generation(
            client=genai_client,
            query=input["query"],
            formatted_context=output["formatted_context"],
            ground_truth=expected_output["ground_truth"],
            generated_answer=output["generated_answer"],
        )
        s4_ok = verdict.faithfulness >= 4 and verdict.correctness >= 4
        diagnosis = diagnose_root_cause(triage, s4_ok)
        output["triage_diagnosis"] = diagnosis

        print(
            f"[{diagnosis:<30}] {input['id']} | "
            f"S1(Parse)={triage.s1_parser_needle_recall:.0%} | "
            f"S2(Chunk)={int(triage.s2_chunk_section_found and triage.s2_chunk_category_match)} | "
            f"S3(Prec/Rec/MRR)={triage.s3_section_precision:.0%}/{triage.s3_section_recall:.0%}/{triage.s3_mrr:.2f} | "
            f"S4(CtxP/Faith/Corr)={verdict.context_precision}/{verdict.faithfulness}/{verdict.correctness}"
        )

        local_report.append({
            "id": input["id"],
            "diagnosis": diagnosis,
            "s1_parser_needle": triage.s1_parser_needle_recall,
            "s2_chunker_ok": triage.s2_chunk_section_found and triage.s2_chunk_category_match,
            "s2_table_header_integrity": triage.s2_table_header_integrity,
            "s3_section_precision": triage.s3_section_precision,
            "s3_section_recall": triage.s3_section_recall,
            "s3_mrr": triage.s3_mrr,
            "s3_image_recall": triage.s3_image_recall,
            "s3_context_needle": triage.s3_context_needle_survival,
            "used_fallback": triage.used_fallback,
            "s4_context_precision": verdict.context_precision,
            "s4_faithfulness": verdict.faithfulness,
            "s4_correctness": verdict.correctness,
            "has_citations": verdict.has_citations,
            "reasoning": verdict.reasoning,
        })

        return [
            Evaluation(name="s1_parser_needle", value=triage.s1_parser_needle_recall),
            Evaluation(name="s2_chunker_ok", value=1.0 if (triage.s2_chunk_section_found and triage.s2_chunk_category_match) else 0.0),
            Evaluation(name="s2_table_integrity", value=triage.s2_table_header_integrity),
            Evaluation(name="s3_section_precision", value=triage.s3_section_precision),
            Evaluation(name="s3_section_recall", value=triage.s3_section_recall),
            Evaluation(name="s3_mrr", value=triage.s3_mrr),
            Evaluation(name="s3_image_recall", value=triage.s3_image_recall),
            Evaluation(name="s3_context_needle", value=triage.s3_context_needle_survival),
            Evaluation(name="s4_context_precision", value=verdict.context_precision / 5.0),
            Evaluation(name="s4_faithfulness", value=verdict.faithfulness / 5.0),
            Evaluation(name="s4_correctness", value=verdict.correctness / 5.0),
            Evaluation(name="triage_pass", value=1.0 if diagnosis == "PASS" else 0.0, comment=f"{diagnosis}: {verdict.reasoning}"),
        ]

    try:
        print(f"Running 4-Stage Component Triage & Tracing to Langfuse ({experiment_name})...\n")
        langfuse.run_experiment(
            name=experiment_name,
            description="Component-level RAG Triage: Parser -> Chunker -> Hybrid Retriever -> Gemini Synthesizer",
            data=dataset,
            task=rag_pipeline_task,
            evaluators=[full_component_evaluator],
        )
        langfuse.flush()

        n = len(local_report)
        print("\n" + "=" * 88)
        print(f"COMPONENT TRIAGE SCORECARD ({experiment_name})")
        print("=" * 88)
        print(f"  Overall Triage Pass Rate   : {sum(1 for r in local_report if r['diagnosis'] == 'PASS')}/{n}")
        print(f"  S1 Parser Needle Recall    : {sum(r['s1_parser_needle'] for r in local_report) / n:.1%}")
        print(f"  S2 Chunker Tag Accuracy    : {sum(1 for r in local_report if r['s2_chunker_ok']) / n:.1%}")
        print(f"  S2 Table Header Integrity  : {local_report[0]['s2_table_header_integrity']:.1%}")
        print(f"  S3 Section Precision@K     : {sum(r['s3_section_precision'] for r in local_report) / n:.1%}")
        print(f"  S3 Section Recall@K        : {sum(r['s3_section_recall'] for r in local_report) / n:.1%}")
        print(f"  S3 Mean Reciprocal Rank    : {sum(r['s3_mrr'] for r in local_report) / n:.3f}")
        print(f"  S3 Image / Diagram Recall  : {sum(r['s3_image_recall'] for r in local_report) / n:.1%}")
        print(f"  S3 Context Needle Survival : {sum(r['s3_context_needle'] for r in local_report) / n:.1%}")
        print(f"  S4 Context Precision (1-5) : {sum(r['s4_context_precision'] for r in local_report) / n:.2f} / 5")
        print(f"  S4 Faithfulness (1-5)      : {sum(r['s4_faithfulness'] for r in local_report) / n:.2f} / 5")
        print(f"  S4 Correctness (1-5)       : {sum(r['s4_correctness'] for r in local_report) / n:.2f} / 5")

        Path("data/eval/results").mkdir(parents=True, exist_ok=True)
        out_path = Path(f"data/eval/results/langfuse_triage_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        out_path.write_text(json.dumps(local_report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {out_path}")
        print(f"View traces & scores -> {settings.langfuse_base_url}")
    finally:
        store.close()


if __name__ == "__main__":
    run_eval_experiment()
