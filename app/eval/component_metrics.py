from dataclasses import dataclass
from app.schemas import DocumentChunk


@dataclass
class ComponentTriageResult:
    # Stage 1: Parser
    s1_parser_needle_recall: float
    # Stage 2: Chunker & Tagging
    s2_chunk_section_found: bool
    s2_chunk_category_match: bool
    s2_table_header_integrity: float
    # Stage 3: Retriever & Context Window
    s3_section_precision: float
    s3_section_recall: float
    s3_mrr: float
    s3_image_recall: float
    s3_context_needle_survival: float
    used_fallback: bool


def evaluate_components(
    *,
    raw_markdown: str,
    chunks: list[DocumentChunk],
    retrieved_sections: list[str],
    retrieved_images: list[str],
    formatted_context: str,
    used_fallback: bool,
    expected_sections: list[str],
    expected_categories: list[str],
    expected_images: list[str],
    expected_needles: list[str],
) -> ComponentTriageResult:
    # --- STAGE 1: PARSER COMPLETENESS ---
    if not expected_needles:
        s1_needle = 1.0
    else:
        hits = sum(1 for n in expected_needles if n.lower() in raw_markdown.lower())
        s1_needle = hits / len(expected_needles)

    # --- STAGE 2: CHUNKER & METADATA TAGGING ---
    table_chunks = [c for c in chunks if c.has_table]
    if not table_chunks:
        s2_table_integrity = 1.0
    else:
        valid_tables = sum(
            1 for c in table_chunks
            if any(line.strip().startswith("|") for line in c.chunk_text.splitlines()[:5])
        )
        s2_table_integrity = valid_tables / len(table_chunks)

    if not expected_sections:
        s2_sec_found = True
        s2_cat_match = True
    else:
        matching_chunks = [
            c for c in chunks
            if any(exp.lower() in c.section_heading.lower() for exp in expected_sections)
        ]
        s2_sec_found = len(matching_chunks) > 0
        s2_cat_match = (
            True
            if not expected_categories
            else any(c.section_category.value in expected_categories for c in matching_chunks)
        )

    # --- STAGE 3: RETRIEVER & CONTEXT WINDOW SURVIVAL ---
    # 3a. Section Recall@K
    if not expected_sections:
        s3_recall = 1.0
    else:
        sec_hits = sum(
            1 for exp in expected_sections
            if any(exp.lower() in got.lower() for got in retrieved_sections)
        )
        s3_recall = sec_hits / len(expected_sections)

    # 3b. Section Precision@K
    if not retrieved_sections:
        s3_precision = 1.0 if not expected_sections else 0.0
    elif not expected_sections:
        s3_precision = 0.0  # Unanswerable query retrieved irrelevant sections
    else:
        relevant_got = sum(
            1 for got in retrieved_sections
            if any(exp.lower() in got.lower() for exp in expected_sections)
        )
        s3_precision = relevant_got / len(retrieved_sections)

    # 3c. Mean Reciprocal Rank (MRR)
    if not expected_sections:
        s3_mrr = 1.0
    else:
        s3_mrr = 0.0
        for rank, got in enumerate(retrieved_sections, start=1):
            if any(exp.lower() in got.lower() for exp in expected_sections):
                s3_mrr = 1.0 / rank
                break

    # 3d. Diagram / Image Recall
    if not expected_images:
        s3_img_recall = 1.0
    else:
        img_hits = sum(1 for exp in expected_images if exp in retrieved_images)
        s3_img_recall = img_hits / len(expected_images)

    # 3e. Context Needle Survival (after 6,000-char parent window cap)
    if not expected_needles:
        s3_needle = 1.0
    else:
        ctx_hits = sum(1 for n in expected_needles if n.lower() in formatted_context.lower())
        s3_needle = ctx_hits / len(expected_needles)

    return ComponentTriageResult(
        s1_parser_needle_recall=round(s1_needle, 3),
        s2_chunk_section_found=s2_sec_found,
        s2_chunk_category_match=s2_cat_match,
        s2_table_header_integrity=round(s2_table_integrity, 3),
        s3_section_precision=round(s3_precision, 3),
        s3_section_recall=round(s3_recall, 3),
        s3_mrr=round(s3_mrr, 3),
        s3_image_recall=round(s3_img_recall, 3),
        s3_context_needle_survival=round(s3_needle, 3),
        used_fallback=used_fallback,
    )


def diagnose_root_cause(triage: ComponentTriageResult, s4_gen_ok: bool) -> str:
    """Walks the causal funnel bottom-up to pinpoint the exact failing component."""
    if triage.s1_parser_needle_recall < 1.0:
        return "STAGE_1_PARSER_MISS"
    if not triage.s2_chunk_section_found or not triage.s2_chunk_category_match:
        return "STAGE_2_CHUNKER_TAG_MISS"
    if triage.s3_section_recall < 1.0:
        return "STAGE_3_RETRIEVER_RANK_MISS"
    if triage.s3_context_needle_survival < 1.0:
        return "STAGE_3_CONTEXT_TRUNCATION_LOSS"
    if not s4_gen_ok:
        return "STAGE_4_GENERATOR_FAIL"
    return "PASS"
