import json
import sys
from pathlib import Path

from app.knowledge.vector_store import ProjectVectorStore, format_hits_for_llm
from app.schemas import DocumentChunk, ProjectSectionCategory


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: uv run python -m scripts.test_vector_store <path_to_chunks_json>")
        sys.exit(1)

    chunks_path = Path(sys.argv[1])
    if not chunks_path.exists():
        print(f"File not found: {chunks_path}")
        sys.exit(1)

    raw_items = json.loads(chunks_path.read_text(encoding="utf-8"))
    chunks = [DocumentChunk.model_validate(item) for item in raw_items]

    store = ProjectVectorStore()
    count = store.upsert_chunks(chunks)
    print(f"Indexed {count} chunks into Qdrant collection '{store.collection_name}'.\n")

    test_queries: list[tuple[str, ProjectSectionCategory | None]] = [
        ("What does log code BUS-021 mean?", ProjectSectionCategory.ARCHITECTURE),
        ("How does outgoing message retry and TTL failure work?", ProjectSectionCategory.ARCHITECTURE),
        ("How is multitenancy database isolation implemented?", None),
        ("What is the scope of Domibus in this document?", ProjectSectionCategory.SCOPE),
    ]

    for query, category in test_queries:
        print("=" * 80)
        print(f"QUERY: {query} (category={category.value if category else 'ALL'})")
        hits = store.hybrid_search(
            query=query,
            project_id="proj_edelivery_demo",
            category=category,
            limit=4,
        )
        print(f"Raw hits: {len(hits)} -> Unique parents: {len({h.parent_id for h in hits})}")
        for h in hits:
            print(f"  - [{h.chunk_id} | {h.parent_id}] '{h.section_heading}' (images={h.image_uris})")

        formatted = format_hits_for_llm(hits)
        print(f"Deduplicated LLM context size: {len(formatted)} chars\n")


if __name__ == "__main__":
    main()
