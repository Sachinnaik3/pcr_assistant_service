import json
import sys
from collections import Counter
from pathlib import Path

from app.knowledge.chunker import MarkdownChunker
from app.schemas import ParsedDocument, SourceType


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: uv run python -m scripts.test_chunker <path_to_parsed_md>")
        sys.exit(1)

    md_path = Path(sys.argv[1])
    if not md_path.exists():
        print(f"File not found: {md_path}")
        sys.exit(1)

    md_text = md_path.read_text(encoding="utf-8")

    parsed_doc = ParsedDocument(
        doc_id=md_path.stem,
        project_id="proj_edelivery_demo",
        title="eDelivery Access Point Architecture",
        source_type=SourceType.PDF,
        source_uri=str(md_path),
        markdown_content=md_text,
    )

    chunker = MarkdownChunker()
    chunks = chunker.chunk_document(parsed_doc)

    print("=== CHUNKER SUMMARY ===")
    print(f"Total chunks produced   : {len(chunks)}")
    print(f"Unique parent sections  : {len({c.parent_id for c in chunks})}")
    print(f"Chunks with tables      : {sum(c.has_table for c in chunks)}")
    print(f"Chunks with diagrams    : {sum(c.has_diagram for c in chunks)}")
    print(f"Max chunk_text length   : {max((len(c.chunk_text) for c in chunks), default=0)} chars")
    print(f"Max parent length       : {max((len(c.parent_section_content) for c in chunks), default=0)} chars")

    cat_counts = Counter(c.section_category.value for c in chunks)
    print("\n=== CATEGORY BREAKDOWN ===")
    for cat, count in sorted(cat_counts.items()):
        print(f"  {cat:<22}: {count} chunks")

    print("\n=== SAMPLE DIAGRAM CHUNKS ===")
    diagram_chunks = [c for c in chunks if c.image_uris]
    for c in diagram_chunks[:3]:
        print(f"  [{c.chunk_id} | {c.parent_id}] '{c.section_heading}' -> images={c.image_uris}")

    print("\n=== SAMPLE MULTI-CHUNK PARENT SECTION ===")
    parent_counts = Counter(c.parent_id for c in chunks)
    multi_parents = [pid for pid, cnt in parent_counts.items() if cnt > 1]
    if multi_parents:
        sample_pid = multi_parents[0]
        siblings = [c for c in chunks if c.parent_id == sample_pid]
        print(f"  Parent {sample_pid} ('{siblings[0].section_heading}') has {len(siblings)} child chunks:")
        for s in siblings:
            first_line = s.chunk_text.splitlines()[0][:80] if s.chunk_text else ""
            print(f"    - {s.chunk_id} ({len(s.chunk_text)} chars, table={s.has_table}): {first_line!r}")

    # Export all chunks to JSON for visual inspection
    out_path = md_path.with_name(f"{md_path.stem}_chunks.json")
    out_path.write_text(
        json.dumps([c.model_dump() for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\nSaved all {len(chunks)} chunks to: {out_path}")


if __name__ == "__main__":
    main()
