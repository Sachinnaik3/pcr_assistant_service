import re
from google import genai
from google.genai.errors import APIError
from pydantic import BaseModel, Field

from app.config import settings
from app.schemas import DocumentChunk, ParsedDocument, ProjectSectionCategory

HEADING_SPLIT_PATTERN = re.compile(r"(?m)^(#{1,2}\s+.+)$")
IMAGE_LINK_PATTERN = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
MERMAID_BLOCK_PATTERN = re.compile(r"(```mermaid[\s\S]*?```)", re.MULTILINE)

IGNORED_HEADINGS = {"table of contents", "contents"}

KEYWORD_RULES: list[tuple[ProjectSectionCategory, tuple[str, ...]]] = [
    (
        ProjectSectionCategory.PROBLEM_STATEMENT,
        (
            "problem",
            "background",
            "motivation",
            "objective",
            "purpose",
            "context",
            "document overview",
            "project overview",
            "introduction",
        ),
    ),
    (
        ProjectSectionCategory.SCOPE,
        (
            "scope",
            "in scope",
            "out of scope",
            "coverage",
            "boundary",
            "boundaries",
            "deliverable",
            "feature",
        ),
    ),
    (
        ProjectSectionCategory.MILESTONES,
        ("milestone", "timeline", "schedule", "roadmap", "phase", "release plan", "delivery date"),
    ),
    (
        ProjectSectionCategory.DEPENDENCIES,
        ("dependenc", "prerequisite", "blocker", "integration", "external system", "upstream", "downstream"),
    ),
    (
        ProjectSectionCategory.ARCHITECTURE,
        (
            "architectur",
            "design",
            "deployment",
            "data model",
            "schema",
            "database",
            "state machine",
            "workflow",
            "sequence",
            "component",
            "interface",
            "api",
            "security",
            "protocol",
            "network",
            "infrastructure",
            "architectural view",
            "log code",
        ),
    ),
    (
        ProjectSectionCategory.ACCEPTANCE_CRITERIA,
        ("acceptance", "criteria", "test", "verification", "validation", "definition of done", "qa", "sla"),
    ),
]


class _SectionTagItem(BaseModel):
    section_index: int
    category: ProjectSectionCategory


class _BatchTagResponse(BaseModel):
    items: list[_SectionTagItem] = Field(default_factory=list)


def _extract_images_and_clean(raw_text: str) -> tuple[str, list[str]]:
    """Extracts image URIs into metadata and strips raw Markdown image tags from text."""
    image_uris = IMAGE_LINK_PATTERN.findall(raw_text)
    clean_text = IMAGE_LINK_PATTERN.sub("", raw_text)
    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text).strip()
    return clean_text, image_uris


def _is_real_table_header(header_line: str) -> bool:
    """Checks whether the first row of a Markdown table is a real header rather than a page-break data row."""
    cells = [c.strip() for c in header_line.strip().strip("|").split("|")]
    if not cells or not cells[0]:
        return False
    # Reject data rows (e.g., log codes like SEC-006 / BUS-002) or TOC dot-leader rows
    if re.search(r"\b(SEC|BUS)-\d+\b", header_line) or "...." in header_line:
        return False
    return True


def _split_oversized_table(table_text: str, max_chars: int) -> list[str]:
    """Splits an oversized Markdown table at row boundaries, repeating the header only when valid."""
    lines = [line for line in table_text.strip().splitlines() if line.strip()]
    if len(lines) < 3 or not lines[0].lstrip().startswith("|"):
        chunks: list[str] = []
        current = ""
        for line in lines:
            if len(current) + len(line) + 1 > max_chars and current:
                chunks.append(current.strip())
                current = line
            else:
                current = f"{current}\n{line}" if current else line
        if current:
            chunks.append(current.strip())
        return chunks

    has_valid_header = _is_real_table_header(lines[0])
    header = f"{lines[0]}\n{lines[1]}" if has_valid_header else ""
    rows = (
        lines[2:]
        if has_valid_header
        else [line for line in lines if not set(line.replace("|", "").strip()) <= {"-", ":"}]
    )

    chunks = []
    current = header

    for row in rows:
        if len(current) + len(row) + 1 > max_chars and current != header:
            chunks.append(current.strip())
            current = f"{header}\n{row}" if header else row
        else:
            current = f"{current}\n{row}" if current else row

    if current.strip():
        chunks.append(current.strip())
    return chunks


class MarkdownChunker:
    def __init__(self, max_chunk_chars: int = 2000, max_parent_chars: int = 6000) -> None:
        self.max_chunk_chars = max_chunk_chars
        self.max_parent_chars = max_parent_chars
        self.genai_client = genai.Client(api_key=settings.google_api_key)

    def chunk_document(self, parsed_doc: ParsedDocument) -> list[DocumentChunk]:
        sections = self._split_by_headings(parsed_doc.markdown_content)
        if not sections:
            return []

        categories = self._classify_sections(sections)
        chunks: list[DocumentChunk] = []
        chunk_counter = 1

        for section_idx, ((heading, body), category) in enumerate(zip(sections, categories), start=1):
            if heading.strip().lower() in IGNORED_HEADINGS:
                continue

            parent_id = f"{parsed_doc.doc_id}_s{section_idx:03d}"

            full_section = f"## {heading}\n\n{body}".strip()
            clean_parent, _ = _extract_images_and_clean(full_section)
            if len(clean_parent) > self.max_parent_chars:
                clean_parent = clean_parent[: self.max_parent_chars].rstrip() + "\n...[truncated]"

            raw_slices = self._pack_section_blocks(body)
            for raw_slice in raw_slices:
                clean_chunk, image_uris = _extract_images_and_clean(raw_slice)
                if not clean_chunk:
                    continue

                has_table = "|" in clean_chunk and "---" in clean_chunk
                has_diagram = bool(image_uris) or ("```mermaid" in clean_chunk)

                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{parsed_doc.doc_id}_c{chunk_counter:03d}",
                        doc_id=parsed_doc.doc_id,
                        parent_id=parent_id,
                        project_id=parsed_doc.project_id,
                        title=parsed_doc.title,
                        source_type=parsed_doc.source_type,
                        source_uri=parsed_doc.source_uri,
                        section_heading=heading,
                        section_category=category,
                        chunk_text=clean_chunk,
                        parent_section_content=clean_parent,
                        has_table=has_table,
                        has_diagram=has_diagram,
                        image_uris=image_uris,
                    )
                )
                chunk_counter += 1

        return chunks

    def _split_by_headings(self, markdown_text: str) -> list[tuple[str, str]]:
        parts = HEADING_SPLIT_PATTERN.split(markdown_text.strip())
        sections: list[tuple[str, str]] = []

        if parts[0].strip():
            sections.append(("Document Overview", parts[0].strip()))

        for i in range(1, len(parts), 2):
            raw_heading = parts[i].lstrip("#").strip()
            body = parts[i + 1].strip() if i + 1 < len(parts) else ""
            if body:
                sections.append((raw_heading, body))

        return sections

    def _pack_section_blocks(self, body: str) -> list[str]:
        if len(body) <= self.max_chunk_chars:
            return [body]

        segments = MERMAID_BLOCK_PATTERN.split(body)
        blocks: list[str] = []

        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue
            if seg.startswith("```mermaid"):
                blocks.append(seg)
            else:
                for para in re.split(r"\n{2,}", seg):
                    para = para.strip()
                    if not para:
                        continue
                    if len(para) > self.max_chunk_chars and para.lstrip().startswith("|"):
                        blocks.extend(_split_oversized_table(para, self.max_chunk_chars))
                    elif len(para) > self.max_chunk_chars:
                        for start in range(0, len(para), self.max_chunk_chars):
                            blocks.append(para[start : start + self.max_chunk_chars].strip())
                    else:
                        blocks.append(para)

        packed: list[str] = []
        current = ""

        for block in blocks:
            if not current:
                current = block
            elif len(current) + len(block) + 2 <= self.max_chunk_chars:
                current = f"{current}\n\n{block}"
            else:
                packed.append(current)
                current = block

        if current:
            packed.append(current)

        return packed

    def _classify_sections(self, sections: list[tuple[str, str]]) -> list[ProjectSectionCategory]:
        results: list[ProjectSectionCategory | None] = [None] * len(sections)
        ambiguous: list[dict[str, str | int]] = []

        for idx, (heading, body) in enumerate(sections):
            if heading.strip().lower() in IGNORED_HEADINGS:
                results[idx] = ProjectSectionCategory.GENERAL
                continue

            h_lower = heading.lower()
            matched: ProjectSectionCategory | None = None
            for category, keywords in KEYWORD_RULES:
                if any(kw in h_lower for kw in keywords):
                    matched = category
                    break

            if matched is not None:
                results[idx] = matched
            else:
                ambiguous.append(
                    {
                        "section_index": idx,
                        "heading": heading,
                        "preview": body[:400],
                    }
                )

        if ambiguous:
            prompt = (
                "Classify each document section into the best matching ProjectSectionCategory "
                "based on its heading and opening text.\n\n"
                f"Sections:\n{ambiguous}"
            )
            for model_name in [settings.vlm_model, "gemini-3.5-flash-lite"]:
                try:
                    resp = self.genai_client.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": _BatchTagResponse,
                        },
                    )
                    parsed = _BatchTagResponse.model_validate_json(resp.text)
                    for item in parsed.items:
                        if 0 <= item.section_index < len(results):
                            results[item.section_index] = item.category
                    break
                except APIError as e:
                    print(f"[Warn] Batch section classification failed on {model_name}: {e.code} {e.message}")
                    continue
                except Exception as e:
                    print(f"[Warn] Batch section classification failed: {e}")
                    break

        return [cat if cat is not None else ProjectSectionCategory.GENERAL for cat in results]
