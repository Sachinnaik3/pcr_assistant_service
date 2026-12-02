# PCR Assistant Service

FastAPI knowledge-base service: ingest project docs (PDF, PPTX, Confluence), parse them into
canonical Markdown, chunk by section, embed, and store in a local Qdrant index for semantic
search. Not a git repo yet (no `.git` directory).

## Stack

- Python >=3.11, managed with `uv` (see `uv.lock`, `pyproject.toml`)
- FastAPI + uvicorn for the HTTP API
- `pydantic` / `pydantic-settings` for config and schemas
- `docling` for PDF parsing (OCR + table structure + picture extraction)
- Google Gemini (`google-genai`) as primary VLM for diagram/image description, with an
  OpenRouter (`openai`-compatible HTTP call via `httpx`) fallback on quota/rate-limit errors
- `qdrant-client` for the local, disk-persisted vector store
- `python-pptx` for PPTX parsing, `beautifulsoup4` + `markdownify` for Confluence HTML → Markdown

Run: `uv run uvicorn app.main:app --reload`
One-off PDF parser test: `uv run python -m scripts.test_pdf_parser <path_to_pdf>`

## Layout

- `app/config.py` — `Settings` (pydantic-settings), loads `.env`. Holds API keys, model names,
  and local storage paths (`data/raw`, `data/parsed`, `data/images`, `data/qdrant_db`).
- `app/schemas.py` — canonical Pydantic models shared across the pipeline: `ParsedDocument`,
  `DocumentChunk`, `SearchQuery`, `SearchResult`, `SourceType`, `ProjectSectionCategory`.
- `app/ingestion/pdf_parser.py` — `PDFParser`: docling conversion → Markdown, replaces each
  `<!-- image -->` marker with a VLM-generated description (Mermaid diagram summary, extracted
  table/text, or dropped if decorative). Fully implemented; this is the most mature module.
- `app/ingestion/pptx_parser.py` — stub (`parse_pptx` raises `NotImplementedError`).
- `app/ingestion/confluence.py` — stub (`fetch_page`, `download_attachments`,
  `page_to_markdown` all raise `NotImplementedError`).
- `app/knowledge/chunker.py` — stub (`classify_section`, `chunk_markdown` raise
  `NotImplementedError`).
- `app/knowledge/vector_store.py` — stub (`upsert_chunks`, `search` raise `NotImplementedError`).
- `app/api/kb_routes.py` — `/kb/ingest` and `/kb/search` routes, both currently `501` stubs.
- `app/main.py` — FastAPI app, mounts `kb_router`, has `/health`.
- `scripts/test_pdf_parser.py` — manual smoke test for `PDFParser`.

## Known inconsistencies (pre-existing, not yet wired up)

These will throw `ImportError`/`AttributeError` at import or request time — fix the referencing
side to match `app/schemas.py` / `app/config.py` (the apparent source of truth) rather than
renaming those, unless asked otherwise:

- `app/main.py` reads `settings.qdrant_path`; `Settings` only defines `qdrant_dir`.
- `app/api/kb_routes.py` imports `IngestResponse` and `SearchRequest` from `app.schemas`; neither
  exists there (`schemas.py` has `SearchQuery`, no `IngestResponse` at all).
- `app/knowledge/chunker.py` and `app/knowledge/vector_store.py` import `ProjectSectionEnum`;
  `schemas.py` defines `ProjectSectionCategory` instead.

## Conventions worth preserving

- Parsers return a canonical `ParsedDocument` (markdown + metadata); chunking/embedding happens
  downstream, never inside a parser.
- `PDFParser` writes a debug copy of the full parsed Markdown to `data/parsed/` and extracted
  diagram images to `data/images/<doc_id>/` as a side effect of parsing — useful for inspecting
  VLM output without re-running ingestion.
- VLM calls follow a primary/fallback pattern: try configured Gemini model(s) first, fall back to
  OpenRouter only on `APIError`, and treat a bare `"DECORATIVE"` response as "skip this image."

## Environment

`.env` (gitignored) currently sets `GEMINI_API_KEY` and `OPENROUTER_API_KEY`. `confluence_*`
settings are optional and unused until the Confluence module is implemented.
