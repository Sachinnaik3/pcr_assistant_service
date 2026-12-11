import secrets
import shutil
import threading
import time
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, UploadFile
from langfuse import get_client
from pydantic import BaseModel, Field
from qdrant_client import models

from app.config import settings
from app.ingestion.pdf_parser import PDFParser
from app.knowledge.chunker import MarkdownChunker
from app.knowledge.retriever import RetrievedSource

router = APIRouter(prefix="/api/v1", tags=["assistant"])

# Guard heavy Docling model execution so only 1 PDF is parsed in RAM at a time per container
_PARSE_SEMAPHORE = threading.Semaphore(1)


def verify_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Requires a matching X-API-Key header whenever APP_API_KEY is configured."""
    if not settings.app_api_key:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.app_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


class ChatRequest(BaseModel):
    project_id: str = Field(default="proj_edelivery_demo")
    query: str = Field(..., min_length=1)


class DiagramAsset(BaseModel):
    section_heading: str
    title: str
    image_uri: str


class ChatResponse(BaseModel):
    project_id: str
    query: str
    selected_route: str
    answer: str
    sources: list[RetrievedSource] = Field(default_factory=list)
    diagrams: list[DiagramAsset] = Field(default_factory=list)
    debug_info: dict = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    doc_id: str
    title: str
    source_type: str
    source_uri: str
    chunk_count: int


class UploadResponse(BaseModel):
    doc_id: str
    project_id: str
    title: str
    chunks_indexed: int
    status: str = "indexed"


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.get(
    "/documents",
    response_model=list[DocumentSummary],
    dependencies=[Depends(verify_api_key)],
)
def list_documents(request: Request, project_id: str = "proj_edelivery_demo") -> list[DocumentSummary]:
    """Lists all indexed documents and chunk counts for a given project_id."""
    store = request.app.state.vector_store
    points, _ = store.client.scroll(
        collection_name=store.collection_name,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="project_id",
                    match=models.MatchValue(value=project_id),
                )
            ]
        ),
        limit=1000,
        with_payload=["doc_id", "title", "source_type", "source_uri"],
        with_vectors=False,
    )

    docs: dict[str, DocumentSummary] = {}
    for pt in points:
        payload = pt.payload or {}
        doc_id = payload.get("doc_id")
        if not doc_id:
            continue
        if doc_id not in docs:
            docs[doc_id] = DocumentSummary(
                doc_id=doc_id,
                title=payload.get("title", doc_id),
                source_type=payload.get("source_type", "pdf"),
                source_uri=payload.get("source_uri", ""),
                chunk_count=1,
            )
        else:
            docs[doc_id].chunk_count += 1

    return list(docs.values())


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
    dependencies=[Depends(verify_api_key)],
)
def upload_document(
    request: Request,
    file: UploadFile = File(...),
    project_id: str = Form(default="proj_edelivery_demo"),
) -> UploadResponse:
    """Parses an uploaded PDF, chunks & tags sections, and upserts vectors into Qdrant."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are currently supported on this endpoint.")

    safe_name = Path(file.filename).name
    dest_path = settings.raw_dir / safe_name
    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        parser = getattr(request.app.state, "pdf_parser", None) or PDFParser()
        with _PARSE_SEMAPHORE:
            parsed_doc = parser.parse(file_path=dest_path, project_id=project_id)

        chunker = MarkdownChunker()
        chunks = (
            chunker.chunk_document(parsed_doc)
            if hasattr(chunker, "chunk_document")
            else chunker.chunk(parsed_doc)
        )

        store = request.app.state.vector_store
        store.delete_document(parsed_doc.doc_id)
        indexed_count = store.upsert_chunks(chunks)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    return UploadResponse(
        doc_id=parsed_doc.doc_id,
        project_id=project_id,
        title=parsed_doc.title,
        chunks_indexed=indexed_count,
    )


def _flush_langfuse_deterministically() -> None:
    """Blocks until Langfuse acknowledges queued spans, retrying once if a warm socket was reset."""
    client = get_client()
    for attempt in (1, 2):
        start = time.perf_counter()
        try:
            client.flush()
            elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
            print(f"[Langfuse] Flushed trace batch in {elapsed_ms}ms (attempt {attempt})", flush=True)
            return
        except Exception as exc:
            print(f"[Langfuse] Flush attempt {attempt} failed: {exc}", flush=True)
            if attempt == 2:
                return
            time.sleep(0.1)


@router.post(
    "/chat",
    response_model=ChatResponse,
    dependencies=[Depends(verify_api_key)],
)
def chat_with_assistant(request: Request, body: ChatRequest) -> ChatResponse:
    """Executes the Tier-1 ReAct Orchestrator -> Tier-2 kb_specialist graph."""
    try:
        run_assistant = request.app.state.run_assistant
        result = run_assistant(user_query=body.query, project_id=body.project_id)
    except Exception as exc:
        _flush_langfuse_deterministically()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc

    sources: list[RetrievedSource] = result.get("sources", [])
    seen_uris: set[str] = set()
    diagrams: list[DiagramAsset] = []
    for src in sources:
        for uri in src.image_uris:
            if uri not in seen_uris:
                seen_uris.add(uri)
                diagrams.append(
                    DiagramAsset(
                        section_heading=src.section_heading,
                        title=src.title,
                        image_uri=uri,
                    )
                )

    _flush_langfuse_deterministically()

    return ChatResponse(
        project_id=body.project_id,
        query=body.query,
        selected_route=result.get("selected_route", "kb_specialist"),
        answer=result.get("final_answer", ""),
        sources=sources,
        diagrams=diagrams,
        debug_info=result.get("debug_info", {}),
    )
