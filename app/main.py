from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langfuse import get_client

from app.agents.orchestrator import build_assistant_graph
from app.api.routes import router as api_router
from app.config import settings
from app.ingestion.pdf_parser import PDFParser
from app.knowledge.retriever import KnowledgeRetriever
from app.knowledge.vector_store import ProjectVectorStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    store = ProjectVectorStore()
    retriever = KnowledgeRetriever(vector_store=store)
    app.state.vector_store = store
    app.state.retriever = retriever
    app.state.run_assistant = build_assistant_graph(retriever=retriever)
    app.state.pdf_parser = PDFParser()
    try:
        yield
    finally:
        get_client().flush()
        store.close()


app = FastAPI(
    title="PCR Multi-Agent Project Assistant API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve extracted architecture diagrams at /static/images/<doc_id>/diagram_N.png
app.mount("/static/images", StaticFiles(directory=str(settings.images_dir)), name="images")
app.include_router(api_router)
