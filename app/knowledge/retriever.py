from pydantic import BaseModel, Field
from qdrant_client import models

from app.knowledge.vector_store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    ProjectVectorStore,
    format_hits_for_llm,
)
from app.schemas import DocumentChunk, ProjectSectionCategory


class RetrievedSource(BaseModel):
    """Deduplicated section-level citation and visual assets for the API/UI layer."""
    doc_id: str
    parent_id: str
    title: str
    section_heading: str
    section_category: ProjectSectionCategory
    source_type: str
    source_uri: str
    has_table: bool = False
    has_diagram: bool = False
    image_uris: list[str] = Field(default_factory=list)


class RetrievalBundle(BaseModel):
    """Complete retrieval payload handed to LangGraph agents and FastAPI responses."""
    query: str
    project_id: str
    formatted_context: str
    sources: list[RetrievedSource] = Field(default_factory=list)
    raw_chunk_count: int = 0
    used_fallback: bool = False


class KnowledgeRetriever:
    """High-level hybrid retriever with multi-category filtering, fallback widening, and parent deduplication."""

    def __init__(self, vector_store: ProjectVectorStore) -> None:
        self.store = vector_store

    def _build_filter(
        self,
        project_id: str,
        categories: list[ProjectSectionCategory] | None = None,
        has_diagram: bool | None = None,
        has_table: bool | None = None,
    ) -> models.Filter:
        must_conditions: list[models.Condition] = [
            models.FieldCondition(
                key="project_id",
                match=models.MatchValue(value=project_id),
            )
        ]

        if categories:
            if len(categories) == 1:
                must_conditions.append(
                    models.FieldCondition(
                        key="section_category",
                        match=models.MatchValue(value=categories[0].value),
                    )
                )
            else:
                must_conditions.append(
                    models.FieldCondition(
                        key="section_category",
                        match=models.MatchAny(any=[c.value for c in categories]),
                    )
                )

        if has_diagram is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="has_diagram",
                    match=models.MatchValue(value=has_diagram),
                )
            )

        if has_table is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="has_table",
                    match=models.MatchValue(value=has_table),
                )
            )

        return models.Filter(must=must_conditions)

    def _search_with_vectors(
        self,
        dense_query: list[float],
        sparse_query: models.SparseVector,
        query_filter: models.Filter,
        limit: int,
    ) -> list[DocumentChunk]:
        prefetch_limit = max(limit * 3, 15)
        response = self.store.client.query_points(
            collection_name=self.store.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_query,
                    using=DENSE_VECTOR_NAME,
                    filter=query_filter,
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=sparse_query,
                    using=SPARSE_VECTOR_NAME,
                    filter=query_filter,
                    limit=prefetch_limit,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )

        return [
            DocumentChunk.model_validate(point.payload)
            for point in response.points
            if point.payload is not None
        ]

    @staticmethod
    def _extract_unique_sources(hits: list[DocumentChunk]) -> list[RetrievedSource]:
        """Builds deduplicated section citations and merges image_uris across matched sibling chunks."""
        sources_by_parent: dict[str, RetrievedSource] = {}

        for chunk in hits:
            existing = sources_by_parent.get(chunk.parent_id)
            if existing is None:
                sources_by_parent[chunk.parent_id] = RetrievedSource(
                    doc_id=chunk.doc_id,
                    parent_id=chunk.parent_id,
                    title=chunk.title,
                    section_heading=chunk.section_heading,
                    section_category=chunk.section_category,
                    source_type=chunk.source_type.value,
                    source_uri=chunk.source_uri,
                    has_table=chunk.has_table,
                    has_diagram=chunk.has_diagram,
                    image_uris=list(dict.fromkeys(chunk.image_uris)),
                )
            else:
                # Merge any image URIs or table/diagram flags from sibling chunks in the same section
                merged_images = list(dict.fromkeys([*existing.image_uris, *chunk.image_uris]))
                existing.image_uris = merged_images
                existing.has_table = existing.has_table or chunk.has_table
                existing.has_diagram = existing.has_diagram or chunk.has_diagram

        return list(sources_by_parent.values())

    def retrieve(
        self,
        query: str,
        project_id: str,
        categories: list[ProjectSectionCategory] | None = None,
        has_diagram: bool | None = None,
        has_table: bool | None = None,
        limit: int = 6,
        enable_fallback: bool = True,
    ) -> RetrievalBundle:
        """Executes hybrid retrieval, widens filter if sparse, and builds LLM + UI context."""
        # Embed query once and reuse vectors across primary + fallback searches
        dense_query = self.store._embed_dense_batch([query], task_type="RETRIEVAL_QUERY")[0]
        sparse_query = self.store._embed_sparse_batch([query])[0]

        primary_filter = self._build_filter(
            project_id=project_id,
            categories=categories,
            has_diagram=has_diagram,
            has_table=has_table,
        )
        hits = self._search_with_vectors(
            dense_query=dense_query,
            sparse_query=sparse_query,
            query_filter=primary_filter,
            limit=limit,
        )

        used_fallback = False
        # If strict category/asset filter yielded fewer than 2 hits, backfill from project-wide search
        if enable_fallback and len(hits) < 2 and (categories or has_diagram is not None or has_table is not None):
            used_fallback = True
            broad_filter = self._build_filter(project_id=project_id)
            broad_hits = self._search_with_vectors(
                dense_query=dense_query,
                sparse_query=sparse_query,
                query_filter=broad_filter,
                limit=limit,
            )
            seen_chunk_ids = {h.chunk_id for h in hits}
            for candidate in broad_hits:
                if candidate.chunk_id not in seen_chunk_ids:
                    hits.append(candidate)
                    seen_chunk_ids.add(candidate.chunk_id)
                if len(hits) >= limit:
                    break

        return RetrievalBundle(
            query=query,
            project_id=project_id,
            formatted_context=format_hits_for_llm(hits),
            sources=self._extract_unique_sources(hits),
            raw_chunk_count=len(hits),
            used_fallback=used_fallback,
        )
