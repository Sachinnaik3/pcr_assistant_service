import uuid
import warnings
from google import genai
from google.genai import types
from google.genai.errors import APIError
from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient, models

from app.config import settings
from app.schemas import DocumentChunk, ProjectSectionCategory

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def _deterministic_point_id(chunk_id: str) -> str:
    """Generates a stable UUIDv5 from chunk_id so re-indexing overwrites cleanly."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class ProjectVectorStore:
    def __init__(self) -> None:
        if settings.qdrant_url:
            self.client = QdrantClient(
                url=settings.qdrant_url,
                api_key=settings.qdrant_api_key,
            )
        else:
            self.client = QdrantClient(path=str(settings.qdrant_dir))

        self.collection_name = settings.collection_name
        self.genai_client = genai.Client(api_key=settings.google_api_key)
        self.sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
        self._ensure_collection()

    def close(self) -> None:
        """Closes the underlying Qdrant client and releases any local storage lock."""
        self.client.close()

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=settings.embedding_dim,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(
                        modifier=models.Modifier.IDF,
                    )
                },
            )

        for field_name in ("project_id", "doc_id", "parent_id", "section_category"):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        for bool_field in ("has_diagram", "has_table"):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=bool_field,
                field_schema=models.PayloadSchemaType.BOOL,
            )
        return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=settings.embedding_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                )
            },
        )

        # Payload indexes for fast metadata filtering (used by Qdrant Cloud; harmless in local mode)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            for field_name in ("project_id", "doc_id", "parent_id", "section_category"):
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )

    def _embed_dense_batch(
        self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        """Embeds a batch of strings with automatic fallback across Gemini embedding models."""
        candidate_models = list(
            dict.fromkeys([settings.embedding_model, "gemini-embedding-001", "text-embedding-004"])
        )
        last_error: Exception | None = None

        for model_name in candidate_models:
            try:
                resp = self.genai_client.models.embed_content(
                    model=model_name,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=settings.embedding_dim,
                    ),
                )
                return [emb.values for emb in resp.embeddings]
            except APIError as e:
                last_error = e
                continue

        raise RuntimeError(f"All Gemini embedding models failed: {last_error}")

    def _embed_sparse_batch(self, texts: list[str]) -> list[models.SparseVector]:
        sparse_embeddings = list(self.sparse_model.embed(texts))
        return [
            models.SparseVector(
                indices=emb.indices.tolist(),
                values=emb.values.tolist(),
            )
            for emb in sparse_embeddings
        ]

    def upsert_chunks(self, chunks: list[DocumentChunk], batch_size: int = 32) -> int:
        """Indexes DocumentChunk objects into Qdrant with both dense and sparse vectors."""
        if not chunks:
            return 0

        total_upserted = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]

            # Prepend section heading so embeddings retain structural context
            texts_to_embed = [
                f"{chunk.section_heading}\n\n{chunk.chunk_text}" for chunk in batch
            ]

            dense_vectors = self._embed_dense_batch(
                texts_to_embed, task_type="RETRIEVAL_DOCUMENT"
            )
            sparse_vectors = self._embed_sparse_batch(texts_to_embed)

            points = [
                models.PointStruct(
                    id=_deterministic_point_id(chunk.chunk_id),
                    vector={
                        DENSE_VECTOR_NAME: dense_vec,
                        SPARSE_VECTOR_NAME: sparse_vec,
                    },
                    payload=chunk.model_dump(mode="json"),
                )
                for chunk, dense_vec, sparse_vec in zip(batch, dense_vectors, sparse_vectors)
            ]

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            total_upserted += len(points)

        return total_upserted

    def delete_document(self, doc_id: str) -> None:
        """Removes all chunks belonging to a document before re-ingesting an updated version."""
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchValue(value=doc_id),
                        )
                    ]
                )
            ),
            wait=True,
        )

    def hybrid_search(
        self,
        query: str,
        project_id: str,
        category: ProjectSectionCategory | None = None,
        limit: int = 6,
    ) -> list[DocumentChunk]:
        """Runs hybrid Dense + BM25 search fused with RRF and scoped to project_id."""
        must_conditions: list[models.Condition] = [
            models.FieldCondition(
                key="project_id",
                match=models.MatchValue(value=project_id),
            )
        ]
        if category is not None:
            must_conditions.append(
                models.FieldCondition(
                    key="section_category",
                    match=models.MatchValue(value=category.value),
                )
            )

        query_filter = models.Filter(must=must_conditions)

        dense_query = self._embed_dense_batch([query], task_type="RETRIEVAL_QUERY")[0]
        sparse_query = self._embed_sparse_batch([query])[0]

        prefetch_limit = max(limit * 3, 15)
        response = self.client.query_points(
            collection_name=self.collection_name,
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


def format_hits_for_llm(hits: list[DocumentChunk]) -> str:
    """Deduplicates retrieved chunks by parent_id and formats full section context for Gemini."""
    if not hits:
        return "No relevant project documentation found."

    blocks: list[str] = []
    seen_parents: set[str] = set()

    for chunk in hits:
        if chunk.parent_id not in seen_parents:
            seen_parents.add(chunk.parent_id)
            body = chunk.parent_section_content
            # If the parent section was capped at 6K and this match came from beyond the cutoff
            if body.endswith("...[truncated]") and chunk.chunk_text not in body:
                body = f"{body}\n\n--- Exact Matched Excerpt ---\n{chunk.chunk_text}"
        elif chunk.chunk_text not in chunk.parent_section_content:
            # Same section already included, but this hit is an additional slice past the 6K cap
            body = f"## {chunk.section_heading} (continued)\n\n{chunk.chunk_text}"
        else:
            # Already covered inside the parent section we just emitted
            continue

        blocks.append(
            f'<source title="{chunk.title}" section="{chunk.section_heading}" '
            f'category="{chunk.section_category.value}" images="{chunk.image_uris}">\n'
            f"{body}\n</source>"
        )

    return "\n\n".join(blocks)
