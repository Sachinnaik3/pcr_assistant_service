from collections import Counter
from qdrant_client import QdrantClient
from app.config import settings


def main() -> None:
    client = QdrantClient(path=str(settings.qdrant_dir))
    collection_name = settings.collection_name

    try:
        # 1. Collection Schema & Health
        info = client.get_collection(collection_name)
        total = client.count(collection_name).count
        print(f"=== COLLECTION: {collection_name} ===")
        print(f"Status        : {info.status}")
        print(f"Total Points  : {total}")
        print(f"Dense Config  : {info.config.params.vectors}")
        print(f"Sparse Config : {info.config.params.sparse_vectors}\n")

        # 2. Scroll All Points to Summarize Metadata Distribution
        all_points, _ = client.scroll(
            collection_name=collection_name,
            limit=1000,
            with_payload=True,
            with_vectors=False,
        )

        categories = Counter(p.payload.get("section_category") for p in all_points)
        docs = Counter(p.payload.get("doc_id") for p in all_points)
        tables = sum(1 for p in all_points if p.payload.get("has_table"))
        diagrams = sum(1 for p in all_points if p.payload.get("has_diagram"))

        print("=== METADATA BREAKDOWN ===")
        print(f"Documents     : {dict(docs)}")
        print(f"Categories    : {dict(categories)}")
        print(f"Has Table     : {tables} chunks")
        print(f"Has Diagram   : {diagrams} chunks\n")

        # 3. Inspect One Full Point (ID + Dense + Sparse + Payload)
        sample_points, _ = client.scroll(
            collection_name=collection_name,
            limit=1,
            with_payload=True,
            with_vectors=True,
        )
        if sample_points:
            p = sample_points[0]
            dense_vec = p.vector["dense"]
            sparse_vec = p.vector["sparse"]

            print("=== SAMPLE POINT ===")
            print(f"Point UUID    : {p.id}")
            print(f"Chunk ID      : {p.payload['chunk_id']}")
            print(f"Parent ID     : {p.payload['parent_id']}")
            print(f"Section       : {p.payload['section_heading']} ({p.payload['section_category']})")
            print(f"Dense Vector  : len={len(dense_vec)}, first_5={[round(x, 4) for x in dense_vec[:5]]}")
            print(f"Sparse Vector : nnz={len(sparse_vec.indices)}, indices={sparse_vec.indices[:8]}, values={[round(v, 3) for v in sparse_vec.values[:8]]}")
            print(f"Chunk Preview : {p.payload['chunk_text'][:160]!r}...")
    finally:
        client.close()


if __name__ == "__main__":
    main()
