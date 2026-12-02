import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError

from app.config import settings
from app.knowledge.retriever import KnowledgeRetriever
from app.knowledge.vector_store import ProjectVectorStore
from app.schemas import ProjectSectionCategory


SYSTEM_PROMPT = (
    "You are a Technical Project Assistant. Answer the user's question strictly using "
    "the provided <context> sources.\n"
    "Rules:\n"
    "1. Rely ONLY on facts explicitly stated in <context>. Do not guess or invent details.\n"
    "2. Cite every claim inline using [Document Title — Section Heading].\n"
    "3. If a source includes a relevant ```mermaid``` diagram, preserve or summarize its flow accurately.\n"
    "4. If the context does not contain enough information to answer fully, state clearly what is missing."
)


def generate_grounded_summary(client: genai.Client, query: str, formatted_context: str) -> str:
    """Generates a grounded summary from retrieved <source> context with OpenRouter fallback."""
    if not formatted_context.strip():
        return "No relevant context found in the project knowledge base."

    user_prompt = f"<context>\n{formatted_context}\n</context>\n\nUser Question: {query}"

    try:
        resp = client.models.generate_content(
            model=settings.vlm_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        return (resp.text or "").strip()
    except APIError as exc:
        if not settings.openrouter_api_key:
            return f"[Gemini Error: {exc}]"

        # Automatic fallback to OpenRouter if configured in .env
        or_resp = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {settings.openrouter_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": settings.openrouter_vlm_model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
            },
            timeout=60.0,
        )
        or_resp.raise_for_status()
        return or_resp.json()["choices"][0]["message"]["content"].strip()


def main() -> None:
    store = ProjectVectorStore()
    retriever = KnowledgeRetriever(vector_store=store)
    genai_client = genai.Client(api_key=settings.google_api_key)

    try:
        scenarios = [
            {
                "label": "1. Exact Log Code (Hybrid BM25 + Dense)",
                "query": "What causes BUS-021 and how is it categorized?",
                "categories": [ProjectSectionCategory.ARCHITECTURE],
                "has_diagram": None,
                "has_table": None,
            },
            {
                "label": "2. Diagram-Filtered Architecture Query",
                "query": "Explain the outgoing message retry and send state machine",
                "categories": [ProjectSectionCategory.ARCHITECTURE],
                "has_diagram": True,
                "has_table": None,
            },
            {
                "label": "3. Multi-Category + Automatic Fallback Test",
                "query": "What are the key milestones, timelines, or dependencies?",
                "categories": [ProjectSectionCategory.MILESTONES, ProjectSectionCategory.DEPENDENCIES],
                "has_diagram": None,
                "has_table": None,
            },
            {
                "label": "4. Scope & Purpose Query",
                "query": "What is the scope and purpose of Domibus?",
                "categories": [ProjectSectionCategory.SCOPE],
                "has_diagram": None,
                "has_table": None,
            },
        ]

        for s in scenarios:
            print("=" * 80)
            print(f"SCENARIO : {s['label']}")
            print(f"QUERY    : {s['query']}")

            bundle = retriever.retrieve(
                query=s["query"],
                project_id="proj_edelivery_demo",
                categories=s["categories"],
                has_diagram=s["has_diagram"],
                has_table=s["has_table"],
                limit=4,
            )

            print(
                f"STATS    : {bundle.raw_chunk_count} child chunks -> "
                f"{len(bundle.sources)} unique sections | used_fallback={bundle.used_fallback}"
            )
            print("CITATIONS & IMAGES:")
            for src in bundle.sources:
                print(
                    f"  • [{src.section_category.value}] {src.section_heading} "
                    f"(table={src.has_table}, diagram={src.has_diagram}, images={src.image_uris})"
                )

            print("\nLLM SUMMARY:")
            summary = generate_grounded_summary(genai_client, s["query"], bundle.formatted_context)
            print(summary)
            print()
    finally:
        store.close()


if __name__ == "__main__":
    main()
