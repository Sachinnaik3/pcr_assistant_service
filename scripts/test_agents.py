import json
from langfuse import get_client

from app.agents.orchestrator import build_assistant_graph
from app.knowledge.retriever import KnowledgeRetriever
from app.knowledge.vector_store import ProjectVectorStore


def main() -> None:
    store = ProjectVectorStore()
    retriever = KnowledgeRetriever(vector_store=store)
    run_assistant = build_assistant_graph(retriever=retriever)

    test_queries = [
        # 1. Single-specialist (QA log code triage)
        "What causes BUS-021 and which log category does it belong to?",
        # 2. Compound 2-specialist split (PM scope + Architect state machine)
        "What is Domibus's scope and how does its outgoing state machine work?",
        # 3. Full 3-specialist parallel fan-out (PM + Architect + QA)
        "Explain this overall project from all perspectives.",
    ]

    try:
        for idx, query in enumerate(test_queries, start=1):
            print("=" * 90)
            print(f"TEST {idx}: {query}")
            print("=" * 90)
            result = run_assistant(user_query=query, project_id="proj_edelivery_demo")
            print(f"TIER-1 ROUTE : {result.get('selected_route')}")
            print(f"DISPATCH PLAN:\n{json.dumps(result.get('debug_info'), indent=2)}")
            print(
                f"CITATIONS    : {[f'{s.section_heading} (imgs={s.image_uris})' for s in result.get('sources', [])]}"
            )
            print("\nFINAL ANSWER:\n")
            print(result.get("final_answer", ""))
            print()

        get_client().flush()
        print("Flushed all agent traces to Langfuse (http://127.0.0.1:3000)!")
    finally:
        store.close()


if __name__ == "__main__":
    main()
