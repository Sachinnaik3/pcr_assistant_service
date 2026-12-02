from langfuse import observe

from app.agents.state import SpecialistFinding, SpecialistRole, SpecialistWorkerInput
from app.knowledge.retriever import KnowledgeRetriever
from app.schemas import ProjectSectionCategory

# Domain guardrails: each specialist owns its allowed Qdrant category slice
SPECIALIST_CATEGORY_SCOPE: dict[SpecialistRole, list[ProjectSectionCategory]] = {
    "architect": [ProjectSectionCategory.ARCHITECTURE],
    "pm": [
        ProjectSectionCategory.SCOPE,
        ProjectSectionCategory.PROBLEM_STATEMENT,
        ProjectSectionCategory.MILESTONES,
        ProjectSectionCategory.DEPENDENCIES,
    ],
    "qa": [
        ProjectSectionCategory.ACCEPTANCE_CRITERIA,
        ProjectSectionCategory.ARCHITECTURE,
    ],
}


@observe(as_type="span")
def execute_specialist_retrieval(
    role: SpecialistRole,
    worker_input: SpecialistWorkerInput,
    retriever: KnowledgeRetriever,
) -> dict:
    """Runs role-scoped hybrid retrieval for a single specialist worker."""
    task = worker_input["task"]
    allowed = SPECIALIST_CATEGORY_SCOPE[role]

    # Intersect LLM-planned categories with the specialist's domain scope
    scoped_categories = [c for c in task.categories if c in allowed] or allowed

    bundle = retriever.retrieve(
        query=task.sub_query,
        project_id=worker_input["project_id"],
        categories=scoped_categories,
        has_diagram=task.has_diagram,
        has_table=task.has_table,
        limit=4,
        enable_fallback=True,
    )

    finding = SpecialistFinding(
        specialist=role,
        sub_query=task.sub_query,
        formatted_context=bundle.formatted_context,
        sources=bundle.sources,
        used_fallback=bundle.used_fallback,
    )
    return {"findings": [finding]}
