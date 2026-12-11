import time

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError
from langfuse import observe
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.agents.specialists import execute_specialist_retrieval
from app.agents.state import (
    KBDispatchPlan,
    KBSpecialistState,
    SpecialistRole,
    SpecialistTask,
    SpecialistWorkerInput,
)
from app.config import settings
from app.knowledge.retriever import KnowledgeRetriever, RetrievedSource

FALLBACK_GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
]


DISPATCH_SYSTEM_PROMPT = """You are the Knowledge Base Dispatcher for an enterprise project assistant.
Decompose the user's question into 1 to 3 focused sub-tasks for domain specialists:
- 'architect': System design, diagrams, message state machines, database schemas/tables, plugins, protocols.
- 'pm': Project scope, purpose, problem statement, milestones, release dates, external dependencies.
- 'qa': Error/log codes (e.g., BUS-021), non-functional constraints/goals, acceptance criteria, verification rules.

Rules:
1. For single-topic questions, emit 1 focused task.
2. For compound questions (e.g., scope + state machine), split into 2 separate tasks with clean sub_queries.
3. For broad 'all perspectives' / 'overall project' questions, emit 3 tasks (pm, architect, qa).
4. Set has_diagram=True only when diagrams, state machines, or ER data models are relevant.
5. Set has_table=True only when log code tables, NFR matrices, or structured tables are relevant."""


SYNTHESIS_SYSTEM_PROMPT = """You are a Principal Technical Project Assistant synthesizing findings from specialist agents (Architect, PM, QA).
Rules:
1. Answer strictly using the facts in <specialist_findings>. Never invent or extrapolate details.
2. Cite every claim inline using [Document Title — Section Heading].
3. When multiple perspectives are present (e.g., PM + Architect + QA), organize the answer cleanly with clear headings for each perspective.
4. Preserve exact technical identifiers (e.g., BUS-021, READY_TO_SEND, tb_user_message) and mention relevant diagram paths if provided.
5. If the findings do not contain the requested information, explicitly state that the uploaded documentation does not contain it."""


def _call_gemini_with_fallback(
    client: genai.Client,
    contents: str,
    config: types.GenerateContentConfig,
) -> str:
    """Tries primary Gemini model, failing over to lighter high-availability Gemini models on 503/429/timeout."""
    candidates = list(dict.fromkeys([settings.vlm_model, *FALLBACK_GEMINI_MODELS]))
    last_exc: Exception | None = None

    for model_name in candidates:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                return (resp.text or "").strip()
            except Exception as exc:
                last_exc = exc
                code = getattr(exc, "code", None)
                is_transient = code in (429, 500, 503, 504) or isinstance(exc, (TimeoutError, httpx.TimeoutException))
                if is_transient:
                    if attempt == 0:
                        time.sleep(1.5)
                        continue
                    break
                raise
    raise last_exc  # type: ignore[misc]


def _plan_dispatch(client: genai.Client, user_query: str) -> KBDispatchPlan:
    prompt = f"User Question: {user_query}"
    try:
        raw_json = _call_gemini_with_fallback(
            client=client,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=DISPATCH_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=KBDispatchPlan,
                http_options=types.HttpOptions(timeout=25_000),
            ),
        )
        return KBDispatchPlan.model_validate_json(raw_json)
    except APIError:
        if not settings.openrouter_api_key:
            raise
        schema_hint = (
            '\nReturn JSON: {"tasks": [{"specialist": "architect|pm|qa", "sub_query": str, '
            '"categories": ["ARCHITECTURE"|"SCOPE"|"PROBLEM_STATEMENT"|"MILESTONES"|"DEPENDENCIES"|"ACCEPTANCE_CRITERIA"|"GENERAL"], '
            '"has_diagram": bool|null, "has_table": bool|null}]}'
        )
        r = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
            json={
                "model": settings.openrouter_vlm_model,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": DISPATCH_SYSTEM_PROMPT + schema_hint},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=30.0,
        )
        r.raise_for_status()
        return KBDispatchPlan.model_validate_json(r.json()["choices"][0]["message"]["content"])


def _generate_synthesis(client: genai.Client, prompt: str) -> str:
    try:
        return _call_gemini_with_fallback(
            client=client,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYNTHESIS_SYSTEM_PROMPT,
                http_options=types.HttpOptions(timeout=30_000),
            ),
        )
    except APIError:
        if not settings.openrouter_api_key:
            raise
        r = httpx.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
            json={
                "model": settings.openrouter_vlm_model,
                "messages": [
                    {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            },
            timeout=30.0,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def build_kb_specialist_subgraph(retriever: KnowledgeRetriever):
    """Builds and compiles the Tier-2 kb_specialist subgraph with parallel specialist fan-out."""
    client = genai.Client(api_key=settings.google_api_key)

    @observe(name="kb_dispatcher")
    def kb_dispatcher(state: KBSpecialistState) -> dict:
        plan = _plan_dispatch(client, state["user_query"])
        # Deduplicate tasks by specialist role while preserving order (max 3)
        seen_roles: set[SpecialistRole] = set()
        unique_tasks: list[SpecialistTask] = []
        for t in plan.tasks:
            if t.specialist not in seen_roles:
                seen_roles.add(t.specialist)
                unique_tasks.append(t)
        return {"dispatch_tasks": unique_tasks[:3]}

    def fan_out_to_specialists(state: KBSpecialistState) -> list[Send]:
        return [
            Send(
                f"{task.specialist}_agent",
                SpecialistWorkerInput(project_id=state["project_id"], task=task),
            )
            for task in state.get("dispatch_tasks", [])
        ]

    def architect_agent(state: SpecialistWorkerInput) -> dict:
        return execute_specialist_retrieval("architect", state, retriever)

    def pm_agent(state: SpecialistWorkerInput) -> dict:
        return execute_specialist_retrieval("pm", state, retriever)

    def qa_agent(state: SpecialistWorkerInput) -> dict:
        return execute_specialist_retrieval("qa", state, retriever)

    @observe(name="kb_synthesizer")
    def kb_synthesizer(state: KBSpecialistState) -> dict:
        findings = state.get("findings", [])
        deduped_sources: dict[str, RetrievedSource] = {}
        context_blocks: list[str] = []

        for f in findings:
            for src in f.sources:
                if src.parent_id not in deduped_sources:
                    deduped_sources[src.parent_id] = src
            context_blocks.append(
                f"=== {f.specialist.upper()} SPECIALIST FINDINGS (Sub-Query: \"{f.sub_query}\") ===\n"
                f"{f.formatted_context}"
            )

        merged_sources = list(deduped_sources.values())
        if not merged_sources:
            answer = "The uploaded project documentation does not contain information to answer this question."
        else:
            prompt = (
                f"<specialist_findings>\n{chr(10).join(context_blocks)}\n</specialist_findings>\n\n"
                f"Original User Question: {state['user_query']}"
            )
            answer = _generate_synthesis(client, prompt)

        return {
            "final_answer": answer,
            "sources": merged_sources,
            "debug_info": {
                "dispatched_tasks": [
                    {
                        "specialist": t.specialist,
                        "sub_query": t.sub_query,
                        "categories": [c.value for c in t.categories],
                        "has_diagram": t.has_diagram,
                        "has_table": t.has_table,
                    }
                    for t in state.get("dispatch_tasks", [])
                ],
                "used_fallback": any(f.used_fallback for f in findings),
                "unique_sections_retrieved": len(merged_sources),
            },
        }

    graph = StateGraph(KBSpecialistState)
    graph.add_node("kb_dispatcher", kb_dispatcher)
    graph.add_node("architect_agent", architect_agent)
    graph.add_node("pm_agent", pm_agent)
    graph.add_node("qa_agent", qa_agent)
    graph.add_node("kb_synthesizer", kb_synthesizer)

    graph.add_edge(START, "kb_dispatcher")
    graph.add_conditional_edges(
        "kb_dispatcher",
        fan_out_to_specialists,
        ["architect_agent", "pm_agent", "qa_agent"],
    )
    graph.add_edge("architect_agent", "kb_synthesizer")
    graph.add_edge("pm_agent", "kb_synthesizer")
    graph.add_edge("qa_agent", "kb_synthesizer")
    graph.add_edge("kb_synthesizer", END)

    return graph.compile()
