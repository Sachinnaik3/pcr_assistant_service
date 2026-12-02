import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from app.knowledge.retriever import RetrievedSource
from app.schemas import ProjectSectionCategory

SpecialistRole = Literal["architect", "pm", "qa"]


class SpecialistTask(BaseModel):
    """Focused sub-task dispatched to a specific domain specialist inside kb_specialist."""
    specialist: SpecialistRole = Field(
        description=(
            "Target specialist:\n"
            "- 'architect': System design, diagrams, state machines, data model, plugins, protocols.\n"
            "- 'pm': Project scope, problem statement, milestones, timelines, external dependencies.\n"
            "- 'qa': Log/error codes (e.g., BUS-021), non-functional constraints, acceptance criteria, testing."
        )
    )
    sub_query: str = Field(
        description="Clean, self-contained search query tailored for this specialist's sub-question."
    )
    categories: list[ProjectSectionCategory] = Field(
        default_factory=list,
        description="Target ProjectSectionCategory filters for Qdrant pre-filtering.",
    )
    has_diagram: bool | None = Field(
        default=None,
        description="Set true ONLY if this sub-question involves a diagram, state machine, or ER chart.",
    )
    has_table: bool | None = Field(
        default=None,
        description="Set true ONLY if this sub-question involves tabular data, log codes, or NFR matrices.",
    )


class KBDispatchPlan(BaseModel):
    """Structured query decomposition & specialist routing plan (1 to 3 parallel tasks)."""
    tasks: list[SpecialistTask] = Field(
        min_length=1,
        max_length=3,
        description=(
            "1 task for single-domain questions; 2-3 focused tasks when a compound or 'all perspectives' "
            "question spans multiple domains (e.g., PM scope + Architect state machine)."
        ),
    )


class SpecialistFinding(BaseModel):
    """Output produced by an individual specialist worker node."""
    specialist: SpecialistRole
    sub_query: str
    formatted_context: str
    sources: list[RetrievedSource] = Field(default_factory=list)
    used_fallback: bool = False


class AssistantState(TypedDict, total=False):
    """Tier-1 ReAct Orchestrator state (ready for SqliteSaver conversational memory)."""
    messages: Annotated[list[AnyMessage], add_messages]
    user_query: str
    project_id: str
    selected_route: str
    final_answer: str
    sources: list[RetrievedSource]
    debug_info: dict


class KBSpecialistState(TypedDict, total=False):
    """Tier-2 state encapsulated strictly inside the kb_specialist subgraph."""
    user_query: str
    project_id: str
    dispatch_tasks: list[SpecialistTask]
    findings: Annotated[list[SpecialistFinding], operator.add]
    final_answer: str
    sources: list[RetrievedSource]
    debug_info: dict


class SpecialistWorkerInput(TypedDict):
    """Payload sent via LangGraph Send() to an individual specialist node."""
    project_id: str
    task: SpecialistTask
