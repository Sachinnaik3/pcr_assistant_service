from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.types import Command

from app.agents.kb_subgraph import build_kb_specialist_subgraph
from app.knowledge.retriever import KnowledgeRetriever


def create_kb_tool(retriever: KnowledgeRetriever) -> BaseTool:
    """Factory that builds the standalone `consult_project_kb` tool bound to a KnowledgeRetriever."""
    kb_specialist_subgraph = build_kb_specialist_subgraph(retriever=retriever)

    @tool
    def consult_project_kb(
        query: str,
        tool_call_id: Annotated[str, InjectedToolCallId],
        config: RunnableConfig,
    ):
        """Consult the multi-specialist Project Knowledge Base (PM, Architect, QA).
        Use for: project documentation, system architecture, diagrams, message state machines,
        database schemas, plugins, scope, purpose, milestones, dependencies, log/error codes
        (e.g., BUS-021), and non-functional or acceptance criteria.
        """
        configurable = config.get("configurable", {})
        project_id = configurable.get("project_id", "proj_edelivery_demo")

        result = kb_specialist_subgraph.invoke(
            {"user_query": query, "project_id": project_id}
        )
        answer = result.get("final_answer", "")
        sources = result.get("sources", [])
        kb_debug = result.get("debug_info", {})

        return Command(
            update={
                "selected_route": "kb_specialist",
                "sources": sources,
                "debug_info": {
                    "selected_route": "kb_specialist",
                    "tool_query": query,
                    **kb_debug,
                },
                "messages": [
                    ToolMessage(
                        content=answer,
                        tool_call_id=tool_call_id,
                    )
                ],
            }
        )

    return consult_project_kb
