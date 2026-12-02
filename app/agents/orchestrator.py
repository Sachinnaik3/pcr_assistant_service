import os

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langfuse import observe
from langgraph.graph import START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agents.state import AssistantState
from app.agents.tools.kb_tool import create_kb_tool
from app.config import settings
from app.knowledge.retriever import KnowledgeRetriever


ORCHESTRATOR_REACT_PROMPT = """
ROLE: Top-Level Enterprise Project Assistant Orchestrator (ReAct Agent).
GOAL: Understand the user's request, enforce strict project-domain guardrails, invoke the appropriate specialist tool(s), and deliver an accurate, well-cited final answer.

OPERATING RULES:
1. **Topical Guardrails (No Tool Calls):**
   - For simple greetings/thanks or questions about your capabilities, respond politely without calling any tools.
   - For general world knowledge, politics, public holidays, weather, sports, or topics unrelated to software/project documentation (e.g., "Who is the Prime Minister of India?", "When is the next holiday in Bengaluru?"), politely decline without calling any tools.
2. **Project Knowledge Queries:**
   - For any question about project documentation, architecture, diagrams, message state machines, database schemas, scope, milestones, dependencies, error/log codes, or acceptance criteria, call `consult_project_kb` with a clear, self-contained query.
3. **Preserving Grounded Findings:**
   - When `consult_project_kb` returns a synthesized, cited response, preserve all inline `[Document Title — Section Heading]` citations and exact technical identifiers (e.g., `BUS-021`, `READY_TO_SEND`, `tb_user_message`) faithfully in your final reply. Never invent facts beyond tool outputs.
""".strip()


def _configure_langfuse_env() -> None:
    if settings.langfuse_public_key and settings.langfuse_secret_key:
        os.environ.setdefault("LANGFUSE_PUBLIC_KEY", settings.langfuse_public_key)
        os.environ.setdefault("LANGFUSE_SECRET_KEY", settings.langfuse_secret_key)
        os.environ.setdefault("LANGFUSE_BASE_URL", settings.langfuse_base_url)
        os.environ.setdefault("LANGFUSE_HOST", settings.langfuse_base_url)


def _extract_text_content(message: AIMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        ]
        return "".join(parts).strip()
    return str(content).strip()


def build_assistant_graph(retriever: KnowledgeRetriever):
    """Builds and compiles the Tier-1 ReAct Orchestrator with ToolNode + tools_condition."""
    _configure_langfuse_env()

    tools = [
        create_kb_tool(retriever=retriever),
    ]

    primary_llm = ChatGoogleGenerativeAI(
        model=settings.vlm_model,
        api_key=settings.google_api_key,
        temperature=0.0,
    ).bind_tools(tools)

    fallback_llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        api_key=settings.google_api_key,
        temperature=0.0,
    ).bind_tools(tools)

    llm = primary_llm.with_fallbacks([fallback_llm])

    @observe(name="orchestrator_react_agent")
    def orchestrator_agent(state: AssistantState) -> dict:
        messages = [SystemMessage(content=ORCHESTRATOR_REACT_PROMPT), *state.get("messages", [])]
        response: AIMessage = llm.invoke(messages)

        updates: dict = {"messages": [response]}
        if not response.tool_calls:
            updates["final_answer"] = _extract_text_content(response)
            if not state.get("selected_route"):
                updates["selected_route"] = "direct_or_guardrail"
                updates["sources"] = []
                updates["debug_info"] = {
                    "selected_route": "direct_or_guardrail",
                    "guardrail_or_chitchat": True,
                }
        return updates

    workflow = StateGraph(AssistantState)
    workflow.add_node("orchestrator", orchestrator_agent)
    workflow.add_node("tools", ToolNode(tools))

    workflow.add_edge(START, "orchestrator")
    workflow.add_conditional_edges("orchestrator", tools_condition)
    workflow.add_edge("tools", "orchestrator")

    compiled = workflow.compile()

    @observe(name="assistant_orchestrator_run")
    def invoke_assistant(user_query: str, project_id: str = "proj_edelivery_demo") -> AssistantState:
        return compiled.invoke(
            {
                "messages": [HumanMessage(content=user_query)],
                "user_query": user_query,
                "project_id": project_id,
                "selected_route": "",
                "sources": [],
                "debug_info": {},
            },
            config={
                "configurable": {"project_id": project_id},
                "recursion_limit": 8,
            },
        )

    return invoke_assistant
