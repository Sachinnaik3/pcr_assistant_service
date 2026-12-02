from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from app.agents.orchestrator import build_assistant_graph
from app.knowledge.retriever import RetrievedSource
from app.main import app
from app.schemas import ProjectSectionCategory, SourceType


def test_health_endpoint():
    """Verifies liveness endpoint needed for Docker & Cloud Run health checks."""
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_chat_endpoint_guardrail_blocks_off_topic():
    """Verifies off-topic queries return direct_or_guardrail with zero sources."""
    def fake_run_assistant(user_query: str, project_id: str = "proj_edelivery_demo"):
        return {
            "user_query": user_query,
            "project_id": project_id,
            "selected_route": "direct_or_guardrail",
            "final_answer": "I am scoped specifically to your project documentation.",
            "sources": [],
            "debug_info": {
                "selected_route": "direct_or_guardrail",
                "guardrail_or_chitchat": True,
            },
        }

    app.state.run_assistant = fake_run_assistant
    client = TestClient(app)

    response = client.post(
        "/api/v1/chat",
        json={"project_id": "proj_edelivery_demo", "query": "Who is the Prime Minister of India?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["selected_route"] == "direct_or_guardrail"
    assert body["sources"] == []
    assert body["diagrams"] == []
    assert body["debug_info"]["guardrail_or_chitchat"] is True


def test_chat_endpoint_returns_sources_and_deduped_diagrams():
    """Verifies kb_specialist results map cleanly to ChatResponse sources and deduplicated diagrams."""
    sample_source = RetrievedSource(
        parent_id="pdf_demo_s011",
        doc_id="pdf_demo",
        title="eDelivery Access Point",
        section_heading="9.2.1 Outgoing Message Lifecycle",
        section_category=ProjectSectionCategory.ARCHITECTURE,
        source_type=SourceType.PDF,
        source_uri="eDelivery-AP.pdf",
        score=0.92,
        has_diagram=True,
        has_table=False,
        image_uris=["data/images/pdf_demo/diagram_11.png"],
    )

    def fake_run_assistant(user_query: str, project_id: str = "proj_edelivery_demo"):
        return {
            "user_query": user_query,
            "project_id": project_id,
            "selected_route": "kb_specialist",
            "final_answer": "Outgoing messages start at READY_TO_SEND [eDelivery Access Point — 9.2.1 Outgoing Message Lifecycle].",
            "sources": [sample_source, sample_source],
            "debug_info": {"selected_route": "kb_specialist", "specialists_invoked": ["architect"]},
        }

    app.state.run_assistant = fake_run_assistant
    client = TestClient(app)

    response = client.post(
        "/api/v1/chat",
        json={"project_id": "proj_edelivery_demo", "query": "Explain the outgoing message state machine"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["selected_route"] == "kb_specialist"
    assert "READY_TO_SEND" in body["answer"]
    assert len(body["sources"]) == 2
    assert len(body["diagrams"]) == 1
    assert body["diagrams"][0]["image_uri"] == "data/images/pdf_demo/diagram_11.png"


def test_chat_endpoint_surfaces_backend_errors_cleanly():
    """Verifies unhandled agent errors return structured HTTP 500 details."""
    def failing_run_assistant(user_query: str, project_id: str = "proj_edelivery_demo"):
        raise RuntimeError("Simulated upstream LLM timeout")

    app.state.run_assistant = failing_run_assistant
    client = TestClient(app)

    response = client.post(
        "/api/v1/chat",
        json={"project_id": "proj_edelivery_demo", "query": "What causes BUS-021?"},
    )
    assert response.status_code == 500
    assert "RuntimeError: Simulated upstream LLM timeout" in response.json()["detail"]


def test_react_orchestrator_tool_loop_and_command_state_update():
    """Tests the real LangGraph StateGraph + ToolNode + Command(update=...) pipeline."""
    sample_source = RetrievedSource(
        parent_id="pdf_demo_s021",
        doc_id="pdf_demo",
        title="eDelivery Access Point",
        section_heading="Error Codes",
        section_category=ProjectSectionCategory.ACCEPTANCE_CRITERIA,
        source_type=SourceType.PDF,
        source_uri="eDelivery-AP.pdf",
        score=0.95,
        has_diagram=False,
        has_table=True,
        image_uris=[],
    )

    fake_subgraph = MagicMock()
    fake_subgraph.invoke.return_value = {
        "final_answer": "BUS-021 indicates payload validation failure [eDelivery Access Point — Error Codes].",
        "sources": [sample_source],
        "debug_info": {"specialists_invoked": ["qa"]},
    }

    # Turn 1: LLM decides to invoke `consult_project_kb`
    tool_call_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call_test_001",
                "name": "consult_project_kb",
                "args": {"query": "What causes BUS-021?"},
            }
        ],
    )
    # Turn 2: After receiving ToolMessage, LLM produces final cited answer
    final_msg = AIMessage(
        content="BUS-021 indicates payload validation failure [eDelivery Access Point — Error Codes]."
    )

    fake_bound_llm = MagicMock()
    fake_bound_llm.invoke.side_effect = [tool_call_msg, final_msg]

    fake_llm_instance = MagicMock()
    fake_llm_instance.bind_tools.return_value = fake_bound_llm
    fake_bound_llm.with_fallbacks.return_value = fake_bound_llm

    with (
        patch("app.agents.tools.kb_tool.build_kb_specialist_subgraph", return_value=fake_subgraph),
        patch("app.agents.orchestrator.ChatGoogleGenerativeAI", return_value=fake_llm_instance),
    ):
        run_assistant = build_assistant_graph(retriever=MagicMock())
        state = run_assistant(user_query="What causes BUS-021?", project_id="proj_edelivery_demo")

    assert state["selected_route"] == "kb_specialist"
    assert "BUS-021" in state["final_answer"]
    assert len(state["sources"]) == 1
    assert state["sources"][0].parent_id == "pdf_demo_s021"
    assert state["debug_info"]["specialists_invoked"] == ["qa"]
