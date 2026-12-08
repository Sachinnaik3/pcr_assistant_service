import os

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
APP_API_KEY = os.getenv("APP_API_KEY", "")
AUTH_HEADERS = {"X-API-Key": APP_API_KEY} if APP_API_KEY else {}


def resolve_image_url(image_uri: str) -> str:
    """Supports both full cloud URLs (GCS) and relative local /static/images paths."""
    if image_uri.startswith(("http://", "https://")):
        return image_uri
    return f"{API_BASE_URL}{image_uri}"


st.set_page_config(
    page_title="PCR Project Assistant",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 PCR Multi-Agent Project Assistant")
st.caption("2-Tier LangGraph Orchestrator • Hybrid Qdrant RAG (Dense + BM25) • Langfuse Traced")

# --- Sidebar: Project Context & Document Ingestion ---
with st.sidebar:
    st.header("📁 Project Workspace")
    project_id = st.text_input("Project ID", value="proj_edelivery_demo")

    st.subheader("Upload Project PDF")
    uploaded_file = st.file_uploader("Select a PDF specification", type=["pdf"])
    if uploaded_file is not None and st.button("Ingest & Index PDF", use_container_width=True):
        with st.spinner("Parsing layout, extracting diagrams, and indexing into Qdrant..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                data = {"project_id": project_id}
                resp = httpx.post(
                    f"{API_BASE_URL}/api/v1/documents/upload",
                    files=files,
                    data=data,
                    headers=AUTH_HEADERS,
                    timeout=300.0,
                )
                resp.raise_for_status()
                info = resp.json()
                st.success(f"Indexed **{info['title']}** ({info['chunks_indexed']} chunks)")
            except Exception as exc:
                st.error(f"Upload failed: {exc}")

    st.divider()
    st.subheader("Indexed Documents")
    try:
        docs_resp = httpx.get(
            f"{API_BASE_URL}/api/v1/documents",
            params={"project_id": project_id},
            headers=AUTH_HEADERS,
            timeout=10.0,
        )
        if docs_resp.status_code == 200:
            docs = docs_resp.json()
            if not docs:
                st.info("No documents indexed for this project yet.")
            for doc in docs:
                st.markdown(f"- **{doc['title']}** (`{doc['chunk_count']}` chunks)")
        elif docs_resp.status_code == 401:
            st.error("Unauthorized: Check APP_API_KEY configuration.")
        else:
            st.warning("Could not fetch document list.")
    except Exception:
        st.warning(f"Backend API is unreachable at {API_BASE_URL}.")

# --- Chat State ---
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("diagrams"):
            with st.expander(f"📐 Referenced Diagrams ({len(msg['diagrams'])})", expanded=True):
                cols = st.columns(min(len(msg["diagrams"]), 2))
                for idx, diag in enumerate(msg["diagrams"]):
                    with cols[idx % 2]:
                        st.image(
                            resolve_image_url(diag["image_uri"]),
                            caption=f"{diag['title']} — {diag['section_heading']}",
                            use_container_width=True,
                        )
        if msg.get("debug_info"):
            with st.expander("🧭 Agent Routing & Specialist Dispatch Plan"):
                st.json(msg["debug_info"])
        if msg.get("sources"):
            with st.expander(f"📚 Grounded Sources ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.markdown(
                        f"- **[{s['section_category']}]** `{s['title']}` — *{s['section_heading']}*"
                    )

# --- Prompt Input ---
if prompt := st.chat_input("Ask about architecture, diagrams, scope, milestones, or BUS error codes..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Orchestrating specialists & querying Knowledge Base..."):
            try:
                resp = httpx.post(
                    f"{API_BASE_URL}/api/v1/chat",
                    json={"project_id": project_id, "query": prompt},
                    headers=AUTH_HEADERS,
                    timeout=120.0,
                )
                resp.raise_for_status()
                payload = resp.json()

                answer = payload["answer"]
                diagrams = payload.get("diagrams", [])
                sources = payload.get("sources", [])
                debug_info = payload.get("debug_info", {})

                st.markdown(answer)

                if diagrams:
                    with st.expander(f"📐 Referenced Diagrams ({len(diagrams)})", expanded=True):
                        cols = st.columns(min(len(diagrams), 2))
                        for idx, diag in enumerate(diagrams):
                            with cols[idx % 2]:
                                st.image(
                                    resolve_image_url(diag["image_uri"]),
                                    caption=f"{diag['title']} — {diag['section_heading']}",
                                    use_container_width=True,
                                )

                if debug_info:
                    with st.expander("🧭 Agent Routing & Specialist Dispatch Plan"):
                        st.json(debug_info)

                if sources:
                    with st.expander(f"📚 Grounded Sources ({len(sources)})"):
                        for s in sources:
                            st.markdown(
                                f"- **[{s['section_category']}]** `{s['title']}` — *{s['section_heading']}*"
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "diagrams": diagrams,
                        "sources": sources,
                        "debug_info": debug_info,
                    }
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")
