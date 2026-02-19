"""
streamlit_app.py - Streamlit frontend for the Structured RAG Chatbot.

Run with:
    poetry run streamlit run streamlit_app.py
"""
import json
import requests
import streamlit as st

API_BASE = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Structured RAG Extractor",
    page_icon="🗂",
    layout="wide",
)

st.title("🗂 Structured RAG Extractor")
st.caption("Upload a PDF form → extract structured JSON via React Agent + FAISS")

# ── Backend health check ──────────────────────────────────────────────────────
try:
    health = requests.get(f"{API_BASE}/health", timeout=3).json()
    st.sidebar.success(f"✅ Backend online — LLM: `{health['llm_provider']}` | Embeddings: `{health['embedding_provider']}`")
except Exception:
    st.sidebar.error("❌ Backend offline — start FastAPI first:\n`poetry run uvicorn main:app --reload`")
    st.stop()

# ── Session state ─────────────────────────────────────────────────────────────
if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "page_count" not in st.session_state:
    st.session_state.page_count = 0
if "messages" not in st.session_state:
    st.session_state.messages = []

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_extract, tab_dataset = st.tabs(["📄 Extract", "📦 Dataset"])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — EXTRACT
# ══════════════════════════════════════════════════════════════════════════════
with tab_extract:

    # ── Upload section ────────────────────────────────────────────────────────
    st.subheader("1. Upload PDF")

    uploaded_file = st.file_uploader(
        "Drop a PDF form here",
        type=["pdf"],
        help="College applications, medical forms, government documents, etc.",
    )

    if uploaded_file and uploaded_file.name != st.session_state.filename:
        with st.spinner("Uploading and indexing PDF…"):
            resp = requests.post(
                f"{API_BASE}/api/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
                timeout=300,
            )
        if resp.ok:
            data = resp.json()
            st.session_state.doc_id = data["doc_id"]
            st.session_state.filename = data["filename"]
            st.session_state.page_count = data["page_count"]
            st.session_state.messages = []
            st.success(f"✅ Indexed **{data['filename']}** — {data['page_count']} page(s)")
        else:
            st.error(f"Upload failed: {resp.text}")

    if st.session_state.doc_id:
        st.info(f"📄 Active document: **{st.session_state.filename}** ({st.session_state.page_count} pages)")

        if st.button("🗑 Clear document", use_container_width=False):
            st.session_state.doc_id = None
            st.session_state.filename = None
            st.session_state.messages = []
            st.rerun()

    # ── Chat section ──────────────────────────────────────────────────────────
    if st.session_state.doc_id:
        st.divider()
        st.subheader("2. Extract / Query")

        # Quick prompt buttons
        st.write("**Quick prompts:**")
        cols = st.columns(3)
        quick_prompts = [
            "Extract all fields from this form",
            "Extract personal information only",
            "Extract all dates and IDs",
        ]
        for i, prompt in enumerate(quick_prompts):
            if cols[i].button(prompt, use_container_width=True):
                st.session_state._quick_prompt = prompt

        # Chat history display
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                if msg["role"] == "user":
                    st.write(msg["content"])
                else:
                    if msg.get("text"):
                        st.write(msg["text"])
                    if msg.get("extracted_json"):
                        st.success("✅ Extracted JSON (auto-saved to dataset)")
                        st.json(msg["extracted_json"])
                        # Download button per message
                        st.download_button(
                            label="⬇ Download JSON",
                            data=json.dumps(msg["extracted_json"], indent=2),
                            file_name=f"extracted_{st.session_state.filename}.json",
                            mime="application/json",
                            key=f"dl_{id(msg)}",
                        )

        # Handle quick prompt injection
        user_input = None
        if hasattr(st.session_state, "_quick_prompt"):
            user_input = st.session_state._quick_prompt
            del st.session_state._quick_prompt

        # Chat input
        typed = st.chat_input("Ask the agent to extract data, or query a specific field…")
        if typed:
            user_input = typed

        # Send message
        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})

            with st.chat_message("user"):
                st.write(user_input)

            with st.chat_message("assistant"):
                with st.spinner("Agent thinking… (this may take 15–60s)"):
                    resp = requests.post(
                        f"{API_BASE}/api/chat",
                        json={"doc_id": st.session_state.doc_id, "message": user_input},
                        timeout=120,
                    )
                if resp.ok:
                    result = resp.json()
                    msg = {
                        "role": "assistant",
                        "text": result.get("answer") if not result.get("extracted_json") else None,
                        "extracted_json": result.get("extracted_json"),
                    }
                    st.session_state.messages.append(msg)

                    if msg["text"]:
                        st.write(msg["text"])
                    if msg["extracted_json"]:
                        st.success("✅ Extracted JSON (auto-saved to dataset)")
                        st.json(msg["extracted_json"])
                        st.download_button(
                            label="⬇ Download JSON",
                            data=json.dumps(msg["extracted_json"], indent=2),
                            file_name=f"extracted_{st.session_state.filename}.json",
                            mime="application/json",
                        )
                else:
                    st.error(f"Agent error: {resp.text}")
    else:
        st.info("⬆ Upload a PDF above to get started.")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — DATASET
# ══════════════════════════════════════════════════════════════════════════════
with tab_dataset:
    st.subheader("Extracted Dataset")
    st.caption("All records persisted to disk — usable as a dataset for downstream LLMs.")

    col_refresh, col_export, _ = st.columns([1, 1, 4])

    with col_refresh:
        if st.button("↺ Refresh", use_container_width=True):
            st.rerun()

    # Fetch records
    try:
        records_resp = requests.get(f"{API_BASE}/api/records", timeout=10).json()
        records = records_resp.get("records", [])
    except Exception:
        st.error("Could not fetch records.")
        records = []

    with col_export:
        if records:
            try:
                dataset_resp = requests.get(f"{API_BASE}/api/dataset", timeout=10).json()
                dataset_json = json.dumps(dataset_resp["dataset"], indent=2)
                st.download_button(
                    label="⬇ Export all",
                    data=dataset_json,
                    file_name="rag_dataset.json",
                    mime="application/json",
                    use_container_width=True,
                )
            except Exception:
                pass

    if not records:
        st.info("No records yet. Extract data from the Extract tab first.")
    else:
        st.write(f"**{len(records)} record(s)** stored")
        st.divider()

        for record in records:
            with st.expander(
                f"📄 {record['filename']}  —  {record['extracted_at'][:19].replace('T', ' ')}",
                expanded=False,
            ):
                col_data, col_actions = st.columns([5, 1])

                with col_data:
                    st.json(record["data"])

                with col_actions:
                    st.download_button(
                        label="⬇ JSON",
                        data=json.dumps(record["data"], indent=2),
                        file_name=f"{record['record_id'][:8]}.json",
                        mime="application/json",
                        key=f"dl_{record['record_id']}",
                        use_container_width=True,
                    )
                    if st.button("🗑 Delete", key=f"del_{record['record_id']}", use_container_width=True):
                        requests.delete(f"{API_BASE}/api/records/{record['record_id']}", timeout=10)
                        st.rerun()

                st.caption(f"record_id: `{record['record_id']}` | doc_id: `{record['doc_id']}`")
