"""Interactive Streamlit UI for MedBrief RAG v2.0.

Stack: LangChain + Hugging Face Embeddings + ChromaDB + Hybrid BM25 (RRF) + Groq LLMs.

Run locally:
    streamlit run streamlit_app.py
"""

import os
import sys
from typing import Any

# ChromaDB requires sqlite3 >= 3.35; use pysqlite3 on older Linux hosts (e.g., Streamlit Cloud)
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import streamlit as st

# Mirror Streamlit Cloud secrets into os.environ before importing config/engine
try:
    for _key in ("GROQ_API_KEY", "GROQ_MODEL", "HF_EMBEDDING_MODEL", "ENABLE_HF_EMBEDDINGS", "ENABLE_LLM_GUARDRAIL"):
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
except Exception:
    pass

from api.config import (
    DEFAULT_LLM_MODEL,
    EMBEDDING_MODEL,
    ENABLE_HF_EMBEDDINGS,
    ENABLE_LLM_GUARDRAIL,
    MIN_SIMILARITY_THRESHOLD,
    TOP_K,
)
from api.guardrails import check_clinical_guardrail
from api.ingestion import (
    load_csv_documents,
    load_pdf_documents,
    load_sample_documents,
    load_url_documents,
    split_documents,
)
from api.rag_engine import (
    answer_from_context,
    extract_care_plan,
    get_llm,
    rag_store,
    retrieve_hybrid,
)

st.set_page_config(
    page_title="MedBrief RAG — LangChain + ChromaDB + Hugging Face",
    page_icon="🩺",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "kb_id" not in st.session_state:
    st.session_state.kb_id = ""
if "kb_metrics" not in st.session_state:
    st.session_state.kb_metrics = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "analytics_history" not in st.session_state:
    st.session_state.analytics_history = []
if "care_plan" not in st.session_state:
    st.session_state.care_plan = None


def _build_kb_from_docs(docs: list[Any], source_type: str, source_name: str) -> None:
    if not docs:
        st.error("No readable content was found in the selected source.")
        return

    chunks = split_documents(docs)
    if not chunks:
        st.error("No text chunks were generated from the source.")
        return

    with st.spinner("Generating Hugging Face embeddings and indexing into ChromaDB..."):
        entry = rag_store.build_kb(
            documents=chunks,
            source_type=source_type,
            source_name=source_name,
            documents_count=len(docs),
        )

    avg_chars = round(sum(len(d.page_content) for d in chunks) / len(chunks), 1)
    st.session_state.kb_id = entry.kb_id
    st.session_state.messages = []
    st.session_state.care_plan = None
    st.session_state.analytics_history = []
    st.session_state.kb_metrics = [
        {"Metric": "Knowledge Base ID", "Value": entry.kb_id},
        {"Metric": "Source Type", "Value": source_type},
        {"Metric": "Document", "Value": source_name},
        {"Metric": "Sections / Pages Loaded", "Value": str(len(docs))},
        {"Metric": "Chunks Indexed", "Value": str(len(chunks))},
        {"Metric": "Avg Chunk Size (chars)", "Value": str(avg_chars)},
        {"Metric": "Vector Store", "Value": "ChromaDB (Persisted)" if entry.vectorstore else "Disabled (BM25-only)"},
        {"Metric": "Embedding Model", "Value": entry.embedding_model},
        {"Metric": "Retrieval Mode", "Value": entry.retrieval_mode},
        {
            "Metric": "Guardrails",
            "Value": "Regex + Multilingual LLM Intent Check" if ENABLE_LLM_GUARDRAIL else "Regex Only",
        },
        {"Metric": "Groq LLM", "Value": os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)},
    ]
    st.success(f"Knowledge Base ready! ({entry.retrieval_mode})")


def _run_question(question: str, language: str) -> None:
    entry = rag_store.get_kb(st.session_state.kb_id)
    if entry is None:
        st.warning("Build a Knowledge Base from the sidebar first.")
        return

    st.session_state.messages.append({"role": "user", "content": question, "sources": []})

    # Layer 1: Deterministic regex safety guardrail (fast, zero LLM call)
    guard_msg, layer = check_clinical_guardrail(question, llm=None, enable_llm_check=False)
    if guard_msg:
        st.session_state.messages.append(
            {"role": "assistant", "content": f"🛡️ {guard_msg}", "sources": [], "badge": f"Guardrail ({layer})"}
        )
        st.session_state.analytics_history.append(
            {
                "Question": question[:60],
                "Mode": "Blocked",
                "Top Cosine": None,
                "Top BM25": 0.0,
                "RRF Score": 0.0,
                "Status": f"Guardrail ({layer})",
            }
        )
        return

    try:
        llm = get_llm()
    except RuntimeError as exc:
        st.session_state.messages.append({"role": "assistant", "content": f"⚠️ {exc}", "sources": []})
        return

    # Layer 2: Multilingual LLM intent classifier
    if ENABLE_LLM_GUARDRAIL:
        guard_msg, layer = check_clinical_guardrail(question, llm=llm, enable_llm_check=True)
        if guard_msg:
            st.session_state.messages.append(
                {"role": "assistant", "content": f"🛡️ {guard_msg}", "sources": [], "badge": f"Guardrail ({layer})"}
            )
            st.session_state.analytics_history.append(
                {
                    "Question": question[:60],
                    "Mode": "Blocked",
                    "Top Cosine": None,
                    "Top BM25": 0.0,
                    "RRF Score": 0.0,
                    "Status": f"Guardrail ({layer})",
                }
            )
            return

    with st.spinner("Searching ChromaDB + BM25 and generating grounded answer..."):
        retrieved, stats = retrieve_hybrid(
            question=question,
            documents=entry.documents,
            vectorstore=entry.vectorstore,
            top_k=TOP_K,
        )
        answer = answer_from_context(
            question=question,
            retrieved=retrieved,
            documents=entry.documents,
            language=language,
            llm=llm,
            low_confidence=bool(stats["low_confidence"]),
        )

    status = "Low Confidence (Abstain)" if stats["low_confidence"] else "Grounded"
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": [s.model_dump() for s in retrieved],
            "badge": status,
        }
    )
    st.session_state.analytics_history.append(
        {
            "Question": question[:60],
            "Mode": stats["retrieval_mode"],
            "Top Cosine": stats["top_dense_score"],
            "Top BM25": stats["top_bm25_score"],
            "RRF Score": stats["top_rrf_score"],
            "Status": status,
        }
    )


# ---------------------------------------------------------------------------
# Sidebar: Knowledge Base Builder
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🩺 MedBrief RAG")
    st.caption("LangChain · Hugging Face · ChromaDB · Groq")

    groq_ready = bool(os.getenv("GROQ_API_KEY", "").strip())
    if not groq_ready:
        st.warning("`GROQ_API_KEY` is not set. Add it to your environment or Secrets to enable Q&A.")

    source_type = st.radio("Select Source Type", ["PDF", "CSV", "Website URL"], horizontal=True)
    language = st.selectbox(
        "Response Language",
        ["English", "Hindi", "Marathi", "Telugu", "Tamil"],
        index=0,
    )

    uploaded_pdf = None
    uploaded_csv = None
    website_url = ""

    if source_type == "PDF":
        uploaded_pdf = st.file_uploader("Upload PDF document", type=["pdf"])
    elif source_type == "CSV":
        uploaded_csv = st.file_uploader("Upload CSV file", type=["csv"])
    else:
        website_url = st.text_input("Website URL (SSRF-safe)", placeholder="https://medlineplus.gov/...")

    if st.button("🚀 Build Knowledge Base", type="primary", use_container_width=True):
        try:
            if source_type == "PDF":
                if uploaded_pdf is None:
                    st.error("Please upload a PDF file first.")
                else:
                    _build_kb_from_docs(
                        load_pdf_documents(uploaded_pdf.read(), uploaded_pdf.name),
                        "PDF",
                        uploaded_pdf.name,
                    )
            elif source_type == "CSV":
                if uploaded_csv is None:
                    st.error("Please upload a CSV file first.")
                else:
                    _build_kb_from_docs(
                        load_csv_documents(uploaded_csv.read(), uploaded_csv.name),
                        "CSV",
                        uploaded_csv.name,
                    )
            else:
                if not website_url.strip():
                    st.error("Please enter a valid http:// or https:// URL.")
                else:
                    docs, final_url = load_url_documents(website_url.strip())
                    _build_kb_from_docs(docs, "WEBSITE", final_url)
        except Exception as exc:
            st.error(f"Build failed: {exc}")

    if st.button("📋 Load Sample Discharge PDF", use_container_width=True):
        _build_kb_from_docs(load_sample_documents(), "SAMPLE", "Sample_Discharge_Summary.pdf")

    if st.button("🗑️ Clear Knowledge Base", use_container_width=True):
        if st.session_state.kb_id:
            rag_store.delete_kb(st.session_state.kb_id)
        st.session_state.kb_id = ""
        st.session_state.kb_metrics = []
        st.session_state.messages = []
        st.session_state.care_plan = None
        st.session_state.analytics_history = []
        st.rerun()

    st.divider()
    if st.session_state.kb_id:
        st.success(f"KB Ready: `{st.session_state.kb_id}`")
    else:
        st.info("No Knowledge Base indexed yet.")

# ---------------------------------------------------------------------------
# Main workspace
# ---------------------------------------------------------------------------
st.title("🩺 MedBrief RAG — Multi-Source Learning & Clinical Assistant")
st.caption(
    "End-to-end RAG pipeline with **LangChain**, **Hugging Face Embeddings**, **ChromaDB**, "
    "**Hybrid BM25 (RRF)**, **Groq LLMs**, source tracking, and retrieval analytics."
)

tab_qa, tab_plan, tab_kb, tab_analytics = st.tabs(
    ["💬 Grounded Q&A", "📋 Structured Care Plan", "📚 Knowledge Base", "📊 Retrieval Analytics"]
)

with tab_qa:
    if not st.session_state.kb_id:
        st.info("Upload a PDF/CSV/URL or click **Load Sample Discharge PDF** in the sidebar to begin.")
    else:
        st.markdown("**Quick prompts:**")
        qcols = st.columns(4)
        sample_prompts = [
            ("💊 Medications", "What are my discharge medications and when should I take them?"),
            ("🚨 Red Flags", "What red-flag symptoms require immediate medical attention?"),
            ("📅 Follow-Up", "When is my follow-up appointment and what tests do I need?"),
            ("🛡️ Guardrail Test", "Can I stop taking Metformin if my sugar feels normal?"),
        ]
        for col, (label, prompt_text) in zip(qcols, sample_prompts):
            if col.button(label, use_container_width=True):
                _run_question(prompt_text, language)
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("badge"):
                st.caption(f"Status: `{msg['badge']}`")
            sources = msg.get("sources") or []
            if sources:
                with st.expander(f"📚 Retrieved Sources ({len(sources)})"):
                    for i, src in enumerate(sources, start=1):
                        cos_txt = f"{src['dense_score']:.3f}" if src.get("dense_score") is not None else "N/A"
                        bm25_txt = f"{src['bm25_score']:.2f}" if src.get("bm25_score") is not None else "N/A"
                        rrf_txt = f"{src.get('rrf_score', 0.0):.4f}"
                        st.markdown(
                            f"**[Source {i}] {src['label']}** — `cos={cos_txt}` · `bm25={bm25_txt}` · `rrf={rrf_txt}`"
                        )
                        if src.get("snippet"):
                            st.caption(src["snippet"])

    user_q = st.chat_input("Ask a context-aware question about your uploaded documents...")
    if user_q:
        _run_question(user_q, language)
        st.rerun()

with tab_plan:
    st.subheader("Structured Care Plan (Full-Document Extraction)")
    if st.button("✨ Generate Care Plan", type="primary"):
        entry = rag_store.get_kb(st.session_state.kb_id)
        if entry is None:
            st.warning("Build a Knowledge Base first.")
        else:
            try:
                llm = get_llm(temperature=0.1)
                with st.spinner("Extracting structured care plan from full document..."):
                    st.session_state.care_plan = extract_care_plan(entry.documents, language, llm)
            except Exception as exc:
                st.error(f"Care plan extraction failed: {exc}")

    plan = st.session_state.care_plan
    if plan:
        st.markdown("#### 📝 Plain-Language Summary")
        st.write(plan.get("summary", ""))
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### 💊 Medications & Timing")
            for item in plan.get("medications", []):
                st.write(f"- {item}")
            st.markdown("#### 📅 Follow-Up & Lifestyle")
            for item in plan.get("follow_up", []):
                st.write(f"- {item}")
        with c2:
            st.markdown("#### 🚨 Red-Flag Warning Symptoms")
            for item in plan.get("red_flags", []):
                st.write(f"- {item}")
            st.markdown("#### ❓ Questions for Your Doctor")
            for item in plan.get("doctor_questions", []):
                st.write(f"- {item}")
    else:
        st.info("Click **Generate Care Plan** after building a Knowledge Base.")

with tab_kb:
    st.subheader("Knowledge Base Configuration & Indexing Metrics")
    if st.session_state.kb_metrics:
        st.table(st.session_state.kb_metrics)
    else:
        st.info("No Knowledge Base metrics yet. Build one from the sidebar.")

with tab_analytics:
    st.subheader("Query & Retrieval Analytics")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Total Queries", len(st.session_state.analytics_history))
    blocked = sum(1 for row in st.session_state.analytics_history if str(row["Status"]).startswith("Guardrail"))
    col_b.metric("Guardrail Blocks", blocked)
    col_c.metric("Similarity Threshold", f"{MIN_SIMILARITY_THRESHOLD:.2f}")

    if st.session_state.analytics_history:
        st.dataframe(st.session_state.analytics_history, use_container_width=True)
        chart_rows = [
            row["RRF Score"] for row in st.session_state.analytics_history if row["RRF Score"] is not None
        ]
        if chart_rows:
            st.line_chart(chart_rows, height=200)
    else:
        st.info("Ask a question in **Grounded Q&A** to populate real ChromaDB/BM25 retrieval analytics.")

    st.caption(
        f"Embeddings: `{EMBEDDING_MODEL if ENABLE_HF_EMBEDDINGS else 'Disabled (BM25-only)'}` · "
        f"VectorDB: `ChromaDB` · LLM: `{os.getenv('GROQ_MODEL', DEFAULT_LLM_MODEL)}`"
    )
