import io
import ipaddress
import os
import socket
import sys
import tempfile
import uuid
from urllib.parse import urlparse

# ChromaDB requires sqlite3 >= 3.35; use pysqlite3 on older Linux hosts (e.g., Streamlit Cloud)
try:
    __import__("pysqlite3")
    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import pandas as pd
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

APP_TITLE = "Intelligent Student Learning Assistant"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"


def get_secret(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value:
        return value
    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default
    return value or default


def validate_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return False
        hostname = parsed.hostname.lower()
        if hostname in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or hostname.endswith(".local"):
            return False
        try:
            ip = ipaddress.ip_address(hostname)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
        except ValueError:
            try:
                infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
                for info in infos:
                    ip = ipaddress.ip_address(info[4][0])
                    if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                        return False
            except socket.gaierror:
                return False
        return True
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def load_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def _cleanup_vector_db():
    if st.session_state.get("vector_db") is not None:
        try:
            st.session_state.vector_db.delete_collection()
        except Exception:
            pass


def reset_state():
    _cleanup_vector_db()
    st.session_state.retriever = None
    st.session_state.vector_db = None
    st.session_state.documents = []
    st.session_state.chunks = []
    st.session_state.source_type = "Not Loaded"
    st.session_state.source_name = ""
    st.session_state.metrics = pd.DataFrame()
    st.session_state.answer = ""
    st.session_state.analytics = pd.DataFrame()
    st.session_state.chat_history = []


def init_state():
    defaults = {
        "retriever": None,
        "vector_db": None,
        "documents": [],
        "chunks": [],
        "source_type": "Not Loaded",
        "source_name": "",
        "metrics": pd.DataFrame(),
        "answer": "",
        "analytics": pd.DataFrame(),
        "chat_history": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_source(source_type, pdf_file, csv_file, website_url):
    documents = []
    source_name = ""

    if source_type == "PDF":
        if pdf_file is None:
            raise ValueError("Please upload a PDF file.")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_file.getvalue())
            pdf_path = tmp.name
        try:
            documents = PyPDFLoader(pdf_path).load()
        finally:
            try:
                os.remove(pdf_path)
            except OSError:
                pass
        source_name = pdf_file.name

    elif source_type == "CSV":
        if csv_file is None:
            raise ValueError("Please upload a CSV file.")
        df = pd.read_csv(io.BytesIO(csv_file.getvalue()))
        if df.empty:
            raise ValueError("The CSV file is empty.")
        documents = [
            Document(
                page_content=" | ".join(f"{col}: {row[col]}" for col in df.columns),
                metadata={"source": csv_file.name, "row": i + 1},
            )
            for i, (_, row) in enumerate(df.iterrows())
        ]
        source_name = csv_file.name

    elif source_type == "WEBSITE":
        if not website_url or not validate_url(website_url):
            raise ValueError("Enter a valid website URL beginning with http:// or https://.")
        documents = WebBaseLoader(website_url.strip()).load()
        for doc in documents:
            doc.metadata["source"] = website_url.strip()
        source_name = website_url.strip()

    else:
        raise ValueError("Select a supported knowledge source.")

    documents = [doc for doc in documents if doc.page_content and doc.page_content.strip()]
    if not documents:
        raise ValueError("No readable content was found in the selected source.")

    return documents, source_name


def build_knowledge_base(source_type, pdf_file, csv_file, website_url):
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        return False, "GROQ_API_KEY is not configured. Add it to Streamlit Secrets."

    try:
        documents, source_name = load_source(source_type, pdf_file, csv_file, website_url)
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(documents)
        if not chunks:
            raise ValueError("No text chunks were generated.")

        _cleanup_vector_db()
        embeddings = load_embeddings()
        collection_name = f"kb_{uuid.uuid4().hex[:8]}"
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=collection_name,
            collection_metadata={"hnsw:space": "cosine"},
        )
        retriever = vector_db.as_retriever(search_kwargs={"k": 4})

        lengths = [len(doc.page_content) for doc in documents]
        metrics = pd.DataFrame(
            {
                "Metric": [
                    "Source Type",
                    "Source",
                    "Documents Loaded",
                    "Chunks Generated",
                    "Average Characters",
                    "Embedding Model",
                    "Vector Database",
                    "LLM",
                ],
                "Value": [
                    source_type,
                    source_name,
                    len(documents),
                    len(chunks),
                    round(sum(lengths) / len(lengths), 2),
                    EMBEDDING_MODEL,
                    "ChromaDB",
                    get_secret("GROQ_MODEL", DEFAULT_LLM_MODEL),
                ],
            }
        )

        st.session_state.retriever = retriever
        st.session_state.vector_db = vector_db
        st.session_state.documents = documents
        st.session_state.chunks = chunks
        st.session_state.source_type = source_type
        st.session_state.source_name = source_name
        st.session_state.metrics = metrics
        st.session_state.answer = ""
        st.session_state.analytics = pd.DataFrame()
        st.session_state.chat_history = []
        return True, "Knowledge Base built successfully. You can now ask questions."
    except Exception as exc:
        st.session_state.retriever = None
        return False, f"Build failed: {type(exc).__name__}: {exc}"


def source_label(doc):
    source = doc.metadata.get("source", "Unknown")
    page = doc.metadata.get("page")
    row = doc.metadata.get("row")
    if page is not None:
        return f"{source} | Page {int(page) + 1}"
    if row is not None:
        return f"{source} | Row {row}"
    return str(source)


def answer_question(question):
    if st.session_state.retriever is None:
        return False, "Build the Knowledge Base first."
    if not question or not question.strip():
        return False, "Enter a question."

    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        return False, "GROQ_API_KEY is not configured in Streamlit Secrets."

    try:
        scored_hits = []
        if st.session_state.vector_db is not None:
            scored_hits = st.session_state.vector_db.similarity_search_with_score(question.strip(), k=4)
            retrieved_docs = [doc for doc, _ in scored_hits]
            similarities = [round(max(0.0, min(1.0, 1.0 - float(dist))) * 100, 1) for _, dist in scored_hits]
        else:
            retrieved_docs = st.session_state.retriever.invoke(question.strip())
            similarities = []

        if not retrieved_docs:
            answer = "I could not find the answer in the provided knowledge source."
            st.session_state.answer = answer
            return True, answer

        context = "\n\n".join(doc.page_content for doc in retrieved_docs)
        prompt = f"""You are an Intelligent Student Learning Assistant.

Answer ONLY using the provided context. Do not invent facts. If the answer is not present in the context, say exactly: "I could not find the answer in the provided knowledge source."

Context:
{context}

Question:
{question.strip()}

Answer:"""

        model = get_secret("GROQ_MODEL", DEFAULT_LLM_MODEL)
        llm = ChatGroq(api_key=api_key, model=model, temperature=0.3)
        response = llm.invoke(prompt)
        answer = response.content if hasattr(response, "content") else str(response)

        unique_sources = list(dict.fromkeys(source_label(doc) for doc in retrieved_docs))
        top_similarity = f"{max(similarities):.1f}%" if similarities else "N/A"
        avg_similarity = f"{(sum(similarities) / len(similarities)):.1f}%" if similarities else "N/A"
        analytics = pd.DataFrame(
            {
                "Metric": [
                    "Source Type",
                    "Documents Loaded",
                    "Chunks Generated",
                    "Sources Retrieved",
                    "Top Similarity Score (ChromaDB)",
                    "Average Similarity Score",
                    "Embedding Model",
                    "Vector Database",
                    "LLM",
                ],
                "Value": [
                    st.session_state.source_type,
                    len(st.session_state.documents),
                    len(st.session_state.chunks),
                    len(unique_sources),
                    top_similarity,
                    avg_similarity,
                    EMBEDDING_MODEL,
                    "ChromaDB",
                    model,
                ],
            }
        )

        st.session_state.answer = answer
        st.session_state.analytics = analytics
        st.session_state.chat_history.append(
            {"question": question.strip(), "answer": answer, "sources": unique_sources}
        )
        return True, answer
    except Exception as exc:
        return False, f"Question answering failed: {type(exc).__name__}: {exc}"


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🎓", layout="wide")
    init_state()

    st.title("🎓 Intelligent Student Learning Assistant")
    st.caption("Multi-Source Retrieval-Augmented Generation (RAG) Chatbot")
    st.markdown(
        "Build a searchable knowledge base from **PDF documents, CSV datasets, or website URLs**, "
        "then ask grounded questions with source references."
    )

    with st.sidebar:
        st.header("📚 Knowledge Base")
        source_type = st.radio("Knowledge Source", ["PDF", "CSV", "WEBSITE"], index=0)

        pdf_file = None
        csv_file = None
        website_url = ""

        if source_type == "PDF":
            pdf_file = st.file_uploader("Upload PDF", type=["pdf"])
        elif source_type == "CSV":
            csv_file = st.file_uploader("Upload CSV", type=["csv"])
        else:
            website_url = st.text_input("Website URL", placeholder="https://example.com")

        build = st.button("🚀 Build Knowledge Base", type="primary", use_container_width=True)
        clear = st.button("🗑️ Clear Knowledge Base", use_container_width=True)

        if build:
            with st.spinner("Loading, chunking, embedding, and indexing source..."):
                ok, message = build_knowledge_base(source_type, pdf_file, csv_file, website_url)
            if ok:
                st.success(message)
            else:
                st.error(message)

        if clear:
            reset_state()
            st.success("Knowledge Base cleared.")
            st.rerun()

        st.divider()
        st.subheader("System Status")
        if st.session_state.retriever is not None:
            st.success("Retriever Ready")
            st.write(f"**Source:** {st.session_state.source_type}")
            st.write(f"**Chunks:** {len(st.session_state.chunks)}")
        else:
            st.info("Build a Knowledge Base to begin.")

    tab_assistant, tab_kb, tab_analytics = st.tabs(["🤖 AI Assistant", "📚 Knowledge Base", "📊 Analytics"])

    with tab_assistant:
        st.subheader("Ask a Question")
        if st.session_state.retriever is None:
            st.info("Build a Knowledge Base from the sidebar first.")

        for item in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(item["question"])
            with st.chat_message("assistant"):
                st.write(item["answer"])
                if item["sources"]:
                    with st.expander("📚 Sources"):
                        for source in item["sources"]:
                            st.write(f"- {source}")

        question = st.chat_input("Ask something from your knowledge source...")
        if question:
            with st.spinner("Retrieving relevant context and generating answer..."):
                ok, message = answer_question(question)
            if not ok:
                st.error(message)
            else:
                st.rerun()

        if st.session_state.answer and not st.session_state.chat_history:
            st.markdown("### Latest Answer")
            st.write(st.session_state.answer)

    with tab_kb:
        st.subheader("Knowledge Base Metrics")
        if st.session_state.metrics.empty:
            st.info("No knowledge base has been built yet.")
        else:
            st.dataframe(st.session_state.metrics, use_container_width=True, hide_index=True)

    with tab_analytics:
        st.subheader("RAG Analytics")
        if st.session_state.analytics.empty:
            st.info("Ask a question to populate retrieval analytics.")
        else:
            st.dataframe(st.session_state.analytics, use_container_width=True, hide_index=True)
            st.caption(
                "Similarity scores are computed directly from ChromaDB cosine distance on the retrieved chunks."
            )

    st.divider()
    st.caption("LangChain · ChromaDB · HuggingFace Embeddings · Groq · Streamlit")


if __name__ == "__main__":
    main()
