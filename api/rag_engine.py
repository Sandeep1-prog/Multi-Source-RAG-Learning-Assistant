import json
import logging
import math
import os
import re
import shutil
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from api.config import (
    CANDIDATE_K,
    DEFAULT_LLM_MODEL,
    EMBEDDING_MODEL,
    ENABLE_HF_EMBEDDINGS,
    LLM_TEMPERATURE,
    MAX_CARE_PLAN_CHARS,
    MIN_SIMILARITY_THRESHOLD,
    NOT_FOUND_MESSAGE,
    RRF_K,
    TOP_K,
    VECTORSTORE_DIR,
)
from api.ingestion import format_source_label
from api.schemas import CarePlanSchema, ChunkItem, RetrievedSource

logger = logging.getLogger(__name__)

# Lazy-loaded singleton for Hugging Face embeddings
_embeddings_instance: Any | None = None
_embeddings_attempted: bool = False


def get_embeddings() -> Any | None:
    """Lazy-load HuggingFaceEmbeddings so imports remain fast and tests stay lightweight."""
    global _embeddings_instance, _embeddings_attempted
    if _embeddings_attempted:
        return _embeddings_instance
    _embeddings_attempted = True

    if not ENABLE_HF_EMBEDDINGS:
        logger.info("Hugging Face embeddings disabled via ENABLE_HF_EMBEDDINGS=false.")
        return None

    try:
        from langchain_huggingface import HuggingFaceEmbeddings

        logger.info("Loading Hugging Face embedding model: %s", EMBEDDING_MODEL)
        _embeddings_instance = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": os.getenv("EMBEDDING_DEVICE", "cpu")},
            encode_kwargs={"normalize_embeddings": True},
        )
        return _embeddings_instance
    except Exception as exc:
        logger.warning("Falling back to BM25-only mode; could not load HF embeddings: %s", exc)
        return None


def get_llm(temperature: float | None = None, model_name: str | None = None) -> Any:
    """Create a ChatGroq LangChain LLM instance."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured on the server.")

    from langchain_groq import ChatGroq

    model = model_name or os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)
    return ChatGroq(
        api_key=api_key,
        model=model,
        temperature=LLM_TEMPERATURE if temperature is None else temperature,
    )


def unicode_tokenize(text: str) -> list[str]:
    """Unicode-aware tokenizer that preserves non-Latin scripts (Hindi, Marathi, Telugu, Tamil, etc.)."""
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def bm25_search(query: str, documents: list[Document], k: int = CANDIDATE_K) -> list[tuple[Document, float]]:
    """Pure-Python Unicode-aware BM25 ranking."""
    if not documents:
        return []
    query_tokens = unicode_tokenize(query)
    if not query_tokens:
        return []

    doc_tokens_list = [unicode_tokenize(doc.page_content) for doc in documents]
    num_docs = len(doc_tokens_list)
    avg_dl = sum(len(t) for t in doc_tokens_list) / max(num_docs, 1)

    df: Counter[str] = Counter()
    for tokens in doc_tokens_list:
        df.update(set(tokens))

    k1 = 1.5
    b = 0.75
    scored: list[tuple[float, int]] = []

    for idx, tokens in enumerate(doc_tokens_list):
        if not tokens:
            continue
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (num_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / max(avg_dl, 1.0)))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        if score > 0.0:
            scored.append((score, idx))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [(documents[idx], round(score, 4)) for score, idx in scored[:k]]


def _distance_to_cosine(distance: float) -> float:
    """Convert Chroma cosine/L2 distance on normalized vectors into similarity in [0, 1]."""
    # With Chroma cosine space distance = 1 - cosine; for unit-normalized L2 sq dist = 2*(1-cos).
    # Clamp cleanly into [0, 1].
    sim = 1.0 - max(0.0, float(distance))
    return round(max(0.0, min(1.0, sim)), 4)


def reciprocal_rank_fusion(
    dense_hits: list[tuple[Document, float]],
    bm25_hits: list[tuple[Document, float]],
    top_k: int = TOP_K,
    rrf_k: int = RRF_K,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> list[RetrievedSource]:
    """Fuse dense FAISS vector hits and sparse BM25 hits using Reciprocal Rank Fusion (RRF)."""
    combined: dict[str, dict[str, Any]] = {}

    def _doc_key(doc: Document) -> str:
        cid = doc.metadata.get("chunk_id")
        if cid:
            return str(cid)
        return f"{doc.metadata.get('source', '')}:{hash(doc.page_content)}"

    for rank, (doc, score) in enumerate(dense_hits, start=1):
        key = _doc_key(doc)
        entry = combined.setdefault(
            key,
            {
                "doc": doc,
                "dense_score": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["dense_score"] = round(float(score), 4)
        entry["rrf_score"] += dense_weight * (1.0 / (rrf_k + rank))

    for rank, (doc, score) in enumerate(bm25_hits, start=1):
        key = _doc_key(doc)
        entry = combined.setdefault(
            key,
            {
                "doc": doc,
                "dense_score": None,
                "bm25_score": None,
                "rrf_score": 0.0,
            },
        )
        entry["bm25_score"] = round(float(score), 4)
        entry["rrf_score"] += bm25_weight * (1.0 / (rrf_k + rank))

    ranked = sorted(combined.values(), key=lambda item: item["rrf_score"], reverse=True)[:top_k]

    results: list[RetrievedSource] = []
    for item in ranked:
        doc: Document = item["doc"]
        snippet = doc.page_content.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:217].rstrip() + "..."
        results.append(
            RetrievedSource(
                label=format_source_label(doc.metadata),
                chunk_id=str(doc.metadata.get("chunk_id", "")),
                snippet=snippet,
                dense_score=item["dense_score"],
                bm25_score=item["bm25_score"],
                rrf_score=round(item["rrf_score"], 5),
                metadata=dict(doc.metadata),
            )
        )
    return results


@dataclass
class KnowledgeBaseEntry:
    kb_id: str
    source_type: str
    source_name: str
    documents_count: int
    documents: list[Document]
    vectorstore: Any | None = None
    retrieval_mode: str = "BM25-only (fallback)"
    embedding_model: str = "None"
    persisted_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class HybridRAGStore:
    """In-memory + ChromaDB-persisted manager for LangChain + Hugging Face + BM25 knowledge bases."""

    def __init__(self, base_dir: Path = VECTORSTORE_DIR) -> None:
        self.base_dir = base_dir
        self._entries: dict[str, KnowledgeBaseEntry] = {}

    def _kb_path(self, kb_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", kb_id)
        return self.base_dir / safe_id

    def build_kb(
        self,
        documents: list[Document],
        source_type: str,
        source_name: str,
        documents_count: int,
    ) -> KnowledgeBaseEntry:
        kb_id = uuid.uuid4().hex[:12]
        collection_name = f"kb_{kb_id}"
        embeddings = get_embeddings()
        vectorstore = None
        retrieval_mode = "BM25-only (embeddings unavailable)"
        embedding_model = "None"
        persisted_path: str | None = None

        if embeddings is not None and documents:
            try:
                from langchain_chroma import Chroma

                kb_dir = self._kb_path(kb_id)
                kb_dir.mkdir(parents=True, exist_ok=True)
                vectorstore = Chroma.from_documents(
                    documents=documents,
                    embedding=embeddings,
                    collection_name=collection_name,
                    persist_directory=str(kb_dir),
                    collection_metadata={"hnsw:space": "cosine"},
                )
                retrieval_mode = "Hybrid: ChromaDB + BM25 (RRF)"
                embedding_model = EMBEDDING_MODEL

                docs_payload = [
                    {"page_content": d.page_content, "metadata": d.metadata} for d in documents
                ]
                (kb_dir / "docs.json").write_text(
                    json.dumps(docs_payload, ensure_ascii=False),
                    encoding="utf-8",
                )
                persisted_path = str(kb_dir)
            except Exception as exc:
                logger.warning("ChromaDB build/persist failed; falling back to BM25-only: %s", exc)
                vectorstore = None

        entry = KnowledgeBaseEntry(
            kb_id=kb_id,
            source_type=source_type,
            source_name=source_name,
            documents_count=documents_count,
            documents=documents,
            vectorstore=vectorstore,
            retrieval_mode=retrieval_mode,
            embedding_model=embedding_model,
            persisted_path=persisted_path,
        )
        self._entries[kb_id] = entry
        return entry

    def get_kb(self, kb_id: str) -> KnowledgeBaseEntry | None:
        if not kb_id:
            return None
        if kb_id in self._entries:
            return self._entries[kb_id]

        # Attempt to reload persisted ChromaDB collection from disk
        kb_dir = self._kb_path(kb_id)
        docs_file = kb_dir / "docs.json"
        if docs_file.exists():
            try:
                raw_docs = json.loads(docs_file.read_text(encoding="utf-8"))
                documents = [
                    Document(page_content=d["page_content"], metadata=d.get("metadata", {}))
                    for d in raw_docs
                ]
                embeddings = get_embeddings()
                vectorstore = None
                mode = "BM25-only (reloaded)"
                emb_model = "None"
                if embeddings is not None and (kb_dir / "chroma.sqlite3").exists():
                    from langchain_chroma import Chroma

                    vectorstore = Chroma(
                        collection_name=f"kb_{re.sub(r'[^a-zA-Z0-9_-]', '', kb_id)}",
                        embedding_function=embeddings,
                        persist_directory=str(kb_dir),
                    )
                    mode = "Hybrid: ChromaDB + BM25 (RRF)"
                    emb_model = EMBEDDING_MODEL
                src_name = documents[0].metadata.get("source", "Document") if documents else "Document"
                entry = KnowledgeBaseEntry(
                    kb_id=kb_id,
                    source_type="RESTORED",
                    source_name=str(src_name),
                    documents_count=len(documents),
                    documents=documents,
                    vectorstore=vectorstore,
                    retrieval_mode=mode,
                    embedding_model=emb_model,
                    persisted_path=str(kb_dir),
                )
                self._entries[kb_id] = entry
                return entry
            except Exception as exc:
                logger.warning("Failed to reload persisted ChromaDB KB %s: %s", kb_id, exc)
        return None

    def delete_kb(self, kb_id: str) -> bool:
        removed = self._entries.pop(kb_id, None) is not None
        kb_dir = self._kb_path(kb_id)
        if kb_dir.exists():
            shutil.rmtree(kb_dir, ignore_errors=True)
            removed = True
        return removed


def retrieve_hybrid(
    question: str,
    documents: list[Document],
    vectorstore: Any | None = None,
    top_k: int = TOP_K,
    candidate_k: int = CANDIDATE_K,
) -> tuple[list[RetrievedSource], dict[str, Any]]:
    """Run hybrid FAISS + BM25 retrieval fused with RRF and compute real confidence metrics."""
    bm25_hits = bm25_search(question, documents, k=candidate_k)
    dense_hits: list[tuple[Document, float]] = []

    if vectorstore is not None:
        try:
            raw_hits = vectorstore.similarity_search_with_score(question, k=min(candidate_k, len(documents)))
            dense_hits = [(doc, _distance_to_cosine(float(dist))) for doc, dist in raw_hits]
        except Exception as exc:
            logger.warning("ChromaDB similarity search failed; using BM25 results only: %s", exc)

    if dense_hits:
        fused = reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=top_k)
        top_dense = max((s for _, s in dense_hits), default=0.0)
        top_bm25 = max((s for _, s in bm25_hits), default=0.0)
        low_confidence = top_dense < MIN_SIMILARITY_THRESHOLD and top_bm25 == 0.0
        mode = "Hybrid: ChromaDB + BM25 (RRF)"
    else:
        fused = reciprocal_rank_fusion([], bm25_hits, top_k=top_k, dense_weight=0.0, bm25_weight=1.0)
        top_dense = None
        top_bm25 = max((s for _, s in bm25_hits), default=0.0)
        low_confidence = len(bm25_hits) == 0
        mode = "BM25-only (fallback)"

    stats = {
        "retrieval_mode": mode,
        "dense_candidates": len(dense_hits),
        "bm25_candidates": len(bm25_hits),
        "top_dense_score": top_dense,
        "top_bm25_score": top_bm25,
        "top_rrf_score": fused[0].rrf_score if fused else 0.0,
        "low_confidence": low_confidence,
    }
    return fused, stats


def chunks_to_documents(chunks: list[ChunkItem]) -> list[Document]:
    docs: list[Document] = []
    for idx, c in enumerate(chunks, start=1):
        docs.append(
            Document(
                page_content=c.text,
                metadata={
                    "source": c.source,
                    "page": c.page,
                    "row": c.row,
                    "chunk_id": c.chunk_id or f"c{idx}",
                },
            )
        )
    return docs


def answer_from_context(
    question: str,
    retrieved: list[RetrievedSource],
    documents: list[Document],
    language: str,
    llm: Any,
    low_confidence: bool = False,
) -> str:
    """Generate a strictly grounded patient-friendly answer from retrieved context."""
    if not retrieved or low_confidence:
        return NOT_FOUND_MESSAGE

    doc_map = {str(d.metadata.get("chunk_id", "")): d.page_content for d in documents}
    context_parts = []
    for i, src in enumerate(retrieved, start=1):
        text = doc_map.get(src.chunk_id, src.snippet)
        context_parts.append(f"[Source {i}: {src.label}]\n{text}")
    context = "\n\n".join(context_parts)

    prompt = f"""You are MedBrief RAG, a Governed Clinical Context & Discharge Simplifier.

Rules:
1. Answer ONLY using the provided clinical context. Do NOT invent lab values, dosages, diagnoses, or instructions.
2. Cite the supporting source number inline when possible (e.g., [Source 1]).
3. Explain medical terms in clear, empathetic, patient-friendly language.
4. Respond in {language}.
5. If the answer is not present in the context, reply with EXACTLY:
"{NOT_FOUND_MESSAGE}"

Clinical Context:
{context}

Patient / Caregiver Question:
{question}

Patient-Friendly Answer:"""

    response = llm.invoke([HumanMessage(content=prompt)])
    return (getattr(response, "content", "") or "").strip()


def _compress_long_context(documents: list[Document], llm: Any, max_chars: int = MAX_CARE_PLAN_CHARS) -> str:
    """Use full document up to max_chars; otherwise run a map-style clinical fact extraction pass."""
    full_text = "\n\n".join(
        f"[{format_source_label(d.metadata)}]\n{d.page_content}" for d in documents
    )
    if len(full_text) <= max_chars:
        return full_text

    # Map pass: batch chunks and extract only clinical facts so late-page meds/red flags are never lost
    batches: list[str] = []
    buf: list[str] = []
    buf_len = 0
    batch_limit = 8000
    for d in documents:
        entry = f"[{format_source_label(d.metadata)}]\n{d.page_content}"
        if buf and buf_len + len(entry) > batch_limit:
            batches.append("\n\n".join(buf))
            buf = [entry]
            buf_len = len(entry)
        else:
            buf.append(entry)
            buf_len += len(entry)
    if buf:
        batches.append("\n\n".join(buf))

    extracted_notes: list[str] = []
    for idx, batch in enumerate(batches[:8], start=1):
        map_prompt = (
            "Extract ONLY factual clinical details from this section (diagnoses, labs, medications with dosage/timing, "
            "red-flag warning symptoms, follow-up dates, tests, lifestyle rules). Preserve exact numbers and names. "
            f"Do not invent anything.\n\nSection {idx}:\n{batch}"
        )
        res = llm.invoke([HumanMessage(content=map_prompt)])
        extracted_notes.append((getattr(res, "content", "") or "").strip())

    return "\n\n".join(extracted_notes)[:max_chars]


def extract_care_plan(documents: list[Document], language: str, llm: Any) -> dict[str, Any]:
    """Extract a structured CarePlan from the FULL clinical document using LangChain structured output."""
    context = _compress_long_context(documents, llm)
    prompt = f"""You are MedBrief RAG, a Governed Clinical Discharge Simplifier.
Extract a structured, patient-friendly care plan strictly from the clinical context below.
Do NOT invent any medication, dosage, lab value, or follow-up date not present in the text.
Write all values in {language}.

Clinical Context:
{context}"""

    # Primary path: LangChain structured output (Pydantic schema)
    try:
        structured_llm = llm.with_structured_output(CarePlanSchema)
        plan_obj = structured_llm.invoke([HumanMessage(content=prompt)])
        if isinstance(plan_obj, CarePlanSchema):
            return plan_obj.model_dump()
        if isinstance(plan_obj, dict):
            return CarePlanSchema(**plan_obj).model_dump()
    except Exception as exc:
        logger.warning("Structured output failed; falling back to JSON extraction: %s", exc)

    # Fallback path: explicit JSON prompt + Pydantic validation
    json_prompt = (
        prompt
        + """

Return ONLY valid JSON with these exact keys:
{
  "summary": "2-3 sentence plain-language overview of the visit/report",
  "medications": ["Medication + dosage + timing from text, or 'None listed in document'"],
  "red_flags": ["Warning symptom requiring urgent care from text, or 'Ask your doctor for red-flag symptoms'"],
  "follow_up": ["Follow-up appointments, tests, or lifestyle steps from text"],
  "doctor_questions": ["2-3 helpful questions the patient can ask at their next visit"]
}"""
    )
    response = llm.invoke([HumanMessage(content=json_prompt)])
    raw_text = (getattr(response, "content", "") or "").strip()
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        raise ValueError("Could not parse structured care plan JSON from LLM output.")
    parsed = json.loads(match.group(0))
    return CarePlanSchema(**parsed).model_dump()


rag_store = HybridRAGStore()
