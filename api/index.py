import os
from typing import Any

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from api.config import (
    APP_TITLE,
    APP_VERSION,
    DEFAULT_LLM_MODEL,
    EMBEDDING_MODEL,
    ENABLE_HF_EMBEDDINGS,
    ENABLE_LLM_GUARDRAIL,
    MAX_UPLOAD_MB,
    MIN_SIMILARITY_THRESHOLD,
    PUBLIC_DIR,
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
    chunks_to_documents,
    extract_care_plan,
    get_llm,
    rag_store,
    retrieve_hybrid,
)
from api.schemas import AskRequest, CarePlanRequest

app = FastAPI(title=APP_TITLE, version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": APP_TITLE,
        "version": APP_VERSION,
        "groq_configured": bool(os.getenv("GROQ_API_KEY", "").strip()),
        "llm_model": os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL),
        "embedding_model": EMBEDDING_MODEL if ENABLE_HF_EMBEDDINGS else "Disabled (BM25-only)",
        "vector_db": "ChromaDB (LangChain)" if ENABLE_HF_EMBEDDINGS else "None (BM25-only)",
        "llm_guardrail_enabled": ENABLE_LLM_GUARDRAIL,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.post("/api/build")
async def build_knowledge_base(
    source_type: str = Form(...),
    website_url: str = Form(""),
    file: UploadFile | None = File(None),
):
    try:
        src_type = source_type.strip().upper()
        docs = []
        source_name = ""

        if src_type == "PDF":
            if file is None:
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "message": "Please upload a clinical PDF file."},
                )
            raw = await file.read()
            source_name = file.filename or "discharge_summary.pdf"
            docs = load_pdf_documents(raw, source_name)

        elif src_type == "CSV":
            if file is None:
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "message": "Please upload a lab/vitals CSV file."},
                )
            raw = await file.read()
            source_name = file.filename or "lab_results.csv"
            docs = load_csv_documents(raw, source_name)

        elif src_type == "WEBSITE":
            url = website_url.strip()
            if not url:
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "message": "Enter a valid medical guideline URL."},
                )
            docs, source_name = load_url_documents(url)

        elif src_type == "SAMPLE":
            docs = load_sample_documents()
            source_name = "Sample_Discharge_Summary.pdf"

        else:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "message": "Select a supported clinical source."},
            )

        if not docs:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "message": "No readable clinical content was found in the selected source."},
            )

        chunks = split_documents(docs)
        if not chunks:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "message": "No text chunks were generated."},
            )

        entry = rag_store.build_kb(
            documents=chunks,
            source_type=src_type,
            source_name=source_name,
            documents_count=len(docs),
        )

        avg_chars = round(sum(len(d.page_content) for d in chunks) / len(chunks), 1)
        model = os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)

        metrics = [
            {"metric": "Knowledge Base ID", "value": entry.kb_id},
            {"metric": "Source Type", "value": src_type},
            {"metric": "Clinical Document", "value": source_name},
            {"metric": "Sections / Pages Loaded", "value": len(docs)},
            {"metric": "Chunks Indexed", "value": len(chunks)},
            {"metric": "Average Chunk Characters", "value": avg_chars},
            {"metric": "Vector Store", "value": "ChromaDB (Persisted)" if entry.vectorstore else "Disabled (BM25-only)"},
            {"metric": "Embedding Model", "value": entry.embedding_model},
            {"metric": "Retrieval Engine", "value": entry.retrieval_mode},
            {"metric": "Safety Guardrails", "value": "Regex + Multilingual LLM Intent Check" if ENABLE_LLM_GUARDRAIL else "Regex Only"},
            {"metric": "LLM", "value": model},
        ]

        return {
            "ok": True,
            "kb_id": entry.kb_id,
            "message": f"Clinical Knowledge Base built ({entry.retrieval_mode}). Ready for Q&A and Care Plan.",
            "source_type": src_type,
            "source_name": source_name,
            "documents_count": len(docs),
            "chunks_count": len(chunks),
            "retrieval_mode": entry.retrieval_mode,
            "embedding_model": entry.embedding_model,
            "metrics": metrics,
        }
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "message": str(exc)})
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "message": f"Build failed: {type(exc).__name__}"},
        )


@app.post("/api/clear")
def clear_knowledge_base(kb_id: str = Form("")):
    deleted = rag_store.delete_kb(kb_id.strip()) if kb_id.strip() else False
    return {"ok": True, "deleted": deleted}


@app.post("/api/ask")
def ask_question(payload: AskRequest):
    question = payload.question.strip()
    if not question:
        return JSONResponse(status_code=400, content={"ok": False, "message": "Enter a question."})

    # Resolve KB from VectorDB store (or backward-compatible chunks payload)
    entry = rag_store.get_kb(payload.kb_id) if payload.kb_id else None
    if entry is not None:
        documents = entry.documents
        vectorstore = entry.vectorstore
        source_type = entry.source_type
        docs_count = entry.documents_count
    elif payload.chunks:
        documents = chunks_to_documents(payload.chunks)
        vectorstore = None
        source_type = payload.source_type
        docs_count = payload.documents_count or len(documents)
    else:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "message": "Build the Clinical Knowledge Base first."},
        )

    # Layer 1 (deterministic regex) runs before requiring an LLM call
    guardrail_msg, layer = check_clinical_guardrail(question, llm=None, enable_llm_check=False)
    if guardrail_msg:
        return {
            "ok": True,
            "answer": guardrail_msg,
            "sources": [],
            "guardrail_triggered": True,
            "guardrail_layer": layer,
            "low_confidence": False,
            "analytics": [
                {"metric": "Governance Status", "value": "Blocked Unsafe Medical Request"},
                {"metric": "Guardrail Layer", "value": layer},
                {"metric": "Source Type", "value": source_type},
            ],
        }

    try:
        llm = get_llm()
    except RuntimeError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "message": str(exc)})

    try:
        # Layer 2 (multilingual LLM intent classifier) catches paraphrased / non-English unsafe requests
        if ENABLE_LLM_GUARDRAIL:
            guardrail_msg, layer = check_clinical_guardrail(question, llm=llm, enable_llm_check=True)
            if guardrail_msg:
                return {
                    "ok": True,
                    "answer": guardrail_msg,
                    "sources": [],
                    "guardrail_triggered": True,
                    "guardrail_layer": layer,
                    "low_confidence": False,
                    "analytics": [
                        {"metric": "Governance Status", "value": "Blocked Unsafe Medical Request"},
                        {"metric": "Guardrail Layer", "value": layer},
                        {"metric": "Source Type", "value": source_type},
                    ],
                }

        retrieved, stats = retrieve_hybrid(
            question=question,
            documents=documents,
            vectorstore=vectorstore,
            top_k=TOP_K,
        )

        language = payload.language.strip() or "English"
        answer = answer_from_context(
            question=question,
            retrieved=retrieved,
            documents=documents,
            language=language,
            llm=llm,
            low_confidence=bool(stats["low_confidence"]),
        )

        model = os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)
        top_dense = stats["top_dense_score"]
        analytics = [
            {"metric": "Retrieval Mode", "value": stats["retrieval_mode"]},
            {"metric": "Source Type", "value": source_type},
            {"metric": "Documents Loaded", "value": docs_count},
            {"metric": "Chunks Indexed", "value": len(documents)},
            {"metric": "ChromaDB Dense Candidates", "value": stats["dense_candidates"]},
            {"metric": "BM25 Keyword Candidates", "value": stats["bm25_candidates"]},
            {
                "metric": "Top Cosine Similarity (ChromaDB)",
                "value": f"{top_dense:.4f}" if top_dense is not None else "N/A",
            },
            {"metric": "Top BM25 Score", "value": f"{stats['top_bm25_score']:.4f}"},
            {"metric": "Top RRF Fused Score", "value": f"{stats['top_rrf_score']:.5f}"},
            {
                "metric": "Confidence Threshold",
                "value": f"{MIN_SIMILARITY_THRESHOLD:.2f} ({'LOW' if stats['low_confidence'] else 'PASS'})",
            },
            {"metric": "Response Language", "value": language},
            {
                "metric": "Governance Status",
                "value": "Low Confidence — Abstain" if stats["low_confidence"] else "Grounded in Clinical Context",
            },
            {"metric": "LLM", "value": model},
        ]

        return {
            "ok": True,
            "answer": answer,
            "sources": [s.model_dump() for s in retrieved],
            "guardrail_triggered": False,
            "guardrail_layer": "none",
            "low_confidence": bool(stats["low_confidence"]),
            "analytics": analytics,
        }
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "message": f"Question answering failed: {type(exc).__name__}"},
        )


@app.post("/api/care-plan")
def generate_care_plan(payload: CarePlanRequest):
    entry = rag_store.get_kb(payload.kb_id) if payload.kb_id else None
    if entry is not None:
        documents = entry.documents
    elif payload.chunks:
        documents = chunks_to_documents(payload.chunks)
    else:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "message": "Build the Clinical Knowledge Base first."},
        )

    try:
        llm = get_llm(temperature=0.1)
    except RuntimeError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "message": str(exc)})

    try:
        language = payload.language.strip() or "English"
        plan = extract_care_plan(documents=documents, language=language, llm=llm)
        return {
            "ok": True,
            "plan": plan,
            "language": language,
            "chunks_processed": len(documents),
        }
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "message": f"Care plan generation failed: {type(exc).__name__}"},
        )


if PUBLIC_DIR.exists():
    @app.get("/")
    def serve_index():
        return FileResponse(PUBLIC_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR)), name="public")
