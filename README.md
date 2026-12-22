---
title: MedBrief RAG v2.0
emoji: 🩺
colorFrom: teal
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# 🩺 MedBrief RAG v2.0 — Multi-Source RAG Assistant (LangChain + Hugging Face + ChromaDB + Groq + Streamlit)

A **Retrieval-Augmented Generation (RAG)** assistant for context-aware question answering across **PDF, CSV, and website data** using **LangChain**, **Hugging Face Multilingual Embeddings**, **ChromaDB**, **Hybrid BM25 (RRF)**, **Groq LLMs**, and **Streamlit** (with an optional **FastAPI** backend in `api/index.py`).

It helps patients and caregivers understand **discharge summaries (PDF), lab/vitals logs (CSV), and medical guideline URLs** with strict source grounding, real retrieval confidence scores, two-layer clinical safety guardrails, full-document structured care plans, and multilingual output.

## ✨ What’s Upgraded in v2.0

- **Real VectorDB + Hugging Face Embeddings:** Persisted **ChromaDB** vector store powered by **LangChain** (`langchain-chroma` + `langchain-huggingface` + `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`).
- **Interactive Streamlit UI + Optional FastAPI API:** Full `streamlit_app.py` workspace for knowledge-base creation, Q&A, source tracking, structured care plans, and live retrieval analytics—plus `api/index.py` if you also want the REST API.
- **Hybrid Retrieval (Dense + Sparse RRF):** Combines **FAISS cosine similarity** with **Unicode-aware BM25**, fused via **Reciprocal Rank Fusion (RRF)**—catching both exact drug dosages (`Metformin 500 mg`) and paraphrased/multilingual queries (English, Hindi, Marathi, Telugu, Tamil).
- **Session-Based Knowledge Base:** Persists vector stores per `kb_id` on disk (`data/vectorstores/<kb_id>`)—the frontend no longer re-sends every document chunk on each API call.
- **Real Citations & Confidence Thresholding:** Returns per-chunk snippets with actual `cos`, `bm25`, and `rrf` scores, and cleanly abstains when retrieval confidence is below `MIN_SIMILARITY_THRESHOLD`.
- **Full-Document Care Plan Extraction:** Replaces fixed truncation with full-document processing (and map-style fact extraction for very long reports) + **LangChain `with_structured_output(CarePlanSchema)`**.
- **Two-Layer Clinical Safety Guardrails:** Fast deterministic regex filter + optional **multilingual LLM intent classifier** to catch paraphrased or non-English dosage/diagnosis requests.
- **Security Hardening:** SSRF protection (blocks private/loopback/link-local IPs across redirects), response byte caps, and upload size limits.
- **Evaluation Suite & Tests:** Automated `eval/evaluate_rag.py` (Recall@k, MRR, Guardrail Catch Rate) and unit tests in `tests/test_rag_pipeline.py`.

## 🏗️ Architecture

```text
PDF / Labs CSV / Medical Guideline URL (SSRF-Safe) / Sample Report
        ↓
Ingestion & LangChain RecursiveCharacterTextSplitter (chunk_id, page/row metadata)
        ↓
Hugging Face Multilingual Embeddings  ──►  FAISS VectorDB (persisted per kb_id)
        │
        └───────────────────────────────►  Unicode-Aware BM25 Keyword Index
                                                    ↓
                                     Reciprocal Rank Fusion (RRF)
                                                    ↓
                    Confidence Threshold + Two-Layer Clinical Safety Guardrail
                                (Regex + Multilingual LLM Intent Check)
                                                    ↓
                             Groq LLM (ChatGroq) — Grounded Q&A / Care Plan
                                                    ↓
                        Cited Answer + Snippet Cards + Real Retrieval Analytics
```

## 📁 Project Structure

```text
d:\RAG\
├── api/
│   ├── __init__.py
│   ├── config.py          # Env-driven settings, models, thresholds, limits
│   ├── schemas.py         # Pydantic request & CarePlan structured output schemas
│   ├── guardrails.py      # Regex + multilingual LLM clinical safety guardrails
│   ├── ingestion.py       # PDF/CSV/URL (SSRF-safe)/Sample loaders + LangChain splitter
│   ├── rag_engine.py      # LangChain + HuggingFace + FAISS + BM25 RRF + Groq
│   └── index.py           # FastAPI routes & static frontend serving
├── public/
│   ├── index.html         # Web UI
│   ├── styles.css         # Dark clinical theme + citation score badges
│   └── app.js             # Session kb_id client logic
├── eval/
│   ├── sample_qa.json     # Golden QA set (grounded, paraphrased, multilingual, unsafe)
│   └── evaluate_rag.py    # Recall@k, MRR & guardrail catch rate evaluation
├── tests/
│   └── test_rag_pipeline.py
├── Dockerfile             # Hugging Face Spaces / Docker deployment
├── .env.example
├── requirements.txt
└── README.md
```

## 🚀 Run Locally

### 1. Create a virtual environment & install dependencies

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` (or set in PowerShell):

```powershell
$env:GROQ_API_KEY="your_groq_api_key_here"
```

### 3. Start the Streamlit app

```powershell
streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

*(Optional FastAPI backend: `uvicorn api.index:app --reload` at `http://localhost:8000`.)*

## 🧪 Evaluation & Unit Tests

Run unit tests (fast, no API key or model download required):

```powershell
python tests/test_rag_pipeline.py
```

Run the RAG retrieval & guardrail evaluation script:

```powershell
python eval/evaluate_rag.py
```

Compare against BM25-only baseline:

```powershell
$env:ENABLE_HF_EMBEDDINGS="false"
python eval/evaluate_rag.py
```

## 🐳 Deploy on Hugging Face Spaces / Docker

Because FAISS + Hugging Face embeddings exceed Vercel’s serverless bundle limits, deploy using the included `Dockerfile` on **Hugging Face Spaces (Docker SDK)**, **Render**, or **Railway**:

1. Set the Space/service secret `GROQ_API_KEY`.
2. Deploy from the repo — the container exposes port `7860` (compatible with Hugging Face Spaces).

> **Note on Clinical Safety:** This application is for educational and demonstration purposes using synthetic/non-PHI documents. It does not diagnose, prescribe, or replace a licensed clinician.
