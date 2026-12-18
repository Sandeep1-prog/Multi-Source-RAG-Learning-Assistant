import csv
import io
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader

APP_TITLE = "Intelligent Student Learning Assistant"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
BASE_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DIR = BASE_DIR / "public"

app = FastAPI(title=APP_TITLE)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChunkItem(BaseModel):
    text: str
    source: str
    page: int | None = None
    row: int | None = None


class AskRequest(BaseModel):
    question: str
    chunks: list[ChunkItem]
    source_type: str = "Unknown"
    source_name: str = ""
    documents_count: int = 0


def validate_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False


def split_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/sentence boundaries."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step_back = min(chunk_overlap, chunk_size // 2)

    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            # Try to break cleanly on paragraph, newline, or space
            for sep in ("\n\n", "\n", ". ", " "):
                pos = cleaned.rfind(sep, start + chunk_size // 2, end)
                if pos != -1:
                    end = pos + len(sep)
                    break
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(cleaned):
            break
        start = max(start + 1, end - step_back)

    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def retrieve_top_k(question: str, chunks: list[ChunkItem], k: int = 4) -> list[ChunkItem]:
    """Pure-Python BM25-style / TF-IDF retrieval (zero heavy ML dependencies for Vercel)."""
    if not chunks:
        return []

    query_tokens = tokenize(question)
    if not query_tokens:
        return chunks[:k]

    doc_tokens_list = [tokenize(c.text) for c in chunks]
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
            if term not in tf:
                continue
            idf = math.log(1 + (num_docs - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            denom = freq + k1 * (1 - b + b * (dl / max(avg_dl, 1.0)))
            score += idf * ((freq * (k1 + 1)) / denom)
        if score > 0:
            scored.append((score, idx))

    if not scored:
        return chunks[:k]

    scored.sort(key=lambda item: item[0], reverse=True)
    return [chunks[idx] for _, idx in scored[:k]]


def source_label(chunk: ChunkItem) -> str:
    if chunk.page is not None:
        return f"{chunk.source} | Page {chunk.page + 1}"
    if chunk.row is not None:
        return f"{chunk.source} | Row {chunk.row}"
    return chunk.source


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
        "model": os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL),
    }


@app.post("/api/build")
async def build_knowledge_base(
    source_type: str = Form(...),
    website_url: str = Form(""),
    file: UploadFile | None = File(None),
):
    try:
        docs: list[dict[str, Any]] = []
        source_name = ""

        if source_type == "PDF":
            if file is None:
                return JSONResponse(status_code=400, content={"ok": False, "message": "Please upload a PDF file."})
            raw = await file.read()
            reader = PdfReader(io.BytesIO(raw))
            for i, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if text:
                    docs.append({"text": text, "source": file.filename or "uploaded.pdf", "page": i, "row": None})
            source_name = file.filename or "uploaded.pdf"

        elif source_type == "CSV":
            if file is None:
                return JSONResponse(status_code=400, content={"ok": False, "message": "Please upload a CSV file."})
            raw = await file.read()
            text_stream = io.StringIO(raw.decode("utf-8", errors="replace"))
            reader = csv.DictReader(text_stream)
            if not reader.fieldnames:
                return JSONResponse(status_code=400, content={"ok": False, "message": "The CSV file is empty or missing headers."})
            for i, row in enumerate(reader):
                row_text = " | ".join(f"{col}: {row.get(col, '')}" for col in reader.fieldnames)
                if row_text.strip():
                    docs.append({"text": row_text, "source": file.filename or "uploaded.csv", "page": None, "row": i + 1})
            source_name = file.filename or "uploaded.csv"

        elif source_type == "WEBSITE":
            url = website_url.strip()
            if not url or not validate_url(url):
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "message": "Enter a valid website URL beginning with http:// or https://."},
                )
            resp = requests.get(
                url,
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 (compatible; StudentLearningAssistant/1.0)"},
            )
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg"]):
                tag.decompose()
            text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
            if text:
                docs.append({"text": text, "source": url, "page": None, "row": None})
            source_name = url

        else:
            return JSONResponse(status_code=400, content={"ok": False, "message": "Select a supported knowledge source."})

        if not docs:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "message": "No readable content was found in the selected source."},
            )

        chunks: list[dict[str, Any]] = []
        for doc in docs:
            for piece in split_text(doc["text"], chunk_size=1000, chunk_overlap=200):
                chunks.append(
                    {
                        "text": piece,
                        "source": doc["source"],
                        "page": doc["page"],
                        "row": doc["row"],
                    }
                )

        if not chunks:
            return JSONResponse(status_code=400, content={"ok": False, "message": "No text chunks were generated."})

        avg_chars = round(sum(len(d["text"]) for d in docs) / len(docs), 2)
        model = os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)

        metrics = [
            {"metric": "Source Type", "value": source_type},
            {"metric": "Source", "value": source_name},
            {"metric": "Documents Loaded", "value": len(docs)},
            {"metric": "Chunks Generated", "value": len(chunks)},
            {"metric": "Average Characters", "value": avg_chars},
            {"metric": "Retrieval Engine", "value": "BM25 Keyword + Term Relevance"},
            {"metric": "LLM", "value": model},
        ]

        return {
            "ok": True,
            "message": "Knowledge Base built successfully. You can now ask questions.",
            "source_type": source_type,
            "source_name": source_name,
            "documents_count": len(docs),
            "chunks": chunks,
            "metrics": metrics,
        }
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "message": f"Build failed: {type(exc).__name__}: {exc}"},
        )


@app.post("/api/ask")
def ask_question(payload: AskRequest):
    if not payload.chunks:
        return JSONResponse(status_code=400, content={"ok": False, "message": "Build the Knowledge Base first."})
    question = payload.question.strip()
    if not question:
        return JSONResponse(status_code=400, content={"ok": False, "message": "Enter a question."})

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "message": "GROQ_API_KEY is not configured on the server."},
        )

    try:
        retrieved = retrieve_top_k(question, payload.chunks, k=4)
        context = "\n\n".join(doc.text for doc in retrieved)
        prompt = f"""You are an Intelligent Student Learning Assistant.

Answer ONLY using the provided context. Do not invent facts. If the answer is not present in the context, say exactly: "I could not find the answer in the provided knowledge source."

Context:
{context}

Question:
{question}

Answer:"""

        model = os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        answer = completion.choices[0].message.content or ""

        unique_sources = list(dict.fromkeys(source_label(doc) for doc in retrieved))
        relevance = min(100, 60 + len(retrieved) * 10)
        analytics = [
            {"metric": "Source Type", "value": payload.source_type},
            {"metric": "Documents Loaded", "value": payload.documents_count},
            {"metric": "Chunks Generated", "value": len(payload.chunks)},
            {"metric": "Sources Retrieved", "value": len(unique_sources)},
            {"metric": "Retrieval Relevance (heuristic)", "value": f"{relevance}%"},
            {"metric": "Retrieval Engine", "value": "BM25 Keyword + Term Relevance"},
            {"metric": "LLM", "value": model},
        ]

        return {
            "ok": True,
            "answer": answer,
            "sources": unique_sources,
            "analytics": analytics,
        }
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "message": f"Question answering failed: {type(exc).__name__}: {exc}"},
        )


if PUBLIC_DIR.exists():
    @app.get("/")
    def serve_index():
        return FileResponse(PUBLIC_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR)), name="public")
