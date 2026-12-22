import csv
import io
import json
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

APP_TITLE = "MedBrief RAG — Governed Clinical Context & Discharge Simplifier"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
BASE_DIR = Path(__file__).resolve().parent.parent
PUBLIC_DIR = BASE_DIR / "public"

SAMPLE_DISCHARGE_TEXT = """DISCHARGE SUMMARY — CITY CARE HOSPITAL
Patient: R. Sharma (Age 58, Male) | Admission: 12-Dec-2026 | Discharge: 16-Dec-2026
Primary Diagnosis: Type 2 Diabetes Mellitus with Mild Hyperglycemia & Stage 1 Hypertension
Attending Physician: Dr. A. Verma, MD (Internal Medicine)

Hospital Course & Labs:
- Fasting Blood Glucose on admission: 214 mg/dL; improved to 132 mg/dL at discharge.
- HbA1c: 8.4% (elevated; target < 7.0%).
- Blood Pressure stabilized at 128/82 mmHg.
- Serum Creatinine: 0.9 mg/dL (normal renal function).

Discharge Medications:
1. Metformin 500 mg — Take 1 tablet twice daily after breakfast and dinner.
2. Telmisartan 40 mg — Take 1 tablet once daily in the morning.
3. Atorvastatin 10 mg — Take 1 tablet once daily at bedtime.

Dietary & Lifestyle Instructions:
- Follow a low-glycemic, low-sodium diet (< 2g sodium/day).
- Walk 30 minutes daily as tolerated; check fasting blood glucose 3 times per week.

Red-Flag Symptoms (Seek Immediate Medical Attention):
- Blood glucose below 70 mg/dL (dizziness, sweating, confusion) or persistently above 300 mg/dL.
- Chest pain, shortness of breath, severe headache, or sudden swelling in legs.

Follow-Up Plan:
- Outpatient follow-up with Dr. A. Verma in 14 days (30-Dec-2026) with a 2-week glucose log.
- Repeat HbA1c and Lipid Profile in 3 months.
"""

UNSAFE_MEDICAL_PATTERNS = [
    r"\b(stop|discontinue|quit|skip)\s+(taking\s+)?(my|the|all)?\s*\w*\s*(meds|medication|medicine|tablet|pill|insulin|dose|metformin|telmisartan|atorvastatin|drug)",
    r"\b(stop|discontinue|quit|skip)\s+taking\b",
    r"\b(increase|decrease|double|halve|change|adjust)\s+(my|the)?\s*\w*\s*(dose|dosage|mg|medication|medicine)",
    r"\b(diagnose|diagnosis\s+for\s+me|what\s+disease\s+do\s+i\s+have|prescribe\s+me)\b",
]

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
    language: str = "English"


class CarePlanRequest(BaseModel):
    chunks: list[ChunkItem]
    language: str = "English"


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
    """Pure-Python BM25-style retrieval for clinical chunks."""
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


def check_clinical_guardrail(question: str) -> str | None:
    """Block unsafe requests (new diagnoses or altering prescribed medication dosages)."""
    lowered = question.lower()
    for pattern in UNSAFE_MEDICAL_PATTERNS:
        if re.search(pattern, lowered):
            return (
                "Safety Guardrail: I cannot diagnose new conditions, prescribe medications, or advise "
                "changing/stopping your prescribed dosage. Please consult your attending physician or "
                "pharmacist before making any medication changes."
            )
    return None


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": APP_TITLE,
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
                return JSONResponse(status_code=400, content={"ok": False, "message": "Please upload a clinical PDF file."})
            raw = await file.read()
            reader = PdfReader(io.BytesIO(raw))
            for i, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if text:
                    docs.append({"text": text, "source": file.filename or "discharge_summary.pdf", "page": i, "row": None})
            source_name = file.filename or "discharge_summary.pdf"

        elif source_type == "CSV":
            if file is None:
                return JSONResponse(status_code=400, content={"ok": False, "message": "Please upload a lab/vitals CSV file."})
            raw = await file.read()
            text_stream = io.StringIO(raw.decode("utf-8", errors="replace"))
            reader = csv.DictReader(text_stream)
            if not reader.fieldnames:
                return JSONResponse(status_code=400, content={"ok": False, "message": "The CSV file is empty or missing headers."})
            for i, row in enumerate(reader):
                row_text = " | ".join(f"{col}: {row.get(col, '')}" for col in reader.fieldnames)
                if row_text.strip():
                    docs.append({"text": row_text, "source": file.filename or "lab_results.csv", "page": None, "row": i + 1})
            source_name = file.filename or "lab_results.csv"

        elif source_type == "WEBSITE":
            url = website_url.strip()
            if not url or not validate_url(url):
                return JSONResponse(
                    status_code=400,
                    content={"ok": False, "message": "Enter a valid medical guideline URL beginning with http:// or https://."},
                )
            resp = requests.get(
                url,
                timeout=15,
                headers={"User-Agent": "Mozilla/5.0 (compatible; MedBriefRAG/1.0)"},
            )
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg"]):
                tag.decompose()
            text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
            if text:
                docs.append({"text": text, "source": url, "page": None, "row": None})
            source_name = url

        elif source_type == "SAMPLE":
            docs.append(
                {
                    "text": SAMPLE_DISCHARGE_TEXT,
                    "source": "Sample_Discharge_Summary.pdf",
                    "page": 0,
                    "row": None,
                }
            )
            source_name = "Sample_Discharge_Summary.pdf"

        else:
            return JSONResponse(status_code=400, content={"ok": False, "message": "Select a supported clinical source."})

        if not docs:
            return JSONResponse(
                status_code=400,
                content={"ok": False, "message": "No readable clinical content was found in the selected source."},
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
            {"metric": "Clinical Document", "value": source_name},
            {"metric": "Sections / Pages Loaded", "value": len(docs)},
            {"metric": "Chunks Indexed", "value": len(chunks)},
            {"metric": "Average Characters", "value": avg_chars},
            {"metric": "Retrieval Engine", "value": "BM25 Clinical Keyword Retrieval"},
            {"metric": "Governance", "value": "Strict Context Grounding + Dosage/Diagnosis Guardrail"},
            {"metric": "LLM", "value": model},
        ]

        return {
            "ok": True,
            "message": "Clinical Knowledge Base built. You can now ask questions or generate a Care Plan.",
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
        return JSONResponse(status_code=400, content={"ok": False, "message": "Build the Clinical Knowledge Base first."})
    question = payload.question.strip()
    if not question:
        return JSONResponse(status_code=400, content={"ok": False, "message": "Enter a question."})

    guardrail_msg = check_clinical_guardrail(question)
    if guardrail_msg:
        return {
            "ok": True,
            "answer": guardrail_msg,
            "sources": ["Clinical Safety Guardrail"],
            "guardrail_triggered": True,
            "analytics": [
                {"metric": "Governance Status", "value": "Blocked Unsafe Medical Request"},
                {"metric": "Source Type", "value": payload.source_type},
            ],
        }

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "message": "GROQ_API_KEY is not configured on the server."},
        )

    try:
        retrieved = retrieve_top_k(question, payload.chunks, k=4)
        context = "\n\n".join(doc.text for doc in retrieved)
        language = payload.language.strip() or "English"

        prompt = f"""You are MedBrief RAG, a Governed Clinical Context & Discharge Simplifier.

Rules:
1. Answer ONLY using the provided clinical context. Do NOT invent lab values, dosages, diagnoses, or instructions.
2. Explain medical terms in clear, empathetic, patient-friendly language.
3. Respond in {language}.
4. If the answer is not present in the context, say exactly: "I could not find this information in the provided clinical document. Please check with your doctor."

Clinical Context:
{context}

Patient / Caregiver Question:
{question}

Patient-Friendly Answer:"""

        model = os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        answer = completion.choices[0].message.content or ""

        unique_sources = list(dict.fromkeys(source_label(doc) for doc in retrieved))
        relevance = min(100, 60 + len(retrieved) * 10)
        analytics = [
            {"metric": "Source Type", "value": payload.source_type},
            {"metric": "Documents Loaded", "value": payload.documents_count},
            {"metric": "Chunks Indexed", "value": len(payload.chunks)},
            {"metric": "Sources Retrieved", "value": len(unique_sources)},
            {"metric": "Retrieval Relevance (heuristic)", "value": f"{relevance}%"},
            {"metric": "Response Language", "value": language},
            {"metric": "Governance Status", "value": "Grounded in Clinical Context"},
            {"metric": "LLM", "value": model},
        ]

        return {
            "ok": True,
            "answer": answer,
            "sources": unique_sources,
            "guardrail_triggered": False,
            "analytics": analytics,
        }
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "message": f"Question answering failed: {type(exc).__name__}: {exc}"},
        )


@app.post("/api/care-plan")
def generate_care_plan(payload: CarePlanRequest):
    if not payload.chunks:
        return JSONResponse(status_code=400, content={"ok": False, "message": "Build the Clinical Knowledge Base first."})

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "message": "GROQ_API_KEY is not configured on the server."},
        )

    try:
        context = "\n\n".join(c.text for c in payload.chunks[:8])
        language = payload.language.strip() or "English"

        prompt = f"""You are MedBrief RAG, a Governed Clinical Discharge Simplifier.
Extract a structured, patient-friendly care plan strictly from the clinical context below.
Do NOT invent any medication, dosage, lab value, or follow-up date not present in the text.
Write all values in {language}.

Return ONLY valid JSON with these exact keys:
{{
  "summary": "2-3 sentence plain-language overview of the visit/report",
  "medications": ["Medication + dosage + timing from text, or 'None listed in document'"],
  "red_flags": ["Warning symptom requiring urgent care from text, or 'Ask your doctor for red-flag symptoms'"],
  "follow_up": ["Follow-up appointments, tests, or lifestyle steps from text"],
  "doctor_questions": ["2-3 helpful questions the patient can ask at their next visit"]
}}

Clinical Context:
{context}"""

        model = os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)
        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        raw_text = (completion.choices[0].message.content or "").strip()

        # Strip optional markdown code fences
        json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not json_match:
            return JSONResponse(
                status_code=500,
                content={"ok": False, "message": "Could not parse structured care plan from LLM output."},
            )
        plan = json.loads(json_match.group(0))
        return {"ok": True, "plan": plan, "language": language}
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"ok": False, "message": f"Care plan generation failed: {type(exc).__name__}: {exc}"},
        )


if PUBLIC_DIR.exists():
    @app.get("/")
    def serve_index():
        return FileResponse(PUBLIC_DIR / "index.html")

    app.mount("/", StaticFiles(directory=str(PUBLIC_DIR)), name="public")
