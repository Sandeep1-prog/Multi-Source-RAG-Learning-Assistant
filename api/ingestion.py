import csv
import io
import ipaddress
import re
import socket
from typing import Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from api.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    FETCH_TIMEOUT_SEC,
    MAX_FETCH_BYTES,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MB,
    MAX_URL_CHUNKS_TEXT,
)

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


def _is_disallowed_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_safe_url(url: str) -> tuple[bool, str]:
    """Validate URL scheme and guard against SSRF to private/local IP ranges."""
    cleaned = url.strip()
    try:
        parsed = urlparse(cleaned)
    except Exception:
        return False, "Invalid URL format."

    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False, "Enter a valid medical guideline URL beginning with http:// or https://."

    hostname = parsed.hostname.lower()
    if hostname in {"localhost", "127.0.0.1", "0.0.0.0", "::1"} or hostname.endswith(".local"):
        return False, "Local or internal URLs are blocked for security."

    try:
        # Check literal IP directly if provided
        ipaddress.ip_address(hostname)
        if _is_disallowed_ip(hostname):
            return False, "Private or reserved IP addresses are blocked for security."
    except ValueError:
        # Resolve DNS and verify all returned addresses are public
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
        except socket.gaierror:
            return False, f"Could not resolve hostname: {hostname}"
        for info in infos:
            addr = info[4][0]
            if _is_disallowed_ip(addr):
                return False, "URL resolves to a private or reserved network address and was blocked."

    return True, cleaned


def safe_fetch_html(url: str, max_redirects: int = 3) -> tuple[str, str]:
    """Fetch HTML with SSRF checks on each redirect hop and a strict byte limit."""
    current_url = url
    headers = {"User-Agent": "Mozilla/5.0 (compatible; MedBriefRAG/2.0)"}

    for _ in range(max_redirects + 1):
        ok, result = validate_safe_url(current_url)
        if not ok:
            raise ValueError(result)

        with requests.get(
            result,
            timeout=FETCH_TIMEOUT_SEC,
            headers=headers,
            allow_redirects=False,
            stream=True,
        ) as resp:
            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("Location")
                if not location:
                    raise ValueError("Redirect response missing Location header.")
                current_url = urljoin(result, location)
                continue

            resp.raise_for_status()
            content_type = (resp.headers.get("Content-Type") or "").lower()
            if content_type and not any(t in content_type for t in ("text/html", "text/plain", "application/xhtml")):
                raise ValueError(f"Unsupported URL content type: {content_type}")

            chunks: list[bytes] = []
            total = 0
            for part in resp.iter_content(chunk_size=16384):
                total += len(part)
                if total > MAX_FETCH_BYTES:
                    raise ValueError(f"Webpage exceeds the {MAX_FETCH_BYTES // (1024 * 1024)} MB limit.")
                chunks.append(part)
            raw_bytes = b"".join(chunks)
            encoding = resp.encoding or "utf-8"
            return raw_bytes.decode(encoding, errors="replace"), result

    raise ValueError("Too many redirects while fetching URL.")


def check_upload_size(raw: bytes) -> None:
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"File exceeds the maximum allowed size of {MAX_UPLOAD_MB} MB.")


def load_pdf_documents(raw: bytes, filename: str) -> list[Document]:
    check_upload_size(raw)
    reader = PdfReader(io.BytesIO(raw))
    docs: list[Document] = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(
                Document(
                    page_content=text,
                    metadata={"source": filename or "discharge_summary.pdf", "page": i, "row": None},
                )
            )
    return docs


def load_csv_documents(raw: bytes, filename: str) -> list[Document]:
    check_upload_size(raw)
    text_stream = io.StringIO(raw.decode("utf-8", errors="replace"))
    reader = csv.DictReader(text_stream)
    if not reader.fieldnames:
        raise ValueError("The CSV file is empty or missing column headers.")

    docs: list[Document] = []
    for i, row in enumerate(reader):
        row_text = " | ".join(f"{col}: {row.get(col, '')}" for col in reader.fieldnames if col is not None)
        if row_text.strip():
            docs.append(
                Document(
                    page_content=row_text,
                    metadata={"source": filename or "lab_results.csv", "page": None, "row": i + 1},
                )
            )
    return docs


def load_url_documents(url: str) -> tuple[list[Document], str]:
    html, final_url = safe_fetch_html(url)
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "aside"]):
        tag.decompose()
    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    text = text[:MAX_URL_CHUNKS_TEXT]
    if not text:
        return [], final_url
    return [Document(page_content=text, metadata={"source": final_url, "page": None, "row": None})], final_url


def load_sample_documents() -> list[Document]:
    return [
        Document(
            page_content=SAMPLE_DISCHARGE_TEXT.strip(),
            metadata={"source": "Sample_Discharge_Summary.pdf", "page": 0, "row": None},
        )
    ]


def split_documents(
    docs: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """Split LangChain Documents using RecursiveCharacterTextSplitter with stable chunk IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )
    chunks: list[Document] = []
    counter = 0
    for doc in docs:
        cleaned = re.sub(r"\n{3,}", "\n\n", doc.page_content).strip()
        if not cleaned:
            continue
        # Keep short CSV rows intact as single documents for precise row citations
        if doc.metadata.get("row") is not None and len(cleaned) <= chunk_size:
            pieces = [cleaned]
        else:
            pieces = splitter.split_text(cleaned)

        for piece in pieces:
            piece = piece.strip()
            if not piece:
                continue
            counter += 1
            meta: dict[str, Any] = dict(doc.metadata)
            meta["chunk_id"] = f"c{counter}"
            chunks.append(Document(page_content=piece, metadata=meta))
    return chunks


def format_source_label(metadata: dict[str, Any]) -> str:
    source = str(metadata.get("source", "Document"))
    page = metadata.get("page")
    row = metadata.get("row")
    if page is not None:
        return f"{source} | Page {int(page) + 1}"
    if row is not None:
        return f"{source} | Row {row}"
    return source
