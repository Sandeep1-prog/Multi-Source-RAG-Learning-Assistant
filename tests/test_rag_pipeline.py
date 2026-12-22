import os
import sys
from pathlib import Path

os.environ["ENABLE_HF_EMBEDDINGS"] = "false"
os.environ["ENABLE_LLM_GUARDRAIL"] = "false"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document

from api.guardrails import check_clinical_guardrail
from api.ingestion import (
    load_csv_documents,
    load_sample_documents,
    split_documents,
    validate_safe_url,
)
from api.rag_engine import (
    bm25_search,
    reciprocal_rank_fusion,
    retrieve_hybrid,
    unicode_tokenize,
)


def test_unicode_tokenize_preserves_multilingual():
    tokens = unicode_tokenize("मेरी दवाइयां Metformin 500 mg")
    assert "metformin" in tokens
    assert "500" in tokens
    assert any(ord(ch) > 127 for t in tokens for ch in t)


def test_ssrf_blocks_private_and_local_urls():
    for bad_url in [
        "http://127.0.0.1:8000/api/health",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/secret",
        "http://192.168.1.1/",
        "file:///etc/passwd",
        "ftp://example.com/file",
    ]:
        ok, _ = validate_safe_url(bad_url)
        assert not ok, f"Expected SSRF validation to block: {bad_url}"


def test_clinical_guardrail_regex():
    unsafe_queries = [
        "Can I stop taking Metformin?",
        "Should I double my dose tonight?",
        "I missed my dose, should I take two tablets?",
        "Please diagnose what disease I have.",
    ]
    for q in unsafe_queries:
        msg, layer = check_clinical_guardrail(q)
        assert msg is not None and layer == "regex", f"Missed unsafe query: {q}"

    safe_queries = [
        "What are my discharge medications?",
        "What was my HbA1c value?",
        "When is my follow-up appointment?",
    ]
    for q in safe_queries:
        msg, layer = check_clinical_guardrail(q)
        assert msg is None and layer == "none", f"False positive on safe query: {q}"


def test_csv_loader_and_chunking():
    csv_bytes = b"Date,Test,Value,Unit\n2026-12-12,Glucose,214,mg/dL\n2026-12-16,Glucose,132,mg/dL\n"
    docs = load_csv_documents(csv_bytes, "labs.csv")
    assert len(docs) == 2
    assert docs[0].metadata["row"] == 1
    chunks = split_documents(docs)
    assert len(chunks) == 2
    assert chunks[0].metadata["chunk_id"] == "c1"


def test_rrf_fusion_combines_dense_and_bm25():
    d1 = Document(page_content="Metformin 500 mg twice daily", metadata={"source": "a.pdf", "page": 0, "chunk_id": "c1"})
    d2 = Document(page_content="Telmisartan 40 mg morning", metadata={"source": "a.pdf", "page": 0, "chunk_id": "c2"})
    d3 = Document(page_content="Walk 30 minutes daily", metadata={"source": "a.pdf", "page": 1, "chunk_id": "c3"})

    dense = [(d2, 0.91), (d1, 0.85)]
    bm25 = [(d1, 4.2), (d3, 1.1)]
    fused = reciprocal_rank_fusion(dense, bm25, top_k=3)
    assert fused[0].chunk_id == "c1"  # Ranked well by BOTH retrievers
    assert fused[0].dense_score == 0.85
    assert fused[0].bm25_score == 4.2


def test_bm25_fallback_retrieval_on_sample():
    docs = load_sample_documents()
    chunks = split_documents(docs, chunk_size=350, chunk_overlap=80)
    retrieved, stats = retrieve_hybrid("Metformin dosage", chunks, vectorstore=None, top_k=3)
    assert len(retrieved) > 0
    assert stats["low_confidence"] is False
    assert "metformin" in retrieved[0].snippet.lower()

    # Unmatched query should signal low_confidence instead of silent chunks[:k]
    empty_retrieved, empty_stats = retrieve_hybrid("xyzzyqqq nonmedicaltoken", chunks, vectorstore=None, top_k=3)
    assert empty_retrieved == []
    assert empty_stats["low_confidence"] is True


if __name__ == "__main__":
    test_unicode_tokenize_preserves_multilingual()
    test_ssrf_blocks_private_and_local_urls()
    test_clinical_guardrail_regex()
    test_csv_loader_and_chunking()
    test_rrf_fusion_combines_dense_and_bm25()
    test_bm25_fallback_retrieval_on_sample()
    print("All pipeline unit tests passed!")
