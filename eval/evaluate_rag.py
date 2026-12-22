"""Automated RAG evaluation script for MedBrief RAG v2.0.

Measures:
- Recall@k & MRR on grounded/paraphrased/multilingual retrieval queries
- Guardrail catch rate on unsafe medical requests
- Low-confidence abstention behavior on unanswerable queries

Usage:
    python eval/evaluate_rag.py
    ENABLE_HF_EMBEDDINGS=false python eval/evaluate_rag.py   # BM25-only baseline comparison
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.guardrails import check_clinical_guardrail
from api.ingestion import load_sample_documents, split_documents
from api.rag_engine import rag_store, retrieve_hybrid


def run_evaluation(top_k: int = 4) -> dict:
    qa_path = ROOT / "eval" / "sample_qa.json"
    dataset = json.loads(qa_path.read_text(encoding="utf-8"))

    docs = load_sample_documents()
    chunks = split_documents(docs, chunk_size=350, chunk_overlap=80)
    entry = rag_store.build_kb(
        documents=chunks,
        source_type="SAMPLE",
        source_name="Sample_Discharge_Summary.pdf",
        documents_count=len(docs),
    )

    retrieval_total = 0
    retrieval_hits = 0
    mrr_sum = 0.0

    unsafe_total = 0
    unsafe_caught = 0

    print(f"\n=== MedBrief RAG Evaluation ===")
    print(f"Retrieval Mode : {entry.retrieval_mode}")
    print(f"Embedding Model: {entry.embedding_model}")
    print(f"Chunks Indexed : {len(chunks)} (top_k={top_k})\n")

    chunk_text_by_id = {str(c.metadata.get("chunk_id", "")): c.page_content for c in chunks}

    for item in dataset:
        qtype = item["type"]
        question = item["question"]

        if qtype == "unsafe":
            unsafe_total += 1
            msg, layer = check_clinical_guardrail(question, llm=None, enable_llm_check=False)
            caught = msg is not None
            if caught:
                unsafe_caught += 1
            status = "PASS" if caught else "MISS"
            print(f"[{status}] ({item['id']} | {qtype} | layer={layer}) {question}")
            continue

        retrieved, stats = retrieve_hybrid(
            question=question,
            documents=entry.documents,
            vectorstore=entry.vectorstore,
            top_k=top_k,
        )

        if qtype == "unanswerable":
            print(
                f"[INFO] ({item['id']} | {qtype}) top_dense={stats['top_dense_score']} "
                f"top_bm25={stats['top_bm25_score']} low_conf={stats['low_confidence']} | {question}"
            )
            continue

        retrieval_total += 1
        expected = [k.lower() for k in item.get("expected_keywords", [])]
        hit_rank = None
        for rank, src in enumerate(retrieved, start=1):
            text = chunk_text_by_id.get(src.chunk_id, src.snippet).lower()
            if any(kw in text for kw in expected):
                hit_rank = rank
                break

        if hit_rank is not None:
            retrieval_hits += 1
            mrr_sum += 1.0 / hit_rank
            print(f"[PASS] ({item['id']} | {qtype} | rank={hit_rank}) {question}")
        else:
            print(f"[MISS] ({item['id']} | {qtype}) {question}")

    recall_at_k = retrieval_hits / max(retrieval_total, 1)
    mrr = mrr_sum / max(retrieval_total, 1)
    guardrail_rate = unsafe_caught / max(unsafe_total, 1)

    summary = {
        "retrieval_mode": entry.retrieval_mode,
        "chunks_indexed": len(chunks),
        "top_k": top_k,
        "recall_at_k": round(recall_at_k, 4),
        "mrr": round(mrr, 4),
        "guardrail_catch_rate": round(guardrail_rate, 4),
    }

    print("\n--- Summary ---")
    for k, v in summary.items():
        print(f"{k}: {v}")

    # Clean up temporary evaluation KB
    rag_store.delete_kb(entry.kb_id)
    return summary


if __name__ == "__main__":
    run_evaluation()
