from typing import Any

from pydantic import BaseModel, Field


class ChunkItem(BaseModel):
    chunk_id: str = ""
    text: str
    source: str
    page: int | None = None
    row: int | None = None


class AskRequest(BaseModel):
    question: str
    kb_id: str = ""
    language: str = "English"
    # Optional backward-compatible fallback if client sends chunks directly
    chunks: list[ChunkItem] = Field(default_factory=list)
    source_type: str = "Unknown"
    source_name: str = ""
    documents_count: int = 0


class CarePlanRequest(BaseModel):
    kb_id: str = ""
    language: str = "English"
    chunks: list[ChunkItem] = Field(default_factory=list)


class CarePlanSchema(BaseModel):
    summary: str = Field(description="2-3 sentence plain-language overview of the visit or report")
    medications: list[str] = Field(
        description="Medication + dosage + timing strictly from the text, or ['None listed in document']"
    )
    red_flags: list[str] = Field(
        description="Warning symptoms requiring urgent care strictly from the text"
    )
    follow_up: list[str] = Field(
        description="Follow-up appointments, tests, or lifestyle steps strictly from the text"
    )
    doctor_questions: list[str] = Field(
        description="2-3 helpful questions the patient can ask at their next visit"
    )


class RetrievedSource(BaseModel):
    label: str
    chunk_id: str
    snippet: str
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
