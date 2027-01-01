"""Versioned Pydantic schemas for Kaggle OCR batch contract (§11.3) and dynamic grading (§9.7)."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


# ---------- Kaggle TrOCR Batch Output Contract (§11.3 C) ----------

class OcrResultLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sheet_id: str
    page_id: str
    line_id: str
    line_order: int = Field(ge=1)
    text: str
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    quality_diagnostic: float | None = None
    status: Literal["success", "error"]
    error: str | None = None


class OcrBatchResultPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    job_id: str
    status: Literal["completed", "completed_with_errors", "failed"]
    model_id: str
    model_revision: str
    created_at: datetime | None = None
    results: list[OcrResultLine]


# ---------- Dynamic Grading Structured Output Contract (§9.7) ----------

class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["ocr_text", "diagram_region"] = "ocr_text"
    quote: str
    line_ids: list[str] = Field(default_factory=list)


class CriterionGradingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    criterion_id: str
    criterion_name: str
    awarded_marks: float = Field(ge=0.0)
    configured_max_marks: float = Field(ge=0.0)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    missing_or_incorrect_concepts: list[str] = Field(default_factory=list)
    explanation: str


class DynamicGradingOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    question_id: str
    answer_segment_ids: list[str] = Field(default_factory=list)
    is_relevant: bool
    relevance_explanation: str
    criteria: list[CriterionGradingOutput]
    total_awarded_marks: float = Field(ge=0.0)
    question_max_marks: float = Field(gt=0.0)
    uncertainties: list[str] = Field(default_factory=list)
    review_flags: list[str] = Field(default_factory=list)
    requires_teacher_review: bool = True
