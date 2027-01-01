"""SQLAlchemy ORM models aligned with PRD §13 data model."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Exam(Base):
    __tablename__ = "exams"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("exam"))
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    subject: Mapped[str] = mapped_column(String(120), nullable=False)
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="draft")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    question_papers: Mapped[list["QuestionPaper"]] = relationship(back_populates="exam")
    answer_sheets: Mapped[list["AnswerSheet"]] = relationship(back_populates="exam")


class QuestionPaper(Base):
    __tablename__ = "question_papers"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("paper"))
    exam_id: Mapped[str] = mapped_column(ForeignKey("exams.id"), nullable=False, index=True)
    source_file: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="pending_extraction")
    is_confirmed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    confirmed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    confirmed_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    exam: Mapped["Exam"] = relationship(back_populates="question_papers")
    questions: Mapped[list["Question"]] = relationship(back_populates="paper", cascade="all, delete-orphan")


class Question(Base):
    __tablename__ = "questions"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("q"))
    paper_id: Mapped[str] = mapped_column(ForeignKey("question_papers.id"), nullable=False, index=True)
    number: Mapped[str] = mapped_column(String(32), nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    sub_parts_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    max_marks: Mapped[float] = mapped_column(Float, nullable=False)
    has_diagram: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    diagram_crop_path: Mapped[str | None] = mapped_column(String(500), nullable=True)

    paper: Mapped["QuestionPaper"] = relationship(back_populates="questions")
    rubrics: Mapped[list["Rubric"]] = relationship(back_populates="question", cascade="all, delete-orphan")


class Rubric(Base):
    __tablename__ = "rubrics"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("rub"))
    question_id: Mapped[str] = mapped_column(ForeignKey("questions.id"), nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    reference_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    reference_source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    question: Mapped["Question"] = relationship(back_populates="rubrics")
    criteria: Mapped[list["Criterion"]] = relationship(back_populates="rubric", cascade="all, delete-orphan")


class Criterion(Base):
    __tablename__ = "criteria"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("crit"))
    rubric_id: Mapped[str] = mapped_column(ForeignKey("rubrics.id"), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    max_marks: Mapped[float] = mapped_column(Float, nullable=False)
    expected_concepts_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    rubric: Mapped["Rubric"] = relationship(back_populates="criteria")


class AnswerSheet(Base):
    __tablename__ = "answer_sheets"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("sheet"))
    exam_id: Mapped[str] = mapped_column(ForeignKey("exams.id"), nullable=False, index=True)
    anonymized_student_ref: Mapped[str] = mapped_column(String(120), nullable=False)
    source_file: Mapped[str] = mapped_column(String(500), nullable=False)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="uploaded")
    is_locked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    approved_by: Mapped[str | None] = mapped_column(String(120), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    exam: Mapped["Exam"] = relationship(back_populates="answer_sheets")
    pages: Mapped[list["Page"]] = relationship(back_populates="sheet", cascade="all, delete-orphan")


class Page(Base):
    __tablename__ = "pages"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("page"))
    sheet_id: Mapped[str] = mapped_column(ForeignKey("answer_sheets.id"), nullable=False, index=True)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    processed_image_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    skew_angle_deg: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_poor_quality: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    quality_flags_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")

    sheet: Mapped["AnswerSheet"] = relationship(back_populates="pages")
    lines: Mapped[list["Line"]] = relationship(back_populates="page", cascade="all, delete-orphan")


class Line(Base):
    __tablename__ = "lines"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("line"))
    page_id: Mapped[str] = mapped_column(ForeignKey("pages.id"), nullable=False, index=True)
    line_order: Mapped[int] = mapped_column(Integer, nullable=False)
    crop_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    bbox_json: Mapped[str] = mapped_column(Text, nullable=False, default="[0,0,0,0]")
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    quality_diagnostic: Mapped[float | None] = mapped_column(Float, nullable=True)
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    question_id: Mapped[str | None] = mapped_column(ForeignKey("questions.id"), nullable=True, index=True)
    mapping_status: Mapped[str] = mapped_column(String(32), nullable=False, default="unmapped")
    ocr_status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    ocr_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    needs_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    page: Mapped["Page"] = relationship(back_populates="lines")


class OcrJob(Base):
    """Tracks manual Kaggle TrOCR batch lifecycle (§11.3 E)."""

    __tablename__ = "ocr_jobs"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("job"))
    exam_id: Mapped[str] = mapped_column(ForeignKey("exams.id"), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="queued")
    package_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    package_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    expected_line_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    model_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    model_revision: Mapped[str | None] = mapped_column(String(100), nullable=True)
    raw_result_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class Mark(Base):
    __tablename__ = "marks"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("mark"))
    sheet_id: Mapped[str] = mapped_column(ForeignKey("answer_sheets.id"), nullable=False, index=True)
    question_id: Mapped[str] = mapped_column(ForeignKey("questions.id"), nullable=False, index=True)
    criterion_id: Mapped[str] = mapped_column(ForeignKey("criteria.id"), nullable=False, index=True)
    proposed_awarded: Mapped[float | None] = mapped_column(Float, nullable=True)
    awarded: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    configured_max: Mapped[float] = mapped_column(Float, nullable=False)
    evidence_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    missing_concepts_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    explanation: Mapped[str] = mapped_column(Text, nullable=False, default="")
    confidence_hint: Mapped[float | None] = mapped_column(Float, nullable=True)
    validation_status: Mapped[str] = mapped_column(String(40), nullable=False, default="pending")
    review_flags_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    status: Mapped[str] = mapped_column(String(40), nullable=False, default="ai_proposed")
    is_teacher_edited: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class AuditEntry(Base):
    """Immutable audit log of all AI proposals and human changes (F23)."""

    __tablename__ = "audit_entries"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("aud"))
    entity: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    entity_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    user: Mapped[str] = mapped_column(String(120), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    old_value_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    new_value_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)


class ModelRun(Base):
    __tablename__ = "model_runs"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("run"))
    capability: Mapped[str] = mapped_column(String(64), nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model_id: Mapped[str] = mapped_column(String(200), nullable=False)
    revision: Mapped[str | None] = mapped_column(String(100), nullable=True)
    prompt_version: Mapped[str | None] = mapped_column(String(40), nullable=True)
    status: Mapped[str] = mapped_column(String(40), nullable=False)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    input_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    token_usage_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("eval"))
    dataset_version: Mapped[str] = mapped_column(String(100), nullable=False)
    model_config_version: Mapped[str] = mapped_column(String(100), nullable=False)
    metrics_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AnnotationVersion(Base):
    """Immutable versioned record of a digitally marked answer-sheet copy."""

    __tablename__ = "annotation_versions"

    id: Mapped[str] = mapped_column(String(40), primary_key=True, default=lambda: _new_id("annv"))
    sheet_id: Mapped[str] = mapped_column(ForeignKey("answer_sheets.id"), nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    trigger: Mapped[str] = mapped_column(String(64), nullable=False, default="manual_regenerate")
    created_by: Mapped[str] = mapped_column(String(120), nullable=False, default="system")
    total_awarded: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_max_marks: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    pdf_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    pdf_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    page_images_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    annotations_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
