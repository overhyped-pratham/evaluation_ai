"""QA anomaly and examiner drift detection service (adapted from Parikshak).

All anomalies are advisory signals for human reviewers and moderators.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.db.models import AnswerSheet, Line, Mark, Page, Question, QuestionPaper


class QAAnomalyDetector:
    """Detects unchecked answers, arithmetic invariant mismatches, and scoring drift."""

    @classmethod
    def detect_unchecked_answers(
        cls,
        detected_regions: list[dict[str, Any]],
        evaluated_questions: list[str],
    ) -> list[dict[str, Any]]:
        """Flag any mapped handwritten region that has OCR text but no marks recorded."""
        evaluated_set = set(evaluated_questions)
        anomalies: list[dict[str, Any]] = []
        for region in detected_regions:
            q_num = region.get("question_number")
            has_handwriting = len((region.get("ocr_text") or "").strip()) > 10
            if has_handwriting and q_num and q_num not in evaluated_set:
                anomalies.append(
                    {
                        "anomaly_type": "UNCHECKED_ANSWER",
                        "question_number": q_num,
                        "risk_score": 0.95,
                        "description": (
                            f"Handwritten answer detected for '{q_num}' on page "
                            f"{region.get('page_number', 1)}, but marks are missing."
                        ),
                    }
                )
        return anomalies

    @classmethod
    def verify_score_summation(
        cls,
        criteria_marks: list[float],
        reported_total: float,
        tolerance: float = 0.01,
    ) -> dict[str, Any] | None:
        """Verify that criterion marks sum exactly to `reported_total`."""
        calculated_sum = round(sum(float(m) for m in criteria_marks), 4)
        reported = round(float(reported_total), 4)
        if abs(calculated_sum - reported) > tolerance:
            return {
                "anomaly_type": "SUMMATION_MISMATCH",
                "risk_score": 0.99,
                "calculated_sum": calculated_sum,
                "reported_total": reported,
                "description": (
                    f"Summation error: criteria total ({calculated_sum}) != "
                    f"reported score ({reported})."
                ),
            }
        return None

    @classmethod
    def verify_deduction_invariant(
        cls,
        max_marks: float,
        awarded_marks: float,
        deductions: list[float],
        tolerance: float = 0.01,
    ) -> dict[str, Any] | None:
        """Verify Parikshak's mathematical invariant: sum(deductions) == max_marks - awarded_marks."""
        expected_lost = round(float(max_marks) - float(awarded_marks), 4)
        actual_lost = round(sum(float(d) for d in deductions), 4)
        if abs(actual_lost - expected_lost) > tolerance:
            return {
                "anomaly_type": "DEDUCTION_INVARIANT_MISMATCH",
                "risk_score": 0.98,
                "expected_deductions": expected_lost,
                "actual_deductions": actual_lost,
                "description": (
                    f"Deduction invariant violated: sum(deductions)={actual_lost} != "
                    f"(max_marks - awarded_marks)={expected_lost}."
                ),
            }
        return None

    @classmethod
    def detect_examiner_scoring_drift(
        cls,
        scores_history: list[float],
        benchmark_mean: float = 74.0,
        benchmark_std: float = 8.5,
        window_size: int = 10,
        z_threshold: float = 2.5,
    ) -> dict[str, Any] | None:
        """Flag statistically significant scoring drift across recent graded sheets."""
        if len(scores_history) < window_size:
            return None
        recent_mean = float(np.mean(scores_history[-window_size:]))
        std = benchmark_std if benchmark_std > 0 else 1.0
        z_score = abs(recent_mean - benchmark_mean) / std
        if z_score > z_threshold:
            return {
                "anomaly_type": "EXAMINER_FATIGUE_OR_DRIFT",
                "risk_score": round(min(1.0, z_score / 3.0), 2),
                "recent_mean": round(recent_mean, 2),
                "benchmark_mean": benchmark_mean,
                "z_score": round(z_score, 2),
                "description": (
                    f"Recent batch mean ({round(recent_mean, 1)}%) deviates from "
                    f"benchmark ({benchmark_mean}%) with z={round(z_score, 2)}."
                ),
            }
        return None


def scan_sheet_anomalies(db: Session, sheet_id: str) -> dict[str, Any]:
    """Scan a single answer sheet for unchecked mapped questions and mark bound/sum anomalies."""
    sheet = db.get(AnswerSheet, sheet_id)
    if sheet is None:
        raise ValueError(f"Answer sheet '{sheet_id}' not found.")

    pages = db.query(Page).filter(Page.sheet_id == sheet_id).all()
    page_by_id = {p.id: p for p in pages}
    lines = (
        db.query(Line).filter(Line.page_id.in_(list(page_by_id.keys()))).all()
        if page_by_id
        else []
    )
    marks = db.query(Mark).filter(Mark.sheet_id == sheet_id).all()

    q_ids = {ln.question_id for ln in lines if ln.question_id} | {m.question_id for m in marks if m.question_id}
    questions_by_id = (
        {q.id: q for q in db.query(Question).filter(Question.id.in_(list(q_ids))).all()}
        if q_ids
        else {}
    )

    # Group OCR text by mapped question
    regions_by_q: dict[str, dict[str, Any]] = {}
    for ln in lines:
        if not ln.question_id or ln.question_id not in questions_by_id:
            continue
        q = questions_by_id[ln.question_id]
        entry = regions_by_q.setdefault(
            q.number,
            {
                "question_id": q.id,
                "question_number": q.number,
                "page_number": page_by_id[ln.page_id].page_number if ln.page_id in page_by_id else 1,
                "ocr_text": "",
            },
        )
        entry["ocr_text"] = f"{entry['ocr_text']} {ln.text or ''}".strip()

    evaluated_numbers = [
        questions_by_id[m.question_id].number
        for m in marks
        if m.question_id in questions_by_id
    ]

    anomalies = QAAnomalyDetector.detect_unchecked_answers(
        detected_regions=list(regions_by_q.values()),
        evaluated_questions=evaluated_numbers,
    )

    # Check bounds and deduction invariant per question
    marks_by_q: dict[str, list[Mark]] = {}
    for m in marks:
        marks_by_q.setdefault(m.question_id, []).append(m)

    for q_id, q_marks in marks_by_q.items():
        q = questions_by_id.get(q_id)
        if q is None:
            continue
        awarded_sum = sum(float(m.awarded or 0.0) for m in q_marks)
        deductions = [max(0.0, float(m.configured_max or 0.0) - float(m.awarded or 0.0)) for m in q_marks]
        inv_issue = QAAnomalyDetector.verify_deduction_invariant(
            max_marks=float(q.max_marks),
            awarded_marks=awarded_sum,
            deductions=deductions,
        )
        if inv_issue is not None:
            inv_issue["question_number"] = q.number
            anomalies.append(inv_issue)

    return {
        "sheet_id": sheet_id,
        "exam_id": sheet.exam_id,
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
        "requires_review": len(anomalies) > 0,
    }


def scan_exam_anomalies(
    db: Session,
    exam_id: str,
    benchmark_mean: float = 74.0,
    benchmark_std: float = 8.5,
) -> dict[str, Any]:
    """Aggregate QA anomalies and scoring drift across all sheets in an exam."""
    sheets = (
        db.query(AnswerSheet)
        .filter(AnswerSheet.exam_id == exam_id)
        .order_by(AnswerSheet.created_at.asc())
        .all()
    )
    paper = (
        db.query(QuestionPaper)
        .filter(QuestionPaper.exam_id == exam_id, QuestionPaper.is_confirmed.is_(True))
        .order_by(QuestionPaper.created_at.desc())
        .first()
    )
    if paper is None:
        paper = (
            db.query(QuestionPaper)
            .filter(QuestionPaper.exam_id == exam_id)
            .order_by(QuestionPaper.created_at.desc())
            .first()
        )
    exam_max = (
        sum(float(q.max_marks) for q in db.query(Question).filter(Question.paper_id == paper.id).all())
        if paper is not None
        else 0.0
    )

    sheet_reports: list[dict[str, Any]] = []
    scores_pct: list[float] = []
    total_anomalies = 0

    for sheet in sheets:
        rep = scan_sheet_anomalies(db, sheet.id)
        if rep["anomaly_count"] > 0:
            sheet_reports.append(rep)
            total_anomalies += rep["anomaly_count"]
        if exam_max > 0:
            marks = db.query(Mark).filter(Mark.sheet_id == sheet.id).all()
            if marks:
                total_awarded = sum(float(m.awarded or 0.0) for m in marks)
                scores_pct.append(round((total_awarded / exam_max) * 100.0, 2))

    drift = QAAnomalyDetector.detect_examiner_scoring_drift(
        scores_history=scores_pct,
        benchmark_mean=benchmark_mean,
        benchmark_std=benchmark_std,
    )

    return {
        "exam_id": exam_id,
        "sheet_count": len(sheets),
        "flagged_sheet_count": len(sheet_reports),
        "total_anomaly_count": total_anomalies + (1 if drift else 0),
        "drift_alert": drift,
        "sheet_anomalies": sheet_reports,
    }
