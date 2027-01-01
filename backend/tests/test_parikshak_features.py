"""Tests for deterministic verification, anomaly detection, and preprocessing ported from Parikshak."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app
from app.services.anomaly_detector import QAAnomalyDetector
from app.services.preprocessing_service import normalize_illumination
from app.services.verification import (
    ConceptGraphExtractor,
    DocumentRelevanceGuard,
    LanguageCheckEngine,
    SymPyVerificationEngine,
    UnitVerificationEngine,
)

client = TestClient(app)


def test_sympy_algebraic_and_arithmetic_verification() -> None:
    ok = SymPyVerificationEngine.verify_algebraic_solution("2*x + 4 = 10", "x = 3")
    assert ok["deterministic_verified"] is True
    assert ok["is_correct"] is True

    bad = SymPyVerificationEngine.verify_algebraic_solution("2*x + 4 = 10", "x = 5")
    assert bad["deterministic_verified"] is True
    assert bad["is_correct"] is False
    assert bad["error_type"] == "CALCULATION_ERROR"

    steps = SymPyVerificationEngine.verify_arithmetic_steps("12.5 * 9.8 = 122.5\n10 + 5 = 16")
    assert steps["deterministic_verified"] is True
    assert steps["checked_steps"] == 2
    assert steps["all_correct"] is False
    assert len(steps["errors"]) == 1
    assert steps["errors"][0]["error_type"] == "ARITHMETIC_SLIP"

    physics = SymPyVerificationEngine.verify_physics_formula_substitution(
        "f=ma", {"m": 12.5, "a": 9.8}, 122.5
    )
    assert physics["deterministic_verified"] is True
    assert physics["is_correct"] is True


def test_unit_verification() -> None:
    valid = UnitVerificationEngine.verify_unit("F = 122.5 N", "force")
    assert valid["is_valid"] is True
    assert valid["unit_found"] == "N"

    wrong = UnitVerificationEngine.verify_unit("F = 122.5 J", "force")
    assert wrong["is_valid"] is False
    assert wrong["error_type"] == "INCORRECT_UNIT_DIMENSION"

    missing = UnitVerificationEngine.verify_unit("F = 122.5", "force")
    assert missing["is_valid"] is False
    assert missing["error_type"] == "MISSING_UNIT"


def test_relevance_guard() -> None:
    match = DocumentRelevanceGuard.validate(
        student_text="Force equals mass times acceleration according to Newton's second law.",
        expected_subject="Physics",
        questions=["Explain Newton's second law and force."],
    )
    assert match["is_valid"] is True
    assert match["verdict"] == "MATCH"

    mismatch = DocumentRelevanceGuard.validate(
        student_text="The constitution and parliament define democracy and GDP inflation policy.",
        expected_subject="Physics",
        questions=["State Newton's second law."],
    )
    assert mismatch["is_valid"] is False
    assert mismatch["verdict"] == "SUBJECT_MISMATCH"

    short = DocumentRelevanceGuard.validate(student_text="hi", expected_subject="Physics")
    assert short["is_valid"] is False
    assert short["verdict"] == "LOW_QUALITY_OCR"


def test_concept_graph_extractor() -> None:
    profile = ConceptGraphExtractor.build_profile(
        question_id="Q1",
        model_solution_text="Newton second law relates force, mass and acceleration: F = m * a with unit Newton.",
    )
    assert len(profile["concept_graph"]["nodes"]) >= 2
    assert "F = m * a" in profile["formulas_identified"]

    cov = ConceptGraphExtractor.evaluate_coverage(
        student_text="By Newton law, force depends on mass and acceleration so F = m * a.",
        profile=profile,
    )
    assert cov["advisory_only"] is True
    assert cov["concept_graph_coverage_percentage"] > 0.0
    assert cov["keyword_match_percentage"] > 0.0


def test_language_check_engine() -> None:
    res = LanguageCheckEngine.analyze_text("he go to univercity and recieved a honest reward.")
    assert res["advisory_only"] is True
    assert res["spelling_error_count"] >= 2
    assert res["grammar_error_count"] >= 2
    assert res["language_quality"] == "NEEDS_REVIEW"


def test_anomaly_detector_invariants_and_drift() -> None:
    unchecked = QAAnomalyDetector.detect_unchecked_answers(
        detected_regions=[
            {"question_number": "Q1", "page_number": 1, "ocr_text": "Force is equal to mass times acceleration."},
            {"question_number": "Q2", "page_number": 2, "ocr_text": "Detailed derivation of kinetic energy formula."},
        ],
        evaluated_questions=["Q1"],
    )
    assert len(unchecked) == 1
    assert unchecked[0]["question_number"] == "Q2"

    assert QAAnomalyDetector.verify_deduction_invariant(10.0, 7.5, [1.5, 1.0]) is None
    bad_inv = QAAnomalyDetector.verify_deduction_invariant(10.0, 7.5, [1.0])
    assert bad_inv is not None
    assert bad_inv["anomaly_type"] == "DEDUCTION_INVARIANT_MISMATCH"

    assert QAAnomalyDetector.verify_score_summation([3.0, 4.5], 7.5) is None
    assert QAAnomalyDetector.verify_score_summation([3.0, 4.0], 8.0) is not None

    drift = QAAnomalyDetector.detect_examiner_scoring_drift([20.0] * 10, benchmark_mean=74.0, benchmark_std=8.5)
    assert drift is not None
    assert drift["anomaly_type"] == "EXAMINER_FATIGUE_OR_DRIFT"


def test_normalize_illumination_preserves_shape() -> None:
    img = np.full((120, 160, 3), 210, dtype=np.uint8)
    img[50:70, 40:120] = 30
    out = normalize_illumination(img)
    assert out.shape == (120, 160)
    assert out.dtype == np.uint8


def test_verification_and_anomaly_api_endpoints() -> None:
    with TestClient(app) as c:
        r_math = c.post("/api/v1/verify/math", json={"equation": "3*x - 6 = 0", "student_solution": "x = 2"})
        assert r_math.status_code == 200
        assert r_math.json()["is_correct"] is True

        r_unit = c.post("/api/v1/verify/unit", json={"student_text": "E = 50 J", "expected_quantity": "energy"})
        assert r_unit.status_code == 200
        assert r_unit.json()["is_valid"] is True

        r_rel = c.post(
            "/api/v1/verify/relevance",
            json={"student_text": "Derive the integral of sin x and compute the matrix eigenvalue.", "expected_subject": "Mathematics"},
        )
        assert r_rel.status_code == 200
        assert r_rel.json()["is_valid"] is True

        r_cg = c.post(
            "/api/v1/verify/concept-graph",
            json={
                "question_id": "Q1",
                "reference_answer": "Kinetic energy equals half mass times velocity squared KE = 0.5 * m * v^2",
                "student_text": "Kinetic energy depends on mass and velocity squared.",
            },
        )
        assert r_cg.status_code == 200
        assert r_cg.json()["coverage"]["advisory_only"] is True

        r_lang = c.post("/api/v1/verify/language", json={"student_text": "This is a clean sentence."})
        assert r_lang.status_code == 200
        assert r_lang.json()["language_quality"] == "CLEAN"

        r_404 = c.get("/api/v1/sheets/nonexistent_sheet/anomalies")
        assert r_404.status_code == 404

        api_inject = c.post(
            "/api/v1/verify/math",
            json={"equation": "__import__('os').listdir('.') = 0", "student_solution": "0"},
        )
        assert api_inject.status_code == 200
        assert api_inject.json()["deterministic_verified"] is False
        assert api_inject.json()["is_correct"] is False


def test_sympy_verifier_blocks_code_injection_and_dos() -> None:
    inject = SymPyVerificationEngine.verify_algebraic_solution(
        "__import__('os').system('echo PWNED') = 0",
        "0",
    )
    assert inject["deterministic_verified"] is False
    assert inject["is_correct"] is False
    assert inject["error_type"] == "SYNTAX_PARSE_ERROR"

    student_inject = SymPyVerificationEngine.verify_algebraic_solution(
        "x = 1",
        "open('/etc/passwd')",
    )
    assert student_inject["deterministic_verified"] is False
    assert student_inject["is_correct"] is False

    big_exp = SymPyVerificationEngine.verify_algebraic_solution(
        "x = 2**999999",
        "0",
    )
    assert big_exp["deterministic_verified"] is False
    assert big_exp["is_correct"] is False

    bad_var = SymPyVerificationEngine.verify_algebraic_solution(
        "x = 1",
        "1",
        variable_name="__builtins__",
    )
    assert bad_var["deterministic_verified"] is False
    assert bad_var["error_type"] == "INVALID_VARIABLE_NAME"

    api_inject = client.post(
        "/api/v1/verify/math",
        json={"equation": "__import__('os').listdir('.') = 0", "student_solution": "0"},
    )
    assert api_inject.status_code == 200
    assert api_inject.json()["deterministic_verified"] is False
    assert api_inject.json()["is_correct"] is False


def test_cbse_osm_export_dedupes_papers_sorts_naturally_and_skips_fake_zeros() -> None:
    import io
    from openpyxl import load_workbook
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    from app.db.models import AnswerSheet, Criterion, Exam, Mark, Question, QuestionPaper, Rubric
    from app.db.session import Base
    from app.services.export_service import export_exam_excel

    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    with SessionLocal() as db:
        exam = Exam(name="CBSE Mock", subject="Physics", language="en")
        db.add(exam)
        db.flush()

        # Old historical paper (should be ignored once a newer confirmed paper exists)
        old_paper = QuestionPaper(exam_id=exam.id, source_file="old.pdf", is_confirmed=False, status="extracted")
        db.add(old_paper)
        db.flush()
        db.add(Question(paper_id=old_paper.id, number="1(a)", text="Old Q1a", max_marks=2.0))
        db.add(Question(paper_id=old_paper.id, number="1(a)", text="Dup Q1a", max_marks=2.0))

        # Active confirmed paper with tricky sort order (10, 2, 1(b), 1(a), (ix), (v))
        active = QuestionPaper(exam_id=exam.id, source_file="active.pdf", is_confirmed=True, status="confirmed")
        db.add(active)
        db.flush()
        q10 = Question(paper_id=active.id, number="10", text="Long Q", max_marks=5.0)
        q2 = Question(paper_id=active.id, number="2", text="Q2", max_marks=3.0)
        q1a = Question(paper_id=active.id, number="1(a)", text="Q1a", max_marks=2.0)
        q1b = Question(paper_id=active.id, number="1(b)", text="Q1b", max_marks=2.0)
        db.add_all([q10, q2, q1a, q1b])
        db.flush()

        rubric = Rubric(question_id=q10.id, version=1, is_active=True)
        db.add(rubric)
        db.flush()
        crit = Criterion(rubric_id=rubric.id, name="Derivation", max_marks=5.0)
        db.add(crit)
        db.flush()

        s_eval = AnswerSheet(exam_id=exam.id, anonymized_student_ref="STU-EVAL", source_file="a.pdf", status="approved")
        s_wait = AnswerSheet(exam_id=exam.id, anonymized_student_ref="STU-WAIT", source_file="b.pdf", status="awaiting_kaggle_run")
        db.add_all([s_eval, s_wait])
        db.flush()

        db.add(
            Mark(
                sheet_id=s_eval.id,
                question_id=q10.id,
                criterion_id=crit.id,
                awarded=4.0,
                configured_max=5.0,
                status="approved",
                explanation="Good derivation, minor sign slip.",
            )
        )
        db.commit()

        xlsx_bytes = export_exam_excel(db, exam.id)

    wb = load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["Marks", "Stepwise OSM", "Summary"]

    ws = wb["Marks"]
    headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column + 1)]
    q_headers = [h for h in headers if h and h.startswith("Q") and "(/" in h]
    assert q_headers == ["Q1(a) (/2)", "Q1(b) (/2)", "Q2 (/3)", "Q10 (/5)"]

    rows_by_ref = {}
    for r in range(2, ws.max_row + 1):
        row = {headers[c - 1]: ws.cell(row=r, column=c).value for c in range(1, ws.max_column + 1)}
        rows_by_ref[row["Student Ref"]] = row

    # Evaluated sheet has accurate total/max/deductions/grade
    assert rows_by_ref["STU-EVAL"]["Total"] == 4.0
    assert rows_by_ref["STU-EVAL"]["Max Marks"] == 12.0
    assert rows_by_ref["STU-EVAL"]["Deductions"] == 8.0
    assert rows_by_ref["STU-EVAL"]["CBSE Grade"] == "D"
    assert rows_by_ref["STU-EVAL"]["Evaluation State"] == "Approved"

    # Awaiting OCR sheet is NOT given fake zeros
    assert rows_by_ref["STU-WAIT"]["Total"] is None
    assert rows_by_ref["STU-WAIT"]["CBSE Grade"] is None
    assert rows_by_ref["STU-WAIT"]["Evaluation State"] == "Awaiting OCR"

    ws_sum = wb["Summary"]
    summary = {ws_sum.cell(row=r, column=1).value: ws_sum.cell(row=r, column=2).value for r in range(2, ws_sum.max_row + 1)}
    assert summary["Historical Papers Ignored"] == 1
    assert summary["Paper Max Marks"] == 12.0
    assert summary["Evaluated Sheets"] == 1
    assert summary["Pending / Awaiting OCR Sheets"] == 1
    assert summary["Average Total (Evaluated Only)"] == 4.0

    ws_step = wb["Stepwise OSM"]
    assert ws_step.max_row == 2
    assert ws_step.cell(row=2, column=5).value == 4.0  # Awarded
    assert ws_step.cell(row=2, column=7).value == 1.0  # Deduction (5 - 4)
