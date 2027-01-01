"""Full-project end-to-end smoke test using FastAPI TestClient on an isolated temp DB/storage."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.db.session import Base, get_db
from app.main import create_app


def _make_sample_pdf() -> bytes:
    buf = io.BytesIO()
    p1 = Image.new("RGB", (600, 400), "white")
    p2 = Image.new("RGB", (600, 400), "white")
    p1.save(buf, format="PDF", save_all=True, append_images=[p2])
    return buf.getvalue()


def _make_sample_sheet_png() -> bytes:
    img = Image.new("RGB", (900, 300), "white")
    draw = ImageDraw.Draw(img)
    # Draw two clear dark horizontal text-like bands so line detection picks them up
    draw.rectangle((40, 60, 760, 95), fill="black")
    draw.rectangle((40, 140, 680, 175), fill="black")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    settings = get_settings()
    orig_storage = settings.storage_dir
    orig_auto_trigger = settings.kaggle_auto_trigger
    settings.storage_dir = tmp / "storage"
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    settings.kaggle_auto_trigger = False

    engine = create_engine(f"sqlite:///{(tmp / 'smoke_full.db').as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    TestSession = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def _override_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app = create_app()
    app.dependency_overrides[get_db] = _override_db
    client = TestClient(app)

    try:
        # 1. Health check
        r = client.get("/health")
        assert r.status_code == 200, r.text
        print("[OK] /health:", r.json())

        # 2. Create exam
        r = client.post("/api/v1/exams", json={"name": "Full Smoke Exam", "subject": "Physics", "language": "en"})
        assert r.status_code == 200, r.text
        exam_id = r.json()["id"]
        print("[OK] Created exam:", exam_id)

        # 3. Upload 2-page PDF question paper
        r = client.post(
            f"/api/v1/exams/{exam_id}/question-paper",
            files={"file": ("paper.pdf", _make_sample_pdf(), "application/pdf")},
        )
        assert r.status_code == 200, r.text
        paper_data = r.json()
        assert paper_data["page_count"] == 2
        paper_id = paper_data["id"]
        print("[OK] Uploaded 2-page PDF question paper:", paper_id)

        # 4. Reject bad upload extension
        r = client.post(
            f"/api/v1/exams/{exam_id}/question-paper",
            files={"file": ("bad.exe", b"MZtest", "application/octet-stream")},
        )
        assert r.status_code == 400, f"Expected 400, got {r.status_code}"
        print("[OK] Rejected unsupported .exe upload")

        # 5. Upsert questions & confirm paper
        r = client.put(
            f"/api/v1/question-papers/{paper_id}/questions",
            json={
                "questions": [{"number": "1", "text": "State Ohm's law and write its formula.", "max_marks": 5.0}],
                "user": "teacher_smoke",
            },
        )
        assert r.status_code == 200, r.text
        q_id = r.json()["questions"][0]["id"]

        # Confirm
        r = client.post(f"/api/v1/question-papers/{paper_id}/confirm", json={"user": "teacher_smoke"})
        assert r.status_code == 200 and r.json()["is_confirmed"] is True, r.text
        print("[OK] Upserted & confirmed question:", q_id)

        # 6. Rubric validation (reject mismatch, accept match)
        r = client.post(
            f"/api/v1/questions/{q_id}/rubrics",
            json={"criteria": [{"name": "Concept", "max_marks": 3.0}]},
        )
        assert r.status_code == 400, f"Expected 400 for bad rubric sum, got {r.status_code}"

        r = client.post(
            f"/api/v1/questions/{q_id}/rubrics",
            json={
                "criteria": [
                    {"name": "Concept", "description": "Relationship between V, I, R", "max_marks": 3.0},
                    {"name": "Formula", "description": "V = I * R", "max_marks": 2.0},
                ]
            },
        )
        assert r.status_code == 200, r.text
        print("[OK] Rubric mismatch rejected; valid rubric created")

        # 7. Upload answer sheet PNG -> preprocess -> line detection
        r = client.post(
            f"/api/v1/exams/{exam_id}/sheets",
            data={"student_ref": "SYN-001", "language": "en"},
            files={"file": ("sheet.png", _make_sample_sheet_png(), "image/png")},
        )
        assert r.status_code == 200, r.text
        sheet_data = r.json()
        sheet_id = sheet_data["sheet_id"]
        assert sheet_data["total_lines"] >= 2, sheet_data
        print("[OK] Uploaded sheet & detected lines:", sheet_data["total_lines"])

        # 8. Export Kaggle OCR batch ZIP
        r = client.post(f"/api/v1/exams/{exam_id}/ocr-jobs/export")
        assert r.status_code == 200, r.text
        job_id = r.json()["job_id"]
        pkg = client.get(f"/api/v1/ocr-jobs/{job_id}/package")
        assert pkg.status_code == 200, pkg.text
        with zipfile.ZipFile(io.BytesIO(pkg.content)) as zf:
            manifest = json.loads(zf.read("manifest.json"))
            assert manifest["job_id"] == job_id
            assert len(manifest["items"]) == sheet_data["total_lines"]
            print("[OK] Exported Kaggle ZIP verified:", len(manifest["items"]), "crops")

        # 9. Import OCR results (idempotent)
        ocr_payload = {
            "schema_version": "1.0",
            "job_id": job_id,
            "status": "completed",
            "model_id": "microsoft/trocr-base-handwritten",
            "model_revision": "smoke-test-rev",
            "results": [
                {
                    "sheet_id": item["sheet_id"],
                    "page_id": item["page_id"],
                    "line_id": item["line_id"],
                    "line_order": item["line_order"],
                    "text": "Q1) Voltage is proportional to current at constant temperature."
                    if idx == 0
                    else "V = I * R",
                    "confidence": None,
                    "status": "success",
                    "error": None,
                }
                for idx, item in enumerate(manifest["items"])
            ],
        }
        r = client.post(
            f"/api/v1/ocr-jobs/{job_id}/import",
            files={"file": ("ocr_results.json", json.dumps(ocr_payload).encode(), "application/json")},
        )
        assert r.status_code == 200 and r.json()["status"] == "completed", r.text
        print("[OK] Imported OCR results:", r.json())

        # 10. Map questions
        r = client.post(f"/api/v1/sheets/{sheet_id}/map-questions")
        assert r.status_code == 200 and r.json()["mapped"] >= 2, r.text
        print("[OK] Mapped questions:", r.json())

        # 11. Export Excel & CSV
        r_xlsx = client.get(f"/api/v1/exams/{exam_id}/export/excel")
        assert r_xlsx.status_code == 200 and r_xlsx.content[:2] == b"PK", "Invalid XLSX header"
        r_csv = client.get(f"/api/v1/exams/{exam_id}/export/csv")
        assert r_csv.status_code == 200 and b"SYN-001" in r_csv.content
        print("[OK] Exported Excel (.xlsx) & CSV")

        # 12. Audit log populated
        r = client.get("/api/v1/audit")
        assert r.status_code == 200 and len(r.json()) >= 3, r.text
        print("[OK] Audit entries recorded:", len(r.json()))
    finally:
        settings.storage_dir = orig_storage
        settings.kaggle_auto_trigger = orig_auto_trigger


if __name__ == "__main__":
    main()
