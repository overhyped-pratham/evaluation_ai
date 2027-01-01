"""Local GPU (CUDA) TrOCR inference runner for EvalAI.

Runs the exact same `microsoft/trocr-base-handwritten` model locally on an
NVIDIA GPU (e.g., RTX 3050 6GB in fp16) and feeds results through the exact
same `import_kaggle_ocr_results()` contract so provenance, audit history, and
honest `confidence: null` semantics remain identical to the Kaggle batch flow.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import AnswerSheet, Line, OcrJob, Page, Question, QuestionPaper
from app.services.ocr_service import import_kaggle_ocr_results
from app.services.question_mapping_service import map_lines_to_questions

logger = logging.getLogger(__name__)

_MODEL_LOCK = threading.Lock()
_PROCESSOR: Any = None
_MODEL: Any = None
_DEVICE: str = "cpu"
_MODEL_ID_LOADED: str = ""
_MODEL_REVISION: str = "unpinned"


def _configure_local_cache_dirs() -> None:
    """Keep Hugging Face / PyTorch caches on the project drive (E:\\) rather than C:\\."""
    import os

    from app.core.config import PROJECT_ROOT

    cache_root = PROJECT_ROOT / ".cache"
    for env_key, subdir in (
        ("HF_HOME", "huggingface"),
        ("TORCH_HOME", "torch"),
        ("TRANSFORMERS_CACHE", "huggingface/transformers"),
    ):
        if not os.environ.get(env_key):
            target = cache_root / subdir
            target.mkdir(parents=True, exist_ok=True)
            os.environ[env_key] = str(target)


def _load_trocr(model_id: str) -> tuple[Any, Any, str, str]:
    """Lazy-load TrOCR once into GPU memory (fp16 on CUDA, fp32 on CPU)."""
    global _PROCESSOR, _MODEL, _DEVICE, _MODEL_ID_LOADED, _MODEL_REVISION
    with _MODEL_LOCK:
        if _MODEL is not None and _MODEL_ID_LOADED == model_id:
            return _PROCESSOR, _MODEL, _DEVICE, _MODEL_REVISION

        _configure_local_cache_dirs()
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        logger.info("Loading local TrOCR model %s on %s (%s)...", model_id, device, dtype)

        processor = TrOCRProcessor.from_pretrained(model_id)
        try:
            model = VisionEncoderDecoderModel.from_pretrained(model_id, dtype=dtype).to(device)
        except TypeError:
            model = VisionEncoderDecoderModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
        model.eval()
        revision = getattr(model.config, "_commit_hash", None) or "unpinned"

        _PROCESSOR = processor
        _MODEL = model
        _DEVICE = device
        _MODEL_ID_LOADED = model_id
        _MODEL_REVISION = str(revision)
        logger.info("Local TrOCR ready on %s (revision=%s)", device, revision)
        return _PROCESSOR, _MODEL, _DEVICE, _MODEL_REVISION


def run_local_trocr_for_job(
    db: Session,
    job_id: str,
    model_id: str | None = None,
    batch_size: int | None = None,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    """Run local CUDA/CPU TrOCR on all lines of an OcrJob and import via standard contract."""
    import torch

    settings = get_settings()
    chosen_model = (model_id or settings.local_trocr_model_id).strip()
    chosen_batch = int(batch_size or settings.local_trocr_batch_size)

    job = db.get(OcrJob, job_id)
    if job is None:
        raise ValueError(f"OCR job '{job_id}' not found.")

    expected_ids = json.loads(job.expected_line_ids_json or "[]")
    if not expected_ids:
        raise ValueError(f"OCR job '{job_id}' has no expected line IDs.")

    job.status = "local_loading_model"
    job.error_message = None
    db.commit()

    processor, model, device, revision = _load_trocr(chosen_model)
    effective_batch = chosen_batch if device == "cuda" else max(1, min(4, chosen_batch))

    lines = db.query(Line).filter(Line.id.in_(expected_ids)).all()
    page_ids = {ln.page_id for ln in lines if ln.page_id}
    pages = {p.id: p for p in db.query(Page).filter(Page.id.in_(page_ids)).all()} if page_ids else {}
    lines.sort(key=lambda ln: (pages[ln.page_id].page_number if ln.page_id in pages else 0, ln.line_order))

    job.status = "local_running"
    job.model_id = chosen_model
    job.model_revision = revision
    db.commit()

    results: list[dict[str, Any]] = []
    errors = 0

    def _flush(batch_lines: list[Line], batch_imgs: list[Image.Image]) -> None:
        nonlocal errors
        try:
            pixel_values = processor(images=batch_imgs, return_tensors="pt").pixel_values.to(
                device=device, dtype=model.dtype
            )
            with torch.inference_mode():
                generated_ids = model.generate(pixel_values, max_new_tokens=max_new_tokens)
            texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
            for ln, text in zip(batch_lines, texts):
                page = pages.get(ln.page_id)
                results.append(
                    {
                        "sheet_id": page.sheet_id if page else "",
                        "page_id": ln.page_id,
                        "line_id": ln.id,
                        "line_order": ln.line_order,
                        "text": text.strip(),
                        "confidence": None,
                        "quality_diagnostic": None,
                        "status": "success",
                        "error": None,
                    }
                )
        except Exception as exc:
            err_msg = str(exc)[:300]
            for ln in batch_lines:
                errors += 1
                page = pages.get(ln.page_id)
                results.append(
                    {
                        "sheet_id": page.sheet_id if page else "",
                        "page_id": ln.page_id,
                        "line_id": ln.id,
                        "line_order": ln.line_order,
                        "text": "",
                        "confidence": None,
                        "quality_diagnostic": None,
                        "status": "error",
                        "error": err_msg,
                    }
                )
        finally:
            for im in batch_imgs:
                im.close()

    batch_lines: list[Line] = []
    batch_imgs: list[Image.Image] = []
    for ln in lines:
        crop = Path(ln.crop_path) if ln.crop_path else None
        if crop is None or not crop.is_file():
            errors += 1
            page = pages.get(ln.page_id)
            results.append(
                {
                    "sheet_id": page.sheet_id if page else "",
                    "page_id": ln.page_id,
                    "line_id": ln.id,
                    "line_order": ln.line_order,
                    "text": "",
                    "confidence": None,
                    "quality_diagnostic": None,
                    "status": "error",
                    "error": f"Missing crop image: {crop.name if crop is not None else ln.id}",
                }
            )
            continue
        try:
            with Image.open(crop) as im:
                rgb = im.convert("RGB")
        except Exception as exc:
            errors += 1
            page = pages.get(ln.page_id)
            results.append(
                {
                    "sheet_id": page.sheet_id if page else "",
                    "page_id": ln.page_id,
                    "line_id": ln.id,
                    "line_order": ln.line_order,
                    "text": "",
                    "confidence": None,
                    "quality_diagnostic": None,
                    "status": "error",
                    "error": f"Unreadable crop image: {str(exc)[:200]}",
                }
            )
            continue
        batch_lines.append(ln)
        batch_imgs.append(rgb)
        if len(batch_lines) >= effective_batch:
            _flush(batch_lines, batch_imgs)
            batch_lines, batch_imgs = [], []

    if batch_lines:
        _flush(batch_lines, batch_imgs)

    overall_status = (
        "completed"
        if errors == 0
        else ("completed_with_errors" if errors < len(lines) else "failed")
    )
    payload = {
        "schema_version": "1.0",
        "job_id": job.id,
        "status": overall_status,
        "model_id": chosen_model,
        "model_revision": revision,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    summary = import_kaggle_ocr_results(db, job_id=job.id, raw_json_bytes=raw_bytes)

    # Auto-map questions for any affected sheet whose exam has a confirmed paper
    from app.services.scan_events import publish_sheet_event

    sheet_ids = {p.sheet_id for p in pages.values() if p.sheet_id}
    for sid in sheet_ids:
        sheet = db.get(AnswerSheet, sid)
        if sheet is None:
            continue
        paper = (
            db.query(QuestionPaper)
            .filter(QuestionPaper.exam_id == sheet.exam_id, QuestionPaper.is_confirmed.is_(True))
            .order_by(QuestionPaper.created_at.desc())
            .first()
        )
        if paper is not None:
            s_pages = db.query(Page).filter(Page.sheet_id == sid).all()
            s_page_ids = [p.id for p in s_pages]
            p_num_map = {p.id: p.page_number for p in s_pages}
            s_lines = db.query(Line).filter(Line.page_id.in_(s_page_ids)).all() if s_page_ids else []
            map_lines_to_questions(
                db,
                lines=s_lines,
                confirmed_questions=list(db.query(Question).filter(Question.paper_id == paper.id).all()),
                page_number_by_id=p_num_map,
            )
        publish_sheet_event(sid, "ocr_batch_imported", {"job_id": job.id, **summary})

    summary["device"] = device
    summary["gpu_name"] = torch.cuda.get_device_name(0) if device == "cuda" else None
    return summary
