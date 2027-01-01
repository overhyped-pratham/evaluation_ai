"""Line detection, noise filtering, and manual Kaggle TrOCR batch export/import (§11.3, F5–F7, F21)."""
from __future__ import annotations

import hashlib
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from sqlalchemy.orm import Session

from app.core.config import get_settings, load_thresholds_config
from app.db.models import Line, OcrJob, Page
from app.schemas.contracts import OcrBatchResultPayload


PREPROCESSING_VERSION = "1.0"


class OcrBatchImportError(ValueError):
    """Raised when an imported Kaggle OCR result fails contract validation."""


@dataclass
class DetectedLine:
    line_order: int
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1
    crop_path: Path
    ink_ratio: float


def _suppress_axis_lines(binary_inv: np.ndarray, horizontal: bool) -> np.ndarray:
    """Detect long thin straight or gently curved lines along one axis.

    Excludes thick strokes/bars so bold headings and solid regions are preserved.
    """
    h, w = binary_inv.shape
    max_thick = max(6, int(round(min(h, w) * 0.005)))

    if horizontal:
        thick_k = (1, max_thick)
        bridge_k = (11, 3)
        open_k = (max(40, w // 45), 1)
        link_k = (25, 4)
        rem_k = (5, 3)
        min_span = max(80, int(w * 0.18))
        span_stat = cv2.CC_STAT_WIDTH
    else:
        thick_k = (max_thick, 1)
        bridge_k = (3, 11)
        open_k = (1, max(40, h // 35))
        link_k = (4, 25)
        rem_k = (3, 5)
        min_span = max(80, int(h * 0.18))
        span_stat = cv2.CC_STAT_HEIGHT

    thick_mask = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, thick_k))
    thin = cv2.subtract(binary_inv, thick_mask)
    bridged = cv2.dilate(thin, cv2.getStructuringElement(cv2.MORPH_RECT, bridge_k))
    segments = cv2.morphologyEx(bridged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, open_k))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(segments, cv2.getStructuringElement(cv2.MORPH_RECT, link_k)),
        connectivity=8,
    )
    long_mask = np.zeros_like(binary_inv)
    for idx in range(1, num_labels):
        if stats[idx, span_stat] >= min_span:
            long_mask[labels == idx] = 255

    return cv2.bitwise_and(cv2.dilate(segments, cv2.getStructuringElement(cv2.MORPH_RECT, rem_k)), long_mask)


def _remove_ruled_lines_for_detection(binary_inv: np.ndarray) -> np.ndarray:
    """Return a copy of binary_inv with horizontal ruled lines and vertical margin lines removed.

    Used ONLY for line-boundary detection so original ink strokes stay intact in crops sent to TrOCR.
    """
    h_lines = _suppress_axis_lines(binary_inv, horizontal=True)
    v_lines = _suppress_axis_lines(binary_inv, horizontal=False)
    cleaned = cv2.subtract(binary_inv, h_lines)
    return cv2.subtract(cleaned, v_lines)


def _split_span_by_valleys(
    smooth: np.ndarray,
    y0: int,
    y1: int,
    min_height: int,
    min_peak: float,
    min_pitch: int,
) -> list[tuple[int, int, bool, bool]]:
    """Split a coarse vertical span into single text lines at deep projection valleys."""
    if (y1 - y0) < min_height:
        return []

    seg = smooth[y0:y1]
    half_w = max(3, min_pitch // 2)
    peaks: list[int] = []
    for idx in range(len(seg)):
        if seg[idx] < min_peak:
            continue
        lo = max(0, idx - half_w)
        hi = min(len(seg), idx + half_w + 1)
        if seg[idx] >= seg[lo:hi].max():
            if not peaks or (idx - peaks[-1]) >= min_pitch:
                peaks.append(idx)
            elif seg[idx] > seg[peaks[-1]]:
                peaks[-1] = idx

    if len(peaks) <= 1:
        return [(y0, y1, False, False)]

    cuts = [0]
    cur_peak = peaks[0]
    for nxt_peak in peaks[1:]:
        valley = smooth[y0 + cur_peak : y0 + nxt_peak + 1]
        v_min = float(valley.min())
        p_min = float(min(seg[cur_peak], seg[nxt_peak]))
        # Split only across genuine inter-line valleys (not intra-line ascender shoulders)
        if v_min <= 0.25 * p_min:
            tol = v_min + max(2.0, 0.05 * (p_min - v_min))
            floor_indices = np.where(valley <= tol)[0]
            cuts.append(cur_peak + int(np.median(floor_indices)))
            cur_peak = nxt_peak
        elif seg[nxt_peak] > seg[cur_peak]:
            cur_peak = nxt_peak
    cuts.append(y1 - y0)

    spans: list[tuple[int, int, bool, bool]] = []
    for idx in range(len(cuts) - 1):
        cy0 = y0 + cuts[idx]
        cy1 = y0 + cuts[idx + 1]
        spans.append((cy0, cy1, idx > 0, idx < len(cuts) - 2))
    return spans


def _tight_x_bounds(col_sums: np.ndarray, page_width: int) -> tuple[int, int] | None:
    """Compute [x0, x1] around band ink while dropping tiny isolated outer-edge border stubs."""
    nz = np.where(col_sums > 0)[0]
    if nz.size == 0:
        return None

    gap_thresh = max(30, int(page_width * 0.04))
    clusters: list[tuple[int, int, int]] = []
    start = int(nz[0])
    prev = int(nz[0])
    for col in nz[1:]:
        col_i = int(col)
        if col_i - prev > gap_thresh:
            clusters.append((start, prev, int(col_sums[start : prev + 1].sum())))
            start = col_i
        prev = col_i
    clusters.append((start, prev, int(col_sums[start : prev + 1].sum())))

    total_ink = sum(c[2] for c in clusters)
    edge_band = max(35, int(page_width * 0.02))
    edge_gap = max(60, int(page_width * 0.05))
    max_stub_ink = max(120, int(total_ink * 0.01))

    if (
        len(clusters) > 1
        and clusters[0][1] < edge_band
        and (clusters[1][0] - clusters[0][1]) > edge_gap
        and clusters[0][2] < max_stub_ink
    ):
        clusters.pop(0)
    if (
        len(clusters) > 1
        and clusters[-1][0] > (page_width - edge_band)
        and (clusters[-1][0] - clusters[-2][1]) > edge_gap
        and clusters[-1][2] < max_stub_ink
    ):
        clusters.pop(-1)

    return clusters[0][0], clusters[-1][1]


def detect_and_crop_lines(page_image_path: Path, crops_dir: Path, line_prefix: str) -> list[DetectedLine]:
    """Detect horizontal text lines via projection profile with ruled-line suppression (F5, F7)."""
    cfg = load_thresholds_config()["ocr_line_detection"]
    min_width = int(cfg["min_line_width_px"])
    min_height = int(cfg["min_line_height_px"])
    min_ink = float(cfg["min_ink_ratio"])

    img = cv2.imread(str(page_image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read page image: {page_image_path}")

    _, binary_inv = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    text_mask = _remove_ruled_lines_for_detection(binary_inv)

    # Lightly remove isolated 1px dust speckles without merging adjacent text lines
    speckle_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    text_mask = cv2.morphologyEx(text_mask, cv2.MORPH_OPEN, speckle_kernel, iterations=1)

    h, w = img.shape
    row_sums = (text_mask > 0).sum(axis=1).astype(np.float32)
    smooth = np.convolve(row_sums, np.ones(7, dtype=np.float32) / 7.0, mode="same") if h >= 7 else row_sums
    max_row = float(smooth.max()) if smooth.size else 0.0
    floor_thresh = max(3.0, w * 0.006, max_row * 0.025)

    coarse_spans: list[tuple[int, int]] = []
    in_line = False
    start_y = 0
    for y, count in enumerate(smooth):
        if count >= floor_thresh and not in_line:
            in_line = True
            start_y = y
        elif count < floor_thresh and in_line:
            in_line = False
            coarse_spans.append((start_y, y))
    if in_line:
        coarse_spans.append((start_y, h))

    min_pitch = max(int(min_height * 1.8), int(h * 0.02))
    min_peak = max(floor_thresh * 1.8, w * 0.01)
    spans: list[tuple[int, int, bool, bool]] = []
    for y0, y1 in coarse_spans:
        spans.extend(_split_span_by_valleys(smooth, y0, y1, min_height, min_peak, min_pitch))

    crops_dir.mkdir(parents=True, exist_ok=True)
    detected: list[DetectedLine] = []
    pad_x = 12
    order = 1

    for y0, y1, top_split, bot_split in spans:
        if (y1 - y0) < min_height:
            continue
        band = text_mask[y0:y1, :]
        col_sums = (band > 0).sum(axis=0)
        bounds = _tight_x_bounds(col_sums, w)
        if bounds is None:
            continue
        x0 = max(0, bounds[0] - pad_x)
        x1 = min(w, bounds[1] + pad_x)
        if (x1 - x0) < min_width:
            continue

        py_top = 8 if top_split else 10
        py_bot = 8 if bot_split else 10
        ry0 = max(0, y0 - py_top)
        ry1 = min(h, y1 + py_bot)
        crop_bin = text_mask[ry0:ry1, x0:x1]
        ink_ratio = float(np.count_nonzero(crop_bin) / max(crop_bin.size, 1))
        if ink_ratio < min_ink:
            continue

        active_col_frac = float(np.count_nonzero(col_sums[x0:x1] > 0) / max(x1 - x0, 1))
        num_cc, _, stats_cc, _ = cv2.connectedComponentsWithStats(band[:, x0:x1], connectivity=8)
        max_cc_w = int(stats_cc[1:, cv2.CC_STAT_WIDTH].max()) if num_cc > 1 else 0
        # Reject dot-matrix perforations and ultra-sparse full-width noise artifacts
        if max_cc_w <= 18 and active_col_frac < 0.22:
            continue
        if (x1 - x0) > (w * 0.25) and active_col_frac < 0.12:
            continue

        crop_path = crops_dir / f"{line_prefix}_line_{order:03d}.png"
        cv2.imwrite(str(crop_path), img[ry0:ry1, x0:x1])
        detected.append(
            DetectedLine(
                line_order=order,
                bbox=(x0, ry0, x1, ry1),
                crop_path=crop_path,
                ink_ratio=round(ink_ratio, 4),
            )
        )
        order += 1

    return detected


def _encode_png(image: np.ndarray, max_width: int = 1600) -> bytes:
    """Resize down proportionally for snappy UI display and PNG-encode."""
    h, w = image.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        image = cv2.resize(image, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Failed to encode OpenCV proof image as PNG.")
    return buf.tobytes()


def render_line_detection_overlay(
    processed_image_path: Path,
    lines: list[tuple[int, list[int]]],
    max_width: int = 1600,
) -> bytes:
    """Draw OpenCV bounding boxes and line-order badges over the processed page image."""
    gray = cv2.imread(str(processed_image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read processed image: {processed_image_path}")

    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) * 0.0025)))
    font_scale = max(0.8, w / 2200.0)
    font_thick = max(2, int(round(font_scale * 2)))

    palette = [
        (34, 150, 74),   # emerald green (BGR)
        (196, 102, 22),  # cobalt blue
        (28, 120, 214),  # amber-orange
    ]
    for order, bbox in lines:
        if len(bbox) != 4:
            continue
        x0, y0, x1, y1 = (int(v) for v in bbox)
        color = palette[(order - 1) % len(palette)]
        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness=thickness)
        label = f"L{order}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick)
        bx0 = max(0, x0)
        by1 = max(th + 8, y0)
        by0 = max(0, by1 - th - 10)
        bx1 = min(w, bx0 + tw + 14)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), color, thickness=-1)
        cv2.putText(
            canvas,
            label,
            (bx0 + 6, by1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            font_thick,
            cv2.LINE_AA,
        )

    return _encode_png(canvas, max_width=max_width)


def render_ruled_line_mask_proof(
    processed_image_path: Path,
    max_width: int = 1600,
) -> tuple[bytes, int]:
    """Render white canvas with kept text ink (black) and suppressed ruled lines (red)."""
    gray = cv2.imread(str(processed_image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Could not read processed image: {processed_image_path}")

    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    h_lines = _suppress_axis_lines(binary_inv, horizontal=True)
    v_lines = _suppress_axis_lines(binary_inv, horizontal=False)
    ruled = cv2.bitwise_or(h_lines, v_lines)
    removed_mask = cv2.bitwise_and(binary_inv, ruled)
    cleaned = cv2.subtract(binary_inv, ruled)
    speckle_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    text_mask = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, speckle_kernel, iterations=1)

    canvas = np.full((gray.shape[0], gray.shape[1], 3), 255, dtype=np.uint8)
    canvas[text_mask > 0] = (24, 24, 28)
    canvas[removed_mask > 0] = (52, 52, 224)  # red in BGR
    removed_pixels = int(np.count_nonzero(removed_mask))
    return _encode_png(canvas, max_width=max_width), removed_pixels


def count_ruled_line_pixels(processed_image_path: Path) -> int:
    """Count ink pixels suppressed by ruled-line detection for OpenCV metrics."""
    gray = cv2.imread(str(processed_image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return 0
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ruled = cv2.bitwise_or(
        _suppress_axis_lines(binary_inv, horizontal=True),
        _suppress_axis_lines(binary_inv, horizontal=False),
    )
    return int(np.count_nonzero(cv2.bitwise_and(binary_inv, ruled)))


@lru_cache(maxsize=256)
def _cached_diagram_regions(
    processed_path_str: str,
    mtime_ns: int,
    min_area_ratio: float,
    max_area_ratio: float,
) -> tuple[dict[str, object], ...]:
    gray = cv2.imread(processed_path_str, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return ()
    orig_h, orig_w = gray.shape[:2]
    scale = 1.0
    if orig_w > 1000:
        scale = 1000.0 / float(orig_w)
        gray = cv2.resize(
            gray,
            (1000, max(1, int(round(orig_h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    h, w = gray.shape[:2]
    page_area = float(h * w)
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(binary_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    inv_scale = 1.0 / scale
    regions: list[dict[str, object]] = []
    for cnt in sorted(contours, key=lambda c: cv2.boundingRect(c)[1]):
        area = cv2.contourArea(cnt)
        ratio = area / max(page_area, 1.0)
        if ratio < min_area_ratio or ratio > max_area_ratio:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        obw = int(round(bw * inv_scale))
        obh = int(round(bh * inv_scale))
        if obw < 90 or obh < 70:
            continue
        aspect = obw / max(obh, 1)
        if aspect > 7.0 or aspect < 0.14:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
        verts = len(approx)
        if verts < 4:
            continue
        rect_area = max(float(bw * bh), 1.0)
        extent = area / rect_area
        if extent > 0.92 and ratio > 0.15:
            continue
        label = "diagram"
        if verts == 4:
            label = "shape_box"
        elif verts >= 6:
            label = "shape_oval"
        ox0 = int(round(x * inv_scale))
        oy0 = int(round(y * inv_scale))
        regions.append(
            {
                "id": f"diag_{len(regions) + 1:02d}",
                "bbox": [ox0, oy0, min(orig_w, ox0 + obw), min(orig_h, oy0 + obh)],
                "shape": label,
                "vertices": int(verts),
            }
        )
        if len(regions) >= 12:
            break
    return tuple(regions)


def detect_diagram_regions(
    processed_image_path: Path,
    min_area_ratio: float = 0.008,
    max_area_ratio: float = 0.45,
) -> list[dict[str, object]]:
    """Detect enclosed non-text geometric diagram/box regions using OpenCV contours.

    Coordinates are returned in the processed image coordinate space so callers
    can offset them onto the original full page just like line bboxes.
    """
    sidecar = processed_image_path.parent / f"{processed_image_path.stem}_diagrams.json"
    if sidecar.exists():
        try:
            return json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception:
            pass
    mtime_ns = processed_image_path.stat().st_mtime_ns
    result = [
        dict(r)
        for r in _cached_diagram_regions(
            str(processed_image_path), mtime_ns, min_area_ratio, max_area_ratio
        )
    ]
    try:
        sidecar.write_text(json.dumps(result), encoding="utf-8")
    except Exception:
        pass
    return result


def export_kaggle_ocr_batch(db: Session, exam_id: str, lines: list[Line]) -> OcrJob:
    """Create a versioned ZIP package containing manifest.json and line image crops (§11.3 A)."""
    if not lines:
        raise ValueError("No lines available to export for Kaggle OCR batch.")

    settings = get_settings()
    job = OcrJob(
        exam_id=exam_id,
        status="queued",
        expected_line_ids_json=json.dumps([line.id for line in lines]),
    )
    db.add(job)
    db.flush()

    batch_dir = settings.storage_dir / "ocr_batches" / job.id
    batch_dir.mkdir(parents=True, exist_ok=True)
    zip_path = batch_dir / f"ocr_job_{job.id}.zip"

    manifest_items = []
    # Cache sheet lookups
    page_cache: dict[str, Page] = {}
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for line in lines:
            page = page_cache.get(line.page_id)
            if page is None:
                page = db.get(Page, line.page_id)
                if page is None:
                    raise ValueError(f"Page {line.page_id} not found for line {line.id}.")
                page_cache[line.page_id] = page

            if not line.crop_path or not Path(line.crop_path).exists():
                raise ValueError(f"Missing crop image for line {line.id}.")

            rel_image_path = f"images/{page.sheet_id}_{page.id}_{line.id}.png"
            zf.write(line.crop_path, arcname=rel_image_path)
            manifest_items.append(
                {
                    "sheet_id": page.sheet_id,
                    "page_id": page.id,
                    "page_number": page.page_number,
                    "line_id": line.id,
                    "line_order": line.line_order,
                    "bbox": json.loads(line.bbox_json),
                    "image_path": rel_image_path,
                    "language_hint": line.language,
                    "preprocessing_version": PREPROCESSING_VERSION,
                }
            )

        manifest = {
            "schema_version": "1.0",
            "job_id": job.id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "preprocessing_version": PREPROCESSING_VERSION,
            "items": manifest_items,
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2))

    sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    job.package_path = str(zip_path)
    job.package_sha256 = sha256
    job.status = "prepared_for_kaggle"
    db.commit()
    db.refresh(job)
    return job


def import_kaggle_ocr_results(
    db: Session,
    job_id: str,
    raw_json_bytes: bytes,
) -> dict[str, int | str | list[str]]:
    """Validate and idempotently import ocr_results.json from Kaggle (§11.3 C–E)."""
    max_bytes = int(load_thresholds_config()["upload"]["allowed_ocr_import_max_mb"]) * 1024 * 1024
    if len(raw_json_bytes) > max_bytes:
        raise OcrBatchImportError("OCR result JSON exceeds maximum allowed size.")

    job = db.get(OcrJob, job_id)
    if job is None:
        raise OcrBatchImportError(f"OCR job '{job_id}' not found.")

    try:
        parsed = json.loads(raw_json_bytes.decode("utf-8"))
        payload = OcrBatchResultPayload.model_validate(parsed)
    except Exception as exc:
        raise OcrBatchImportError(f"Invalid OCR result payload: {exc}") from exc

    if payload.job_id != job.id:
        raise OcrBatchImportError(
            f"Job ID mismatch: expected '{job.id}', got '{payload.job_id}'."
        )

    expected_ids = set(json.loads(job.expected_line_ids_json))
    seen_ids: set[str] = set()
    duplicates: list[str] = []
    unexpected: list[str] = []

    for item in payload.results:
        if item.line_id in seen_ids:
            duplicates.append(item.line_id)
        seen_ids.add(item.line_id)
        if item.line_id not in expected_ids:
            unexpected.append(item.line_id)

    if duplicates:
        raise OcrBatchImportError(f"Duplicate line_ids in OCR result: {sorted(set(duplicates))}")
    if unexpected:
        raise OcrBatchImportError(f"Unexpected line_ids in OCR result: {sorted(unexpected)}")

    missing = sorted(expected_ids - seen_ids)
    low_conf_threshold = float(load_thresholds_config()["ocr_line_detection"]["low_confidence_threshold"])

    settings = get_settings()
    raw_dir = settings.storage_dir / "ocr_batches" / job.id
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_result_path = raw_dir / "ocr_results.json"
    raw_result_path.write_bytes(raw_json_bytes)

    job.status = "processing_result"
    job.model_id = payload.model_id
    job.model_revision = payload.model_revision
    job.raw_result_path = str(raw_result_path)

    from app.db.models import Mark

    succeeded = 0
    failed = 0
    invalidated_marks: list[str] = []
    for item in payload.results:
        line = db.get(Line, item.line_id)
        if line is None:
            continue
        # Verify sheet/page identifiers match the stored record
        page = db.get(Page, line.page_id)
        if page is None or page.id != item.page_id or page.sheet_id != item.sheet_id:
            raise OcrBatchImportError(
                f"Identifier mismatch for line '{item.line_id}'."
            )

        text_changed = (line.text or "") != (item.text or "")
        if text_changed and item.status == "success" and line.question_id:
            marks = (
                db.query(Mark)
                .filter(Mark.sheet_id == page.sheet_id, Mark.question_id == line.question_id)
                .all()
            )
            for mark in marks:
                if mark.status in ("ai_proposed", "teacher_edited", "teacher_approved"):
                    mark.status = "stale_regrade_required"
                    mark.validation_status = "needs_regrade"
                    invalidated_marks.append(mark.id)

        line.text = item.text
        line.confidence = item.confidence
        line.quality_diagnostic = item.quality_diagnostic
        if item.status == "success":
            line.ocr_status = "completed"
            line.ocr_error = None
            line.needs_review = (
                item.confidence is not None and item.confidence < low_conf_threshold
            ) or (not item.text.strip())
            succeeded += 1
        else:
            line.ocr_status = "failed"
            line.ocr_error = item.error or "Unknown OCR failure"
            line.needs_review = True
            failed += 1

    # Mark missing expected lines as visibly failed/pending review rather than dropping them
    for missing_id in missing:
        line = db.get(Line, missing_id)
        if line is not None:
            line.ocr_status = "missing_from_batch"
            line.ocr_error = "Line ID missing from imported Kaggle OCR output."
            line.needs_review = True

    if failed == 0 and not missing and payload.status == "completed":
        job.status = "completed"
    elif succeeded > 0:
        job.status = "partially_completed"
    else:
        job.status = "failed"
        job.error_message = "No lines completed successfully."

    db.commit()
    summary: dict[str, int | str | list[str]] = {
        "job_id": job.id,
        "status": job.status,
        "succeeded": succeeded,
        "failed": failed,
        "missing_line_ids": missing,
    }
    if invalidated_marks:
        summary["invalidated_mark_count"] = len(set(invalidated_marks))
    return summary
