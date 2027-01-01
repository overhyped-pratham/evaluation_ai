"""Page preprocessing, deskew correction, and quality scoring (F3, F4)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import load_thresholds_config


@dataclass
class PagePreprocessResult:
    processed_path: Path
    skew_angle_deg: float
    blur_variance: float
    contrast_stddev: float
    ink_ratio: float
    quality_score: float
    is_poor_quality: bool
    quality_flags: list[str]


def estimate_skew_angle(binary_inv: np.ndarray) -> float:
    """Estimate document skew angle in degrees via horizontal projection-profile variance.

    Unlike minAreaRect over raw page ink (which falsely tilts perfectly straight pages
    whenever line lengths or margins are asymmetric), maximizing row-sum variance locks
    directly onto text baselines and ruled lines — returning ~0.0 deg on straight scans
    and recovering genuine tilt accurately.
    """
    if np.count_nonzero(binary_inv) < 100:
        return 0.0

    h, w = binary_inv.shape[:2]
    # Downscale to ~700px max dimension for fast, noise-resistant angle search
    scale = min(1.0, 700.0 / max(h, w, 1))
    small = (
        cv2.resize(binary_inv, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else binary_inv
    )
    sh, sw = small.shape[:2]
    center = (sw / 2.0, sh / 2.0)

    def _score_angle(angle_deg: float) -> float:
        if abs(angle_deg) < 1e-6:
            rot = small
        else:
            mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
            rot = cv2.warpAffine(small, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sums = rot.sum(axis=1, dtype=np.float64)
        # Variance of row sums peaks sharply when lines/baselines are perfectly horizontal
        return float(np.var(row_sums))

    # Coarse search in [-10, +10] degrees at 0.5 deg step
    coarse_angles = [round(-10.0 + 0.5 * i, 2) for i in range(41)]
    best_angle = max(coarse_angles, key=_score_angle)

    # Fine search around best coarse angle at 0.1 deg step
    fine_angles = [round(best_angle - 0.5 + 0.1 * i, 2) for i in range(11)]
    best_angle = max(fine_angles, key=_score_angle)

    # Avoid introducing micro-rotation if the page is already straight
    zero_score = _score_angle(0.0)
    best_score = _score_angle(best_angle)
    if abs(best_angle) <= 0.6 and best_score <= zero_score * 1.03:
        return 0.0

    return float(np.clip(best_angle, -10.0, 10.0))


def normalize_illumination(image: np.ndarray) -> np.ndarray:
    """Remove shadows and uneven background lighting from photographed answer sheets."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    dilated = cv2.dilate(gray, np.ones((7, 7), np.uint8))
    bg = cv2.medianBlur(dilated, 21)
    diff = 255 - cv2.absdiff(gray, bg)
    return cv2.normalize(diff, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8UC1)


def deskew_image(image: np.ndarray, angle_deg: float) -> np.ndarray:
    if abs(angle_deg) < 0.15:
        return image
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def preprocess_page(input_path: Path, output_path: Path) -> PagePreprocessResult:
    """Run grayscale -> threshold -> deskew -> margin crop -> quality check."""
    cfg = load_thresholds_config()["page_processing"]
    img = cv2.imread(str(input_path))
    if img is None:
        raise ValueError(f"Could not read image at {input_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Quality metrics before aggressive thresholding
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_stddev = float(gray.std())

    # Adaptive / Otsu binary inverse for deskew & ink ratio
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_ratio = float(np.count_nonzero(binary_inv) / max(binary_inv.size, 1))

    skew_angle = estimate_skew_angle(binary_inv)
    deskewed = deskew_image(gray, skew_angle)

    # Light margin crop around foreground content
    _, deskew_bin = cv2.threshold(deskewed, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(deskew_bin > 0))
    if coords.size > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        pad = 16
        y0 = max(0, int(y0) - pad)
        x0 = max(0, int(x0) - pad)
        y1 = min(deskewed.shape[0], int(y1) + pad)
        x1 = min(deskewed.shape[1], int(x1) + pad)
        cropped = deskewed[y0:y1, x0:x1]
    else:
        cropped = deskewed

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cropped)

    flags: list[str] = []
    if ink_ratio < float(cfg["blank_page_ink_ratio_threshold"]):
        flags.append("blank_or_low_ink")
    if blur_variance < float(cfg["min_blur_variance"]):
        flags.append("blurry")
    if contrast_stddev < float(cfg["min_contrast_stddev"]):
        flags.append("low_contrast")

    # Heuristic quality score in [0, 1] (separate from OCR confidence)
    blur_score = min(1.0, blur_variance / max(float(cfg["min_blur_variance"]) * 2.0, 1.0))
    contrast_score = min(1.0, contrast_stddev / max(float(cfg["min_contrast_stddev"]) * 2.5, 1.0))
    ink_score = 0.0 if ink_ratio < float(cfg["blank_page_ink_ratio_threshold"]) else 1.0
    quality_score = round(0.45 * blur_score + 0.35 * contrast_score + 0.20 * ink_score, 3)

    return PagePreprocessResult(
        processed_path=output_path,
        skew_angle_deg=round(skew_angle, 2),
        blur_variance=round(blur_variance, 2),
        contrast_stddev=round(contrast_stddev, 2),
        ink_ratio=round(ink_ratio, 5),
        quality_score=quality_score,
        is_poor_quality=len(flags) > 0,
        quality_flags=flags,
    )


def compute_page_diagnostics(raw_path: Path, processed_path: Path | None) -> dict[str, Any]:
    """Compute live OpenCV image metrics for proving preprocessing ran on a page."""
    cfg = load_thresholds_config()["page_processing"]
    raw_img = cv2.imread(str(raw_path))
    if raw_img is None:
        raise ValueError(f"Could not read raw image at {raw_path}")

    gray = cv2.cvtColor(raw_img, cv2.COLOR_BGR2GRAY)
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_stddev = float(gray.std())
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_ratio = float(np.count_nonzero(binary_inv) / max(binary_inv.size, 1))
    raw_h, raw_w = gray.shape[:2]

    proc_dims: list[int] | None = None
    if processed_path and processed_path.exists():
        proc_img = cv2.imread(str(processed_path), cv2.IMREAD_GRAYSCALE)
        if proc_img is not None:
            proc_dims = [int(proc_img.shape[1]), int(proc_img.shape[0])]

    return {
        "opencv_version": cv2.__version__,
        "raw_dimensions": [int(raw_w), int(raw_h)],
        "processed_dimensions": proc_dims,
        "blur_variance": round(blur_variance, 2),
        "contrast_stddev": round(contrast_stddev, 2),
        "ink_ratio": round(ink_ratio, 5),
        "thresholds": {
            "min_blur_variance": float(cfg["min_blur_variance"]),
            "min_contrast_stddev": float(cfg["min_contrast_stddev"]),
            "blank_page_ink_ratio_threshold": float(cfg["blank_page_ink_ratio_threshold"]),
        },
    }


@lru_cache(maxsize=256)
def _cached_crop_transform(raw_path_str: str, mtime_ns: int, skew_key: float) -> dict[str, Any]:
    raw_img = cv2.imread(raw_path_str, cv2.IMREAD_GRAYSCALE)
    if raw_img is None:
        raise ValueError(f"Could not read raw image at {raw_path_str}")
    h, w = raw_img.shape[:2]
    deskewed = deskew_image(raw_img, skew_key)
    _, deskew_bin = cv2.threshold(deskewed, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(deskew_bin > 0))
    if coords.size > 0:
        y0, x0 = coords.min(axis=0)
        y1, x1 = coords.max(axis=0)
        pad = 16
        oy = max(0, int(y0) - pad)
        ox = max(0, int(x0) - pad)
        cy1 = min(h, int(y1) + pad)
        cx1 = min(w, int(x1) + pad)
        proc_w = cx1 - ox
        proc_h = cy1 - oy
    else:
        ox, oy = 0, 0
        proc_w, proc_h = w, h

    return {
        "raw_width": int(w),
        "raw_height": int(h),
        "offset_x": int(ox),
        "offset_y": int(oy),
        "processed_width": int(proc_w),
        "processed_height": int(proc_h),
        "skew_angle_deg": float(skew_key),
    }


def compute_crop_transform(raw_path: Path, skew_angle_deg: float = 0.0) -> dict[str, Any]:
    """Return exact (ox, oy) crop offset and full dimensions aligning processed bboxes to original page."""
    sidecar = raw_path.parent / f"{raw_path.stem}_transform.json"
    skew_key = round(float(skew_angle_deg or 0.0), 3)
    if sidecar.exists():
        try:
            cached = json.loads(sidecar.read_text(encoding="utf-8"))
            if cached.get("skew_angle_deg") == skew_key:
                return cached
        except Exception:
            pass
    mtime_ns = raw_path.stat().st_mtime_ns
    result = dict(_cached_crop_transform(str(raw_path), mtime_ns, skew_key))
    try:
        sidecar.write_text(json.dumps(result), encoding="utf-8")
    except Exception:
        pass
    return result


def render_aligned_color_page(raw_path: Path, skew_angle_deg: float = 0.0, max_width: int = 1800) -> bytes:
    """Return original full-color answer sheet (deskewed only if needed) preserving original layout & ink."""
    img = cv2.imread(str(raw_path))
    if img is None:
        raise ValueError(f"Could not read raw image at {raw_path}")
    if abs(skew_angle_deg) >= 0.15:
        img = deskew_image(img, skew_angle_deg)
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img = cv2.resize(img, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise ValueError("Failed to encode aligned color page.")
    return buf.tobytes()
