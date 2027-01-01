"""Document ingestion and PDF/image page splitting (F1, F2)."""
from __future__ import annotations

import re
import uuid
from pathlib import Path

from app.core.config import get_settings, load_thresholds_config


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class DocumentValidationError(ValueError):
    """Raised when an uploaded file violates type, size, or safety checks."""


def sanitize_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return cleaned or f"upload_{uuid.uuid4().hex[:8]}"


def validate_upload(filename: str, size_bytes: int) -> str:
    thresholds = load_thresholds_config()["upload"]
    allowed_exts = {ext.lower() for ext in thresholds["allowed_extensions"]}
    max_bytes = int(thresholds["max_file_size_mb"]) * 1024 * 1024

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in allowed_exts:
        raise DocumentValidationError(
            f"Unsupported file type '{ext}'. Allowed: {sorted(allowed_exts)}"
        )
    if size_bytes <= 0:
        raise DocumentValidationError("Uploaded file is empty.")
    if size_bytes > max_bytes:
        raise DocumentValidationError(
            f"File exceeds maximum allowed size of {thresholds['max_file_size_mb']} MB."
        )
    return safe_name


def save_uploaded_file(subdir: str, filename: str, content: bytes) -> Path:
    safe_name = validate_upload(filename, len(content))
    settings = get_settings()
    storage_root = settings.storage_dir.resolve()
    target_dir = (storage_root / subdir).resolve()
    # Prevent path traversal outside storage_dir
    try:
        in_storage = target_dir.is_relative_to(storage_root)
    except AttributeError:
        try:
            target_dir.relative_to(storage_root)
            in_storage = True
        except ValueError:
            in_storage = False
    if not in_storage:
        raise DocumentValidationError("Invalid storage subdirectory.")
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    target_path.write_bytes(content)
    return target_path


def split_document_to_pages(source_path: Path, output_dir: Path, dpi: int | None = None) -> list[Path]:
    """Split a PDF into 300 DPI PNG pages (or copy/save a single image)."""
    if dpi is None:
        dpi = int(load_thresholds_config()["page_processing"]["pdf_render_dpi"])

    output_dir.mkdir(parents=True, exist_ok=True)
    ext = source_path.suffix.lower()

    if ext == ".pdf":
        import pypdfium2 as pdfium  # Apache-2.0 / BSD-3 (replaces AGPLv3 PyMuPDF)

        page_paths: list[Path] = []
        pdf = pdfium.PdfDocument(str(source_path))
        try:
            page_count = len(pdf)
            if page_count == 0:
                raise DocumentValidationError("PDF contains zero pages.")
            scale = dpi / 72.0
            for idx in range(page_count):
                page = pdf[idx]
                bitmap = page.render(scale=scale)
                pil_image = bitmap.to_pil()
                out_path = output_dir / f"page_{idx + 1:03d}.png"
                pil_image.convert("RGB").save(out_path, format="PNG")
                page_paths.append(out_path)
        finally:
            pdf.close()
        return page_paths

    # Single image upload
    from PIL import Image

    out_path = output_dir / "page_001.png"
    with Image.open(source_path) as img:
        img.convert("RGB").save(out_path, format="PNG")
    return [out_path]
