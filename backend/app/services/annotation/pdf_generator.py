"""Multi-page annotated PDF generator using Pillow (zero AGPLv3 dependency).

Uses pypdfium2 + Pillow instead of PyMuPDF in compliance with docs/REPOSITORY_EVALUATION.md,
preserving exact original page order, pixel aspect ratio, readability, and handwriting.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image


def generate_annotated_pdf(
    page_image_paths: list[Path],
    output_pdf_path: Path,
    dpi: float = 150.0,
) -> tuple[Path, str]:
    """Combine ordered annotated RGB page images into a multi-page PDF and return (path, sha256)."""
    if not page_image_paths:
        raise ValueError("Cannot generate annotated PDF with zero pages.")

    loaded: list[Image.Image] = []
    try:
        for p in page_image_paths:
            if not p.exists():
                raise FileNotFoundError(f"Annotated page image missing: {p}")
            img = Image.open(p).convert("RGB")
            loaded.append(img)

        output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
        first, rest = loaded[0], loaded[1:]
        first.save(
            str(output_pdf_path),
            format="PDF",
            resolution=dpi,
            save_all=True,
            append_images=rest,
        )
    finally:
        for img in loaded:
            img.close()

    sha256 = hashlib.sha256(output_pdf_path.read_bytes()).hexdigest()
    return output_pdf_path, sha256
