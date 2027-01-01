"""Generate realistic handwritten-style Physics question paper and student answer sheet PDFs.

Uses installed Windows handwriting fonts (Segoe Print / Ink Free) with subtle
baseline wobble, ink-tone variation, ruled notebook paper, and red margin lines.
Designed for clean visual readability AND accurate OpenCV line detection + TrOCR OCR.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(r"e:\evalai\data\samples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# High-res A4-like canvas (~150 DPI)
PAGE_W = 1240
PAGE_H = 1754
LEFT_MARGIN = 155
RIGHT_MARGIN = 80
TOP_START = 140
LINE_SPACING = 66  # Wide spacing keeps OpenCV line detection clean and unambiguous


def _find_font(candidates: Sequence[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fonts_dir = Path(r"C:\Windows\Fonts")
    for name in candidates:
        fp = fonts_dir / name
        if fp.exists():
            return ImageFont.truetype(str(fp), size=size)
    return ImageFont.load_default()


def _make_ruled_paper(rng: random.Random, paper_tint: tuple[int, int, int] = (252, 249, 241)) -> Image.Image:
    """Create a realistic slightly textured ruled notebook page with red left margin."""
    arr = np.empty((PAGE_H, PAGE_W, 3), dtype=np.uint8)
    arr[..., 0] = paper_tint[0]
    arr[..., 1] = paper_tint[1]
    arr[..., 2] = paper_tint[2]
    # Very gentle paper grain so background stays clean for OpenCV Otsu thresholding
    noise = np.random.default_rng(rng.randint(0, 1_000_000)).integers(-3, 4, size=(PAGE_H, PAGE_W, 1))
    arr = np.clip(arr.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Top header double red rule
    draw.line([(0, TOP_START - 24), (PAGE_W, TOP_START - 24)], fill=(214, 152, 152), width=2)
    draw.line([(0, TOP_START - 18), (PAGE_W, TOP_START - 18)], fill=(214, 152, 152), width=1)

    # Horizontal light-blue ruled lines
    y = TOP_START + 44
    while y < PAGE_H - 95:
        draw.line([(0, y), (PAGE_W, y)], fill=(192, 212, 232), width=1)
        y += LINE_SPACING

    # Vertical double red margin line
    draw.line([(LEFT_MARGIN - 24, 0), (LEFT_MARGIN - 24, PAGE_H)], fill=(214, 152, 152), width=2)
    draw.line([(LEFT_MARGIN - 18, 0), (LEFT_MARGIN - 18, PAGE_H)], fill=(214, 152, 152), width=1)

    return img


def _draw_handwritten_line(
    img: Image.Image,
    text: str,
    x_start: int,
    y_base: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ink_rgb: tuple[int, int, int],
    rng: random.Random,
    underline: bool = False,
) -> None:
    """Draw a single line word-by-word with subtle human wobble and ink shade variation."""
    if not text.strip():
        return
    draw = ImageDraw.Draw(img)
    x = float(x_start + rng.uniform(-2.0, 2.5))
    start_x = x

    words = text.split(" ")
    ascent, _descent = font.getmetrics() if hasattr(font, "getmetrics") else (30, 8)
    baseline_y = y_base + ascent
    for word in words:
        if not word:
            x += 12
            continue
        # Subtle ink density variation per word
        shade = rng.randint(-12, 14)
        color = tuple(max(0, min(255, c + shade)) for c in ink_rgb)
        dy = rng.uniform(-1.4, 1.4)

        # Render word on a transparent tile anchored at a fixed baseline so words never float
        bbox = draw.textbbox((0, 0), word, font=font)
        tw = max(4, bbox[2] - bbox[0] + 12)
        th = max(4, ascent + 26)
        tile = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        tdraw = ImageDraw.Draw(tile)
        tdraw.text((5 - bbox[0], 6), word, font=font, fill=(*color, 245))
        angle = rng.uniform(-0.55, 0.55)
        rotated = tile.rotate(angle, resample=Image.BICUBIC, expand=True)

        img.paste(rotated, (int(round(x)), int(round(baseline_y - ascent - 6 + dy))), rotated)
        # Advance cursor cleanly so words never collide
        x += (bbox[2] - bbox[0]) + rng.uniform(12.0, 15.5)

    if underline:
        uy = y_base + 40
        draw.line([(start_x, uy), (x - 8, uy + rng.uniform(-1.0, 1.0))], fill=ink_rgb, width=2)


def _render_document(
    pages_spec: list[list[tuple[str, str]]],
    font_body: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    font_heading: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    ink_rgb: tuple[int, int, int],
    paper_tint: tuple[int, int, int],
    footer_prefix: str,
    seed: int,
) -> list[Image.Image]:
    rng = random.Random(seed)
    rendered: list[Image.Image] = []
    total = len(pages_spec)

    for p_idx, lines in enumerate(pages_spec, start=1):
        img = _make_ruled_paper(rng, paper_tint=paper_tint)
        y = TOP_START + 2
        for kind, text in lines:
            if kind == "blank":
                y += LINE_SPACING
                continue
            if kind == "title":
                _draw_handwritten_line(img, text, LEFT_MARGIN, y - 4, font_heading, ink_rgb, rng, underline=True)
            elif kind == "heading":
                _draw_handwritten_line(img, text, LEFT_MARGIN, y, font_heading, ink_rgb, rng, underline=True)
            elif kind == "meta":
                _draw_handwritten_line(img, text, LEFT_MARGIN, y, font_body, ink_rgb, rng)
            else:
                indent = 18 if kind == "indent" else 0
                _draw_handwritten_line(img, text, LEFT_MARGIN + indent, y, font_body, ink_rgb, rng)
            y += LINE_SPACING

        # Subtle footer (well inside right margin)
        footer_text = f"{footer_prefix}  Page {p_idx} of {total}"
        _draw_handwritten_line(img, footer_text, PAGE_W - 500, PAGE_H - 72, font_body, (90, 96, 118), rng)
        rendered.append(img)

    return rendered


def main() -> None:
    # Slightly different handwriting fonts for Question Paper (teacher) vs Answer Sheet (student)
    qp_body = _find_font(["segoepr.ttf", "Inkfree.ttf", "comic.ttf"], size=28)
    qp_head = _find_font(["segoeprb.ttf", "segoepr.ttf", "comicbd.ttf"], size=31)
    ans_body = _find_font(["Inkfree.ttf", "segoepr.ttf", "LHANDW.TTF"], size=32)
    ans_head = _find_font(["segoeprb.ttf", "Inkfree.ttf"], size=31)

    # ---------- 1. Handwritten Question Paper (30 Marks, 9 Questions) ----------
    qp_pages: list[list[tuple[str, str]]] = [
        [
            ("title", "Mid-Term Internal Assessment - Physics"),
            ("meta", "Class: B.Tech Semester I    Max Marks: 30    Time: 60 Min"),
            ("meta", "Note: Answer all questions with proper formulas and SI units."),
            ("blank", ""),
            ("heading", "Q1. Short Answer Questions (5 x 2 = 10 Marks)"),
            ("text", "1(a) State Newton's Second Law of Motion and write its formula. [2]"),
            ("text", "1(b) Define kinetic energy and state its SI unit. [2]"),
            ("text", "1(c) Solve the algebraic equation for x:  2x + 4 = 10. [2]"),
            ("text", "1(d) State the SI unit of frequency and its relation to time period. [2]"),
            ("text", "1(e) State Ohm's Law and define electrical resistance. [2]"),
            ("blank", ""),
            ("heading", "Q2. Numerical Problems (2 x 5 = 10 Marks)"),
            ("text", "2(a) A body of mass 12.5 kg accelerates at 9.8 m/s^2."),
            ("indent", "Calculate the net force acting on it with SI unit. [5]"),
            ("blank", ""),
            ("text", "2(b) A wave has frequency 50 Hz and wavelength 4 m."),
            ("indent", "Calculate the speed of the wave with SI unit. [5]"),
            ("blank", ""),
            ("heading", "Q3. Conceptual & Derivation (2 x 5 = 10 Marks)"),
            ("text", "3(a) Distinguish between speed and velocity with one example each. [5]"),
            ("text", "3(b) Calculate kinetic energy of a 4 kg object moving at 6 m/s."),
            ("indent", "Explain how kinetic energy changes if speed doubles. [5]"),
        ]
    ]

    # ---------- 2. Handwritten Student Answer Sheet (3 pages) ----------
    ans_pages: list[list[tuple[str, str]]] = [
        [
            ("title", "Physics Mid-Term - Answer Sheet"),
            ("meta", "Student Ref: STU-PHY-01    Roll No: 24015    Branch: CSE"),
            ("blank", ""),
            ("heading", "Q1. Short Answer Questions"),
            ("text", "1(a) Newton's second law states that force equals the product"),
            ("indent", "of mass and acceleration. Formula: F = m * a."),
            ("blank", ""),
            ("text", "1(b) Kinetic energy is the energy possessed by a body due to"),
            ("indent", "its motion. Its SI unit is Joule (J)."),
            ("blank", ""),
            ("text", "1(c) Given equation: 2x + 4 = 10"),
            ("indent", "2x = 10 - 4 = 6"),
            ("indent", "x = 6 / 2 = 3"),
            ("blank", ""),
            ("text", "1(d) The SI unit of frequency is Hertz (Hz)."),
            ("blank", ""),
            ("text", "1(e) Ohm's law states that voltage is directly proportional to"),
            ("indent", "current at constant temperature: V = I * R."),
        ],
        [
            ("heading", "Q2. Numerical Problems"),
            ("text", "2(a) Given: mass m = 12.5 kg, acceleration a = 9.8 m/s^2"),
            ("indent", "Formula: F = m * a"),
            ("indent", "F = 12.5 * 9.8"),
            ("indent", "F = 122.5 N"),
            ("indent", "Therefore the net force acting on the body is 122.5 N."),
            ("blank", ""),
            ("blank", ""),
            ("text", "2(b) Given: frequency f = 50 Hz, wavelength lambda = 4 m"),
            ("indent", "Formula: v = f * lambda"),
            ("indent", "v = 50 * 4"),
            ("indent", "v = 210 m/s"),
            ("indent", "So the speed of the wave is 210 m/s."),
        ],
        [
            ("heading", "Q3. Conceptual & Derivation"),
            ("text", "3(a) Speed is the distance travelled per unit time. It is a"),
            ("indent", "scalar quantity and has only magnitude."),
            ("indent", "Example: A car moving at 60 km/h."),
            ("indent", "Velocity is the displacement per unit time. It is a vector"),
            ("indent", "quantity having both magnitude and direction."),
            ("indent", "Example: A car moving at 60 km/h towards north."),
            ("blank", ""),
            ("text", "3(b) Given: mass m = 4 kg, velocity v = 6 m/s"),
            ("indent", "Formula: KE = 0.5 * m * v^2"),
            ("indent", "KE = 0.5 * 4 * 36"),
            ("indent", "KE = 72 J"),
            ("indent", "Since KE is proportional to v^2, if the speed doubles"),
            ("indent", "the kinetic energy becomes four times larger."),
        ],
    ]

    # Render question paper in dark charcoal-black fountain ink
    qp_imgs = _render_document(
        qp_pages,
        font_body=qp_body,
        font_heading=qp_head,
        ink_rgb=(32, 36, 48),
        paper_tint=(252, 250, 245),
        footer_prefix="QP-PHY-30",
        seed=42,
    )
    qp_pdf = OUT_DIR / "physics_midterm_question_paper_handwritten.pdf"
    qp_imgs[0].save(qp_pdf, format="PDF", resolution=150.0, save_all=True, append_images=qp_imgs[1:])
    qp_preview = OUT_DIR / "physics_midterm_question_paper_page_01.png"
    qp_imgs[0].save(qp_preview, format="PNG")

    # Render answer sheet in classic royal blue ballpoint ink
    ans_imgs = _render_document(
        ans_pages,
        font_body=ans_body,
        font_heading=ans_head,
        ink_rgb=(28, 56, 134),
        paper_tint=(252, 249, 241),
        footer_prefix="STU-PHY-01",
        seed=99,
    )
    ans_pdf = OUT_DIR / "physics_midterm_answer_sheet_handwritten.pdf"
    ans_imgs[0].save(ans_pdf, format="PDF", resolution=150.0, save_all=True, append_images=ans_imgs[1:])
    for idx, im in enumerate(ans_imgs, start=1):
        im.save(OUT_DIR / f"physics_midterm_answer_sheet_page_{idx:02d}.png", format="PNG")

    print(f"[OK] Question Paper PDF ({len(qp_imgs)} page): {qp_pdf}")
    print(f"[OK] Answer Sheet PDF   ({len(ans_imgs)} pages): {ans_pdf}")


if __name__ == "__main__":
    main()
