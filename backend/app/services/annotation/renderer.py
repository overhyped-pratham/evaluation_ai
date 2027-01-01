"""Examiner-style digital marking renderer using OpenCV and Pillow.

Always writes to a NEW image copy — never modifies the original uploaded file.
Draws crisp dark-red / crimson CBSE-inspired circled marks, double-slash ticks,
question labels, page subtotals, and a final evaluation total stamp.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.services.annotation.placement import PlacedAnnotation
from app.services.preprocessing_service import deskew_image


# Authentic examiner crimson ink colors (RGBA)
INK_RED = (178, 22, 34, 238)
INK_RED_SOFT = (190, 30, 45, 72)
INK_RED_BG = (255, 248, 248, 232)
INK_AMBER = (168, 92, 0, 240)
INK_AMBER_BG = (255, 250, 235, 236)
INK_MUTED = (95, 20, 26, 205)

# Step-wise color-coded verdict palette matching examiner grading overlay style
STEP_COLORS = {
    "correct": ((22, 163, 74, 230), (22, 163, 74, 20)),   # emerald green
    "partial": ((217, 119, 6, 235), (217, 119, 6, 22)),   # amber
    "wrong":   ((185, 28, 28, 235), (185, 28, 28, 20)),   # crimson red
}


def _fmt(num: float) -> str:
    return f"{num:g}"


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "C:/Windows/Fonts/georgia.ttf",
            "C:/Windows/Fonts/georgiab.ttf",
            "C:/Windows/Fonts/timesbd.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/georgia.ttf",
            "C:/Windows/Fonts/times.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_annotated_page(
    raw_image_path: Path,
    output_path: Path,
    annotations: list[PlacedAnnotation],
    skew_angle_deg: float = 0.0,
    page_number: int = 1,
    total_pages: int = 1,
    is_summary_page: bool = False,
    total_awarded: float = 0.0,
    total_max_marks: float = 0.0,
    group_subtotals: dict[str, dict[str, float]] | None = None,
    approval_status: str = "AI Proposed (Pending Approval)",
    student_ref: str = "",
    style_mode: str = "combined",  # cbse_red_ink | stepwise_boxes | combined
) -> Path:
    """Render an immutable annotated copy of a single scanned answer-sheet page."""
    cv_img = cv2.imread(str(raw_image_path))
    if cv_img is None:
        raise ValueError(f"Could not read original page image: {raw_image_path}")
    if abs(skew_angle_deg) >= 0.15:
        cv_img = deskew_image(cv_img, skew_angle_deg)

    rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    base = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    w, h = base.size
    unit = max(16, int(round(min(w, h) * 0.018)))
    font_score = _load_font(int(unit * 1.15), bold=True)
    font_label = _load_font(int(unit * 0.72), bold=True)
    font_small = _load_font(int(unit * 0.58), bold=False)
    font_stamp_lg = _load_font(int(unit * 1.35), bold=True)
    font_stamp_sm = _load_font(int(unit * 0.68), bold=True)

    page_sum = 0.0
    page_max = 0.0

    for ann in annotations:
        page_sum += ann.awarded
        page_max += ann.max_marks

        ink = INK_AMBER if ann.needs_review else INK_RED
        fill_bg = INK_AMBER_BG if ann.needs_review else INK_RED_BG

        # Subtle answer-region side bracket (never covers handwriting interior)
        bx0, by0, bx1, by1 = ann.normalized_answer_bbox
        px0, py0, px1, py1 = bx0 * w, by0 * h, bx1 * w, by1 * h

        if style_mode in ("stepwise_boxes", "combined") and ann.steps:
            # Draw color-coded criterion/step boxes with top-right score pills
            font_pill = _load_font(max(13, int(unit * 0.68)), bold=True)
            for step in ann.steps:
                s_col, s_fill = STEP_COLORS.get(step.verdict, STEP_COLORS["partial"])
                sx0, sy0, sx1, sy1 = step.normalized_bbox
                rx0, ry0, rx1, ry1 = sx0 * w, sy0 * h, sx1 * w, sy1 * h
                bw = max(2, int(unit * 0.14))
                draw.rectangle((rx0, ry0, rx1, ry1), fill=s_fill, outline=s_col, width=bw)
                # Tiny corner square handles matching digital grading UX
                hs = max(4, int(unit * 0.22))
                for hx, hy in ((rx1, ry0), (rx1, ry1)):
                    draw.rectangle((hx - hs, hy - hs, hx + hs, hy + hs), fill=s_col)
                pill_text = f"{_fmt(step.awarded)} / {_fmt(step.max_marks)}"
                pb = draw.textbbox((0, 0), pill_text, font=font_pill)
                pw, ph = pb[2] - pb[0], pb[3] - pb[1]
                px_pad = max(8, int(unit * 0.42))
                py_pad = max(4, int(unit * 0.2))
                pl_x1 = min(w - 8, rx1)
                pl_x0 = max(8, pl_x1 - pw - px_pad * 2)
                pl_y1 = max(ph + py_pad * 2 + 4, ry0)
                pl_y0 = pl_y1 - ph - py_pad * 2
                draw.rounded_rectangle(
                    (pl_x0, pl_y0, pl_x1, pl_y1),
                    radius=max(6, (pl_y1 - pl_y0) // 2),
                    fill=s_col,
                )
                draw.text(
                    (pl_x0 + px_pad, pl_y0 + py_pad - 1),
                    pill_text,
                    fill=(255, 255, 255, 255),
                    font=font_pill,
                )

        if style_mode in ("cbse_red_ink", "combined"):
            bracket_w = max(3, int(unit * 0.14))
            tick_len = int(unit * 0.5)
            draw.line([(px0 - bracket_w, py0), (px0 - bracket_w, py1)], fill=(ink[0], ink[1], ink[2], 145), width=bracket_w)
            draw.line([(px0 - bracket_w, py0), (px0 + tick_len, py0)], fill=(ink[0], ink[1], ink[2], 145), width=bracket_w)
            draw.line([(px0 - bracket_w, py1), (px0 + tick_len, py1)], fill=(ink[0], ink[1], ink[2], 145), width=bracket_w)

            # Examiner check tick near top-right corner of the answer block
            tx = min(w - unit * 1.5, px1 - unit * 0.6)
            ty = max(unit * 0.8, py0 + unit * 0.4)
            if ann.awarded > 0:
                tick_w = max(3, int(unit * 0.16))
                draw.line(
                    [(tx - unit * 0.45, ty), (tx - unit * 0.1, ty + unit * 0.35), (tx + unit * 0.55, ty - unit * 0.4)],
                    fill=(ink[0], ink[1], ink[2], 195),
                    width=tick_w,
                )

            # Circled examiner mark badge at normalized anchor
            cx = int(round(ann.normalized_anchor[0] * w))
            cy = int(round(ann.normalized_anchor[1] * h))
            r_x = int(unit * 1.65)
            r_y = int(unit * 1.35)
            cx = max(r_x + 12, min(w - r_x - 12, cx))
            cy = max(r_y + 12, min(h - r_y - 12, cy))

            # Slight hand-drawn double ellipse feel
            ring_w = max(3, int(unit * 0.15))
            draw.ellipse((cx - r_x, cy - r_y, cx + r_x, cy + r_y), fill=fill_bg, outline=ink, width=ring_w)
            draw.ellipse(
                (cx - r_x + 3, cy - r_y + 2, cx + r_x - 2, cy + r_y - 3),
                outline=(ink[0], ink[1], ink[2], 110),
                width=max(1, ring_w // 2),
            )

            # Fraction / score text centered inside circle
            score_text = f"{_fmt(ann.awarded)}/{_fmt(ann.max_marks)}"
            sb = draw.textbbox((0, 0), score_text, font=font_score)
            sw, sh = sb[2] - sb[0], sb[3] - sb[1]
            draw.text((cx - sw / 2, cy - sh / 2 - int(unit * 0.08)), score_text, fill=ink, font=font_score)

            # Question number label tucked right above the circle
            q_label = f"Q{ann.question_number}" + ("*" if ann.is_teacher_edited else "")
            lb = draw.textbbox((0, 0), q_label, font=font_label)
            lw, lh = lb[2] - lb[0], lb[3] - lb[1]
            draw.rectangle(
                (cx - lw / 2 - 8, cy - r_y - lh - 10, cx + lw / 2 + 8, cy - r_y + 2),
                fill=ink,
            )
            draw.text((cx - lw / 2, cy - r_y - lh - 6), q_label, fill=(255, 255, 255, 250), font=font_label)

            # Subtle connector line from mark badge toward answer edge
            if ann.placement_side == "left_margin":
                draw.line([(cx + r_x, cy), (min(px0 - 4, cx + r_x + unit * 2.2), cy)], fill=INK_RED_SOFT, width=2)
            elif ann.placement_side == "right_margin":
                draw.line([(cx - r_x, cy), (max(px1 + 4, cx - r_x - unit * 2.2), cy)], fill=INK_RED_SOFT, width=2)

    # Page subtotal stamp at bottom-right margin if this page has marks
    if annotations:
        pt_text = f"Page {page_number} Total: {_fmt(round(page_sum, 4))} / {_fmt(round(page_max, 4))}"
        pb = draw.textbbox((0, 0), pt_text, font=font_label)
        pw, ph = pb[2] - pb[0], pb[3] - pb[1]
        pad = int(unit * 0.45)
        rx1 = w - int(unit * 0.8)
        ry1 = h - int(unit * 0.8)
        rx0 = rx1 - pw - pad * 2
        ry0 = ry1 - ph - pad * 2
        draw.rectangle((rx0, ry0, rx1, ry1), fill=INK_RED_BG, outline=INK_RED, width=max(2, int(unit * 0.1)))
        draw.text((rx0 + pad, ry0 + pad - 2), pt_text, fill=INK_RED, font=font_label)

    # CBSE-style final evaluation summary stamp in top-right corner of page 1
    if is_summary_page:
        box_w = int(unit * 12.5)
        lines_extra: list[str] = []
        if group_subtotals:
            for gk, gv in sorted(group_subtotals.items()):
                lines_extra.append(f"Q{gk} Subtotal: {_fmt(gv['awarded'])}/{_fmt(gv['max_marks'])}")
        box_h = int(unit * (5.2 + 0.95 * len(lines_extra)))
        sx1 = w - int(unit * 0.8)
        sx0 = max(16, sx1 - box_w)
        sy0 = int(unit * 0.7)
        sy1 = sy0 + box_h

        draw.rectangle((sx0, sy0, sx1, sy1), fill=(255, 250, 250, 240), outline=INK_RED, width=max(3, int(unit * 0.14)))
        draw.rectangle((sx0, sy0, sx1, sy0 + int(unit * 1.25)), fill=INK_RED)
        title = "EVALAI MARKED COPY"
        draw.text((sx0 + int(unit * 0.55), sy0 + int(unit * 0.25)), title, fill=(255, 255, 255, 255), font=font_stamp_sm)

        total_txt = f"TOTAL: {_fmt(round(total_awarded, 4))} / {_fmt(round(total_max_marks, 4))}"
        draw.text((sx0 + int(unit * 0.55), sy0 + int(unit * 1.65)), total_txt, fill=INK_RED, font=font_stamp_lg)
        y_cur = sy0 + int(unit * 3.25)
        if student_ref:
            draw.text((sx0 + int(unit * 0.55), y_cur), f"Ref: {student_ref}", fill=INK_MUTED, font=font_small)
            y_cur += int(unit * 0.85)
        for ex in lines_extra:
            draw.text((sx0 + int(unit * 0.55), y_cur), ex, fill=INK_MUTED, font=font_small)
            y_cur += int(unit * 0.85)
        draw.text((sx0 + int(unit * 0.55), sy1 - int(unit * 0.95)), approval_status, fill=INK_MUTED, font=font_small)

    # Tiny unobtrusive watermark footer indicating page order & version nature
    footer = f"EvalAI Annotated Copy · Page {page_number}/{total_pages}"
    draw.text((int(unit * 0.8), h - int(unit * 1.15)), footer, fill=(140, 35, 45, 130), font=font_small)

    combined = Image.alpha_composite(base, overlay).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.save(str(output_path), format="PNG", optimize=True)
    return output_path
