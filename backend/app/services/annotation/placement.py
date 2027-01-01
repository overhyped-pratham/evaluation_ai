"""Normalized page-coordinate annotation placement engine.

Computes examiner-style mark anchors in [0.0, 1.0] normalized page coordinates so marks:
- Never obscure student handwriting
- Prefer right/left margins adjacent to the answer block
- Resolve vertical collisions deterministically
- Stay aligned across zoom levels, screen sizes, and PDF export
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


_GROUP_RE = re.compile(r"^(\d+)")


@dataclass
class StepAnnotation:
    mark_id: str
    criterion_id: str
    criterion_name: str
    awarded: float
    max_marks: float
    verdict: str  # correct | partial | wrong
    normalized_bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in [0, 1]
    line_ids: list[str] = field(default_factory=list)
    is_teacher_edited: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "mark_id": self.mark_id,
            "criterion_id": self.criterion_id,
            "criterion_name": self.criterion_name,
            "awarded": round(float(self.awarded), 4),
            "max_marks": round(float(self.max_marks), 4),
            "verdict": self.verdict,
            "normalized_bbox": [round(v, 5) for v in self.normalized_bbox],
            "line_ids": list(self.line_ids),
            "is_teacher_edited": self.is_teacher_edited,
        }


def classify_verdict(awarded: float, max_marks: float) -> str:
    """Return 'correct' | 'partial' | 'wrong' purely from validated numeric marks."""
    if max_marks <= 0 or awarded <= 0:
        return "wrong"
    if awarded >= max_marks - 1e-6:
        return "correct"
    return "partial"


@dataclass
class PlacedAnnotation:
    question_id: str
    question_number: str
    group_key: str
    page_id: str
    page_number: int
    ai_proposed_awarded: float
    awarded: float
    max_marks: float
    normalized_anchor: tuple[float, float]      # (cx, cy) in [0, 1]
    normalized_answer_bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1) in [0, 1]
    placement_side: str  # left_margin | right_margin | above_answer | fallback_strip
    placement_reason: str
    is_teacher_edited: bool
    needs_review: bool
    validation_status: str
    model_id: str | None
    model_revision: str | None
    evaluation_timestamp: str | None
    teacher_comment: str | None
    approved_by: str | None
    approved_at: str | None
    line_ids: list[str] = field(default_factory=list)
    steps: list[StepAnnotation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_id": self.question_id,
            "question_number": self.question_number,
            "group_key": self.group_key,
            "page_id": self.page_id,
            "page_number": self.page_number,
            "ai_proposed_awarded": round(float(self.ai_proposed_awarded), 4),
            "awarded": round(float(self.awarded), 4),
            "max_marks": round(float(self.max_marks), 4),
            "normalized_anchor": [round(self.normalized_anchor[0], 5), round(self.normalized_anchor[1], 5)],
            "normalized_answer_bbox": [round(v, 5) for v in self.normalized_answer_bbox],
            "placement_side": self.placement_side,
            "placement_reason": self.placement_reason,
            "is_teacher_edited": self.is_teacher_edited,
            "needs_review": self.needs_review,
            "validation_status": self.validation_status,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "evaluation_timestamp": self.evaluation_timestamp,
            "teacher_comment": self.teacher_comment,
            "approved_by": self.approved_by,
            "approved_at": self.approved_at,
            "line_ids": list(self.line_ids),
            "steps": [s.to_dict() for s in self.steps],
        }


def extract_question_group(question_number: str) -> str:
    """Return parent group number (e.g. '2(a)' -> '2', '2(b)' -> '2', '1' -> '1')."""
    m = _GROUP_RE.match(str(question_number).strip())
    return m.group(1) if m else str(question_number).strip()


def _clamp(v: float, lo: float = 0.02, hi: float = 0.98) -> float:
    return max(lo, min(hi, v))


def _resolve_vertical_collision(
    desired_y: float,
    occupied: list[float],
    min_spacing: float = 0.068,
) -> float:
    y = _clamp(desired_y, 0.055, 0.91)
    for _ in range(25):
        if all(abs(y - oy) >= min_spacing for oy in occupied):
            return y
        y = _clamp(y + min_spacing, 0.055, 0.91)
        if y >= 0.909 and any(abs(y - oy) < min_spacing for oy in occupied):
            # Try scanning upward from desired position
            cand = _clamp(desired_y - min_spacing, 0.055, 0.91)
            while cand > 0.055 and any(abs(cand - oy) < min_spacing for oy in occupied):
                cand -= min_spacing
            return _clamp(cand, 0.055, 0.91)
    return y


def compute_page_placements(
    page_id: str,
    page_number: int,
    raw_width: int,
    raw_height: int,
    offset_x: int,
    offset_y: int,
    question_entries: list[dict[str, Any]],
) -> list[PlacedAnnotation]:
    """Place examiner mark annotations onto a single page using normalized [0..1] coordinates.

    Each entry in `question_entries` must carry:
      - question_id, question_number, bbox [x0, y0, x1, y1] (in processed crop coords),
        awarded, ai_proposed_awarded, max_marks, is_teacher_edited, needs_review,
        validation_status, model_id, model_revision, evaluation_timestamp,
        teacher_comment, approved_by, approved_at, line_ids
    """
    rw = float(max(1, raw_width))
    rh = float(max(1, raw_height))

    occupied_left: list[float] = []
    occupied_right: list[float] = []
    occupied_above: list[float] = []

    ordered = sorted(question_entries, key=lambda e: (e["bbox"][1], e["bbox"][0]))
    placed: list[PlacedAnnotation] = []

    for entry in ordered:
        x0, y0, x1, y1 = entry["bbox"]
        nx0 = _clamp((x0 + offset_x) / rw, 0.0, 1.0)
        ny0 = _clamp((y0 + offset_y) / rh, 0.0, 1.0)
        nx1 = _clamp((x1 + offset_x) / rw, 0.0, 1.0)
        ny1 = _clamp((y1 + offset_y) / rh, 0.0, 1.0)

        right_space = 1.0 - nx1
        left_space = nx0
        mid_y = (ny0 + ny1) / 2.0

        # Prefer left examiner margin (classic Indian/CBSE red-ink margin) when wide enough,
        # otherwise right margin, otherwise neatly tucked above the answer line.
        if left_space >= 0.095:
            ax = _clamp(nx0 * 0.5, 0.055, 0.09)
            ay = _resolve_vertical_collision(max(ny0 + 0.03, mid_y * 0.35 + ny0 * 0.65), occupied_left)
            occupied_left.append(ay)
            side = "left_margin"
            reason = f"Sufficient left margin ({left_space * 100:.1f}%)"
        elif right_space >= 0.095:
            ax = _clamp(nx1 + right_space * 0.5, 0.90, 0.945)
            ay = _resolve_vertical_collision(ny0 + 0.035, occupied_right)
            occupied_right.append(ay)
            side = "right_margin"
            reason = f"Sufficient right margin ({right_space * 100:.1f}%)"
        elif ny0 >= 0.08:
            ax = _clamp(0.92, 0.88, 0.945)
            ay = _resolve_vertical_collision(ny0 - 0.025, occupied_above)
            occupied_above.append(ay)
            side = "above_answer"
            reason = "Narrow side margins; placed above answer region"
        else:
            ax = 0.92
            ay = _resolve_vertical_collision(ny0 + 0.04, occupied_right)
            occupied_right.append(ay)
            side = "fallback_strip"
            reason = "Compact page margins; anchored in right overlay strip"

        raw_steps = entry.get("steps") or []
        placed_steps: list[StepAnnotation] = []
        for s in raw_steps:
            sb = s.get("bbox") or entry["bbox"]
            sx0 = _clamp((sb[0] + offset_x) / rw, 0.0, 1.0)
            sy0 = _clamp((sb[1] + offset_y) / rh, 0.0, 1.0)
            sx1 = _clamp((sb[2] + offset_x) / rw, 0.0, 1.0)
            sy1 = _clamp((sb[3] + offset_y) / rh, 0.0, 1.0)
            s_aw = float(s.get("awarded", 0.0))
            s_mx = float(s.get("max_marks", 0.0))
            placed_steps.append(
                StepAnnotation(
                    mark_id=str(s.get("mark_id", "")),
                    criterion_id=str(s.get("criterion_id", "")),
                    criterion_name=str(s.get("criterion_name", "")),
                    awarded=s_aw,
                    max_marks=s_mx,
                    verdict=classify_verdict(s_aw, s_mx),
                    normalized_bbox=(sx0, sy0, sx1, sy1),
                    line_ids=list(s.get("line_ids", [])),
                    is_teacher_edited=bool(s.get("is_teacher_edited", False)),
                )
            )

        placed.append(
            PlacedAnnotation(
                question_id=str(entry["question_id"]),
                question_number=str(entry["question_number"]),
                group_key=extract_question_group(str(entry["question_number"])),
                page_id=page_id,
                page_number=page_number,
                ai_proposed_awarded=float(entry.get("ai_proposed_awarded", entry["awarded"])),
                awarded=float(entry["awarded"]),
                max_marks=float(entry["max_marks"]),
                normalized_anchor=(ax, ay),
                normalized_answer_bbox=(nx0, ny0, nx1, ny1),
                placement_side=side,
                placement_reason=reason,
                is_teacher_edited=bool(entry.get("is_teacher_edited", False)),
                needs_review=bool(entry.get("needs_review", False)),
                validation_status=str(entry.get("validation_status", "valid")),
                model_id=entry.get("model_id"),
                model_revision=entry.get("model_revision"),
                evaluation_timestamp=entry.get("evaluation_timestamp"),
                teacher_comment=entry.get("teacher_comment"),
                approved_by=entry.get("approved_by"),
                approved_at=entry.get("approved_at"),
                line_ids=list(entry.get("line_ids", [])),
                steps=placed_steps,
            )
        )
    return placed


def compute_group_subtotals(annotations: list[PlacedAnnotation]) -> dict[str, dict[str, float]]:
    """Aggregate awarded/max marks per question group (e.g. Q2(a)+Q2(b) -> group '2')."""
    groups: dict[str, dict[str, float]] = {}
    counts: dict[str, int] = {}
    for a in annotations:
        counts[a.group_key] = counts.get(a.group_key, 0) + 1
        g = groups.setdefault(a.group_key, {"awarded": 0.0, "max_marks": 0.0})
        g["awarded"] = round(g["awarded"] + a.awarded, 4)
        g["max_marks"] = round(g["max_marks"] + a.max_marks, 4)
    # Include groups with >1 subquestion as meaningful subtotals
    return {k: v for k, v in groups.items() if counts.get(k, 0) > 1}
