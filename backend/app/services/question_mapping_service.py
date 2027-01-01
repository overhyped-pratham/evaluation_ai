"""Map OCR answer lines to confirmed question numbers (F17)."""
from __future__ import annotations

import re

from sqlalchemy.orm import Session

from app.db.models import Line, Question


# Common TrOCR single-character confusions in question headers (e.g., "QI." -> "Q1.", "QS." -> "Q5.")
_Q_DIGIT_CONFUSIONS = str.maketrans({"I": "1", "l": "1", "|": "1", "O": "0", "S": "5", "Z": "2"})

# Matches Arabic markers: "Q1", "Q.1", "QI.", "QS.", "(1)", "Ans 2:", "Question 3", "1a)", "2(a)", "1(i)"
_ARABIC_MARKER_RE = re.compile(
    r"^\s*(?:ans(?:wer)?\.?\s*|question\s*|q\.?\s*)?\(?([0-9Il|OSZ]{1,3}(?:\s*[a-z]|\s*\((?:[a-z]|[ivx]+)\))?)\)?(?:\s*[\)\.\:\-]|(?:\s|$))",
    re.IGNORECASE,
)
# Matches parent question header with explicit Q prefix: "Q1.", "QI. Short Answer", "Q2 . Descriptive", "QS."
_PARENT_Q_HEADER_RE = re.compile(
    r"^\s*(?:ans(?:wer)?\.?\s*|question\s*|q\.?\s*)([0-9Il|OSZ]{1,3})\s*[\.\)\:\-\s]",
    re.IGNORECASE,
)
# Matches letter sub-part markers: "a )", "b)", "(c)", "d.", "e )", plus common TrOCR noise "bj ", "bl ) "
_LETTER_SUBPART_RE = re.compile(
    r"^\s*(?:\(([a-h])\)|([a-h])\s*[\)\.\:]|([a-h])[jl]\s*(?:[\)\.\:]|\s))",
    re.IGNORECASE,
)
# Matches Roman sub-part markers with explicit delimiters/parens/prefixes: "(i)", "ii)", "iv.", "Q.iii"
_ROMAN_MARKER_RE = re.compile(
    r"^\s*(?:"
    r"(?:ans(?:wer)?\.?\s*|question\s*|q\.?\s+)([ivx]{1,4})(?:\s*[\)\.\:\-]|\s|$)"
    r"|\(([ivx]{1,4})\)"
    r"|([ivx]{1,4})\s*[\)\.\:]"
    r")",
    re.IGNORECASE,
)
_PAGE_FOOTER_RE = re.compile(r"^\s*page\s+\d+\s*(?:of|/)\s*\d+\s*$", re.IGNORECASE)


def _normalize_qnum(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", raw.lower())


def _fix_q_digits(raw: str) -> str:
    # Only apply OCR digit confusion fix when there's a Q/Question prefix or leading token
    return raw.translate(_Q_DIGIT_CONFUSIONS)


def _extract_marker_candidate(text: str) -> tuple[str | None, str]:
    """Return (normalized_marker, kind) where kind in {'arabic', 'roman', 'letter', 'none'}."""
    stripped = text.strip()
    if not stripped or _PAGE_FOOTER_RE.match(stripped):
        return None, "none"

    # Explicit "Q..." header (allows OCR glyph confusion like QI -> Q1, QS -> Q5)
    has_q_prefix = bool(re.match(r"^\s*(?:ans(?:wer)?\.?\s*|question\s*|q\.?\s*)", stripped, re.IGNORECASE))
    if has_q_prefix:
        arabic = _ARABIC_MARKER_RE.match(stripped)
        if arabic:
            raw_tok = arabic.group(1)
            fixed = _fix_q_digits(raw_tok[0]) + raw_tok[1:] if len(raw_tok) >= 1 else raw_tok
            if re.match(r"^\d", fixed):
                return _normalize_qnum(fixed), "arabic"
        parent_m = _PARENT_Q_HEADER_RE.match(stripped)
        if parent_m:
            fixed_d = _fix_q_digits(parent_m.group(1))
            if fixed_d.isdigit():
                return fixed_d, "arabic"
    else:
        # Without Q prefix, require an explicit delimiter (')', '.', ':', '-') or parens/subpart
        # so prose lines starting with a number (e.g. "5 and pass 2...") don't hijack context.
        plain_arabic = re.match(
            r"^\s*(?:\((\d{1,3}(?:[a-z]|\((?:[a-z]|[ivx]+)\))?)\)|(\d{1,3}(?:[a-z]|\((?:[a-z]|[ivx]+)\))?)\s*[\)\.\:\-]|(\d{1,3}(?:[a-z]|\((?:[a-z]|[ivx]+)\)))(?=\s|$))",
            stripped,
            re.IGNORECASE,
        )
        if plain_arabic:
            raw_plain = plain_arabic.group(1) or plain_arabic.group(2) or plain_arabic.group(3)
            if raw_plain:
                return _normalize_qnum(raw_plain), "arabic"

    roman = _ROMAN_MARKER_RE.match(stripped)
    if roman:
        raw = roman.group(1) or roman.group(2) or roman.group(3)
        if raw:
            return _normalize_qnum(raw), "roman"

    letter = _LETTER_SUBPART_RE.match(stripped)
    if letter:
        raw = letter.group(1) or letter.group(2) or letter.group(3)
        if raw:
            return raw.lower(), "letter"

    return None, "none"


def map_lines_to_questions(
    db: Session,
    lines: list[Line],
    confirmed_questions: list[Question],
    page_number_by_id: dict[str, int] | None = None,
) -> dict[str, int]:
    """Assign each OCR line to a confirmed question ID or mark it 'unresolved'.

    Lines are processed in ascending (page_number, line_order). Parent headers
    like "Q1." or "Q2." set context for subsequent letter/roman sub-parts ("a)", "b)").
    """
    question_lookup = {_normalize_qnum(q.number): q for q in confirmed_questions}
    current_question: Question | None = None
    current_parent_digits: str | None = None
    mapped_count = 0
    unresolved_count = 0

    if page_number_by_id is None:
        from app.db.models import Page

        pids = {ln.page_id for ln in lines if ln.page_id}
        page_number_by_id = (
            {p.id: p.page_number for p in db.query(Page).filter(Page.id.in_(pids)).all()}
            if pids
            else {}
        )

    def _sort_key(ln: Line) -> tuple[int, int]:
        pnum = page_number_by_id.get(ln.page_id, 0)
        return (pnum, ln.line_order)

    for line in sorted(lines, key=_sort_key):
        if line.ocr_status != "completed" or not line.text.strip():
            line.question_id = None
            line.mapping_status = "unresolved"
            line.needs_review = True
            unresolved_count += 1
            continue

        # Skip page footer lines without breaking current question continuation
        if _PAGE_FOOTER_RE.match(line.text):
            line.question_id = None
            line.mapping_status = "unresolved"
            unresolved_count += 1
            continue

        candidate, kind = _extract_marker_candidate(line.text)
        if candidate:
            if kind == "arabic":
                digit_match = re.match(r"^(\d+)", candidate)
                if digit_match:
                    current_parent_digits = digit_match.group(1)

            resolved = question_lookup.get(candidate)
            if resolved is None and kind in ("roman", "letter") and current_parent_digits:
                resolved = question_lookup.get(f"{current_parent_digits}{candidate}")

            if resolved is not None:
                current_question = resolved
                line.question_id = current_question.id
                line.mapping_status = "mapped_by_marker"
                line.needs_review = False
                mapped_count += 1
                continue
            elif kind == "arabic" and candidate.isdigit():
                # Parent section heading like "Q1. Short Answer Questions" — keep waiting for its subpart
                current_parent_digits = candidate
                current_question = None
                line.question_id = None
                line.mapping_status = "unresolved"
                unresolved_count += 1
                continue

        if current_question is not None:
            line.question_id = current_question.id
            line.mapping_status = "mapped_by_continuation"
            line.needs_review = False
            mapped_count += 1
        else:
            line.question_id = None
            line.mapping_status = "unresolved"
            line.needs_review = True
            unresolved_count += 1

    db.commit()
    return {"mapped": mapped_count, "unresolved": unresolved_count}
