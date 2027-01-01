"""Advisory spelling and grammar check engine (adapted from Parikshak).

Produces advisory flags for teacher review; never auto-deducts marks.
"""
from __future__ import annotations

import re
from typing import Any


class LanguageCheckEngine:
    """High-precision common misspelling and English grammar/concord checker."""

    COMMON_MISSPELLINGS: dict[str, str] = {
        "writen": "written",
        "writting": "writing",
        "answear": "answer",
        "answr": "answer",
        "studant": "student",
        "techer": "teacher",
        "grammer": "grammar",
        "gramer": "grammar",
        "enviroment": "environment",
        "definately": "definitely",
        "definatly": "definitely",
        "seperate": "separate",
        "acheive": "achieve",
        "recieved": "received",
        "recieve": "receive",
        "occured": "occurred",
        "occurance": "occurrence",
        "goverment": "government",
        "untill": "until",
        "truely": "truly",
        "tommorow": "tomorrow",
        "begining": "beginning",
        "sucessful": "successful",
        "existense": "existence",
        "oppurtunity": "opportunity",
        "neccessary": "necessary",
        "necesary": "necessary",
        "peice": "piece",
        "beleive": "believe",
        "arguement": "argument",
        "concious": "conscious",
        "embarass": "embarrass",
        "foriegn": "foreign",
        "guarentee": "guarantee",
        "independant": "independent",
        "knowlege": "knowledge",
        "mispell": "misspell",
        "noticable": "noticeable",
        "posession": "possession",
        "priviledge": "privilege",
        "reccomend": "recommend",
        "relavant": "relevant",
        "rythm": "rhythm",
        "wich": "which",
        "becuase": "because",
        "becoz": "because",
        "bcoz": "because",
        "differance": "difference",
        "diffrence": "difference",
        "dissapear": "disappear",
        "discription": "description",
        "experiance": "experience",
        "fourty": "forty",
        "lenght": "length",
        "intresting": "interesting",
        "paralel": "parallel",
        "temprature": "temperature",
        "vellocity": "velocity",
        "accelaration": "acceleration",
        "momemtum": "momentum",
        "differntial": "differential",
        "calulation": "calculation",
        "subsitution": "substitution",
        "beutiful": "beautiful",
        "litrature": "literature",
        "comunication": "communication",
        "univercity": "university",
        "inteligence": "intelligence",
        "explanasion": "explanation",
        "importent": "important",
        "posibility": "possibility",
        "responce": "response",
        "strenght": "strength",
        "equasion": "equation",
        "formual": "formula",
        "solusion": "solution",
        "prosess": "process",
        "experimant": "experiment",
        "diagam": "diagram",
        "conclution": "conclusion",
        "intorduction": "introduction",
        "theorm": "theorem",
        "homogenious": "homogeneous",
    }

    GRAMMAR_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
        (
            re.compile(r"\b(he|she|it|this|that|student|teacher|author|poet|speaker)\s+(are|were|have|do)\b", re.IGNORECASE),
            "Subject-verb disagreement",
            "Use singular verb form (is/was/has/does).",
        ),
        (
            re.compile(r"\b(they|we|these|those|students|people|characters)\s+(is|was|has|does)\b", re.IGNORECASE),
            "Subject-verb disagreement",
            "Use plural verb form (are/were/have/do).",
        ),
        (
            re.compile(r"\b(he|she|it)\s+(go|see|know|make|take|think|write|say|state)\b", re.IGNORECASE),
            "Missing third-person singular -s",
            "Add '-s' or '-es' to present-tense verb.",
        ),
        (
            re.compile(r"\b(did)\s+(went|saw|spoke|wrote|took|gave|came|made|ate|knew)\b", re.IGNORECASE),
            "Double past tense error",
            "Use base verb after 'did'.",
        ),
        (
            re.compile(r"\b(have|has|had)\s+(wrote|went|saw|spoke|took|gave|came|did|ran|ate|knew)\b", re.IGNORECASE),
            "Incorrect past participle form",
            "Use past participle (written, gone, seen, spoken, etc.).",
        ),
        (
            re.compile(r"\ban\s+(university|uniform|unique|universal|unit|european|one)\b", re.IGNORECASE),
            "Indefinite article error",
            "Use 'a' before consonant-sound words.",
        ),
        (
            re.compile(r"\ba\s+(honest|hour|honor|heir)\b", re.IGNORECASE),
            "Indefinite article error",
            "Use 'an' before silent 'h' words.",
        ),
        (
            re.compile(r"\b(can\s+able\s+to|discuss\s+about|cope\s+up\s+with|revert\s+back|return\s+back)\b", re.IGNORECASE),
            "Redundant phrasing",
            "Simplify phrasing (e.g. 'can' or 'discuss').",
        ),
        (
            re.compile(r"\b(more\s+better|more\s+easier|most\s+best|most\s+unique)\b", re.IGNORECASE),
            "Double comparative / superlative",
            "Use standard comparative or superlative without 'more'/'most'.",
        ),
    ]

    @classmethod
    def analyze_text(cls, text: str) -> dict[str, Any]:
        """Return advisory spelling, grammar, and capitalization observations."""
        raw_tokens = re.split(r"[\s\—\–\-/\,\;\:\.\?\!\(\)\[\]\{\}\"‘’“”]+", text or "")
        spelling_errors: list[dict[str, str]] = []
        seen: set[str] = set()
        for token in raw_tokens:
            clean = re.sub(r"^[^\w]+|[^\w]+$", "", token)
            key = clean.lower()
            if key in cls.COMMON_MISSPELLINGS and key not in seen:
                seen.add(key)
                spelling_errors.append(
                    {
                        "misspelled": clean,
                        "correction": cls.COMMON_MISSPELLINGS[key],
                        "explanation": f"Possible misspelling: '{clean}' -> '{cls.COMMON_MISSPELLINGS[key]}'",
                    }
                )

        grammar_errors: list[dict[str, str]] = []
        for pattern, error_type, suggestion in cls.GRAMMAR_PATTERNS:
            for match in pattern.finditer(text or ""):
                phrase = match.group(0)
                grammar_errors.append(
                    {
                        "phrase": phrase,
                        "error_type": error_type,
                        "suggestion": suggestion,
                        "explanation": f"{error_type}: '{phrase}'. {suggestion}",
                    }
                )

        sentences = [s.strip() for s in re.split(r"[\.\?\!]+", text or "") if len(s.strip()) > 3]
        cap_errors = sum(1 for s in sentences if s[0].isalpha() and not s[0].isupper())
        if cap_errors > 0:
            grammar_errors.append(
                {
                    "phrase": f"{cap_errors} sentence(s) starting lowercase",
                    "error_type": "Punctuation & Capitalization",
                    "suggestion": "Capitalize the first letter of each sentence.",
                    "explanation": f"Found {cap_errors} sentence(s) starting without capitalization.",
                }
            )

        return {
            "advisory_only": True,
            "spelling_errors": spelling_errors,
            "spelling_error_count": len(spelling_errors),
            "grammar_errors": grammar_errors,
            "grammar_error_count": len(grammar_errors),
            "language_quality": (
                "CLEAN"
                if (not spelling_errors and not grammar_errors)
                else ("MINOR_ISSUES" if len(spelling_errors) + len(grammar_errors) <= 2 else "NEEDS_REVIEW")
            ),
        }
