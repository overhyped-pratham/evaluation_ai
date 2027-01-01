"""Physical SI unit consistency and dimensional verification (adapted from Parikshak)."""
from __future__ import annotations

import re
from typing import Any


class UnitVerificationEngine:
    """Extracts trailing physical units and validates dimensional compatibility."""

    UNIT_DIMENSIONS: dict[str, list[str]] = {
        "force": ["N", "kN", "kg*m/s^2", "kg m/s^2", "newton", "newtons"],
        "energy": ["J", "kJ", "N*m", "N m", "joule", "joules", "cal", "kcal"],
        "power": ["W", "kW", "MW", "J/s", "watt", "watts"],
        "pressure": ["Pa", "kPa", "MPa", "N/m^2", "bar", "pascal"],
        "velocity": ["m/s", "km/h", "cm/s", "ms^-1"],
        "acceleration": ["m/s^2", "cm/s^2", "ms^-2", "m/s2"],
        "frequency": ["Hz", "kHz", "MHz", "s^-1", "1/s", "hertz"],
        "voltage": ["V", "mV", "kV", "volt", "volts"],
        "current": ["A", "mA", "ampere", "amps"],
        "resistance": ["ohm", "ohms", "Ω", "kΩ", "MΩ"],
        "mass": ["kg", "g", "mg", "tonne"],
        "length": ["m", "cm", "mm", "km"],
        "time": ["s", "sec", "min", "hr", "hours"],
    }

    _NON_UNIT_WORDS = {"and", "or", "is", "equal", "equals", "to", "the", "of", "in", "by"}
    _UNIT_PATTERN = re.compile(r"[\d\.]+\s*([a-zA-ZΩμ°/^\-]+(?:\^[\d\-]+)?)")

    @classmethod
    def extract_unit(cls, answer_text: str) -> str | None:
        """Extract the candidate trailing SI unit after the last numeric value."""
        text = (answer_text or "").strip()
        matches = list(cls._UNIT_PATTERN.finditer(text))
        if not matches:
            return None
        candidate = matches[-1].group(1).strip().rstrip(".,;:")
        if 0 < len(candidate) <= 12 and candidate.lower() not in cls._NON_UNIT_WORDS:
            return candidate
        return None

    @classmethod
    def verify_unit(
        cls,
        student_text: str,
        expected_quantity: str,
        unit_required: bool = True,
    ) -> dict[str, Any]:
        """Verify unit presence and dimensional match against `expected_quantity`."""
        extracted = cls.extract_unit(student_text)
        if not extracted:
            if unit_required:
                return {
                    "is_valid": False,
                    "unit_found": None,
                    "expected_dimension": expected_quantity,
                    "error_type": "MISSING_UNIT",
                    "reason": f"Required physical unit for '{expected_quantity}' is missing.",
                }
            return {
                "is_valid": True,
                "unit_found": None,
                "expected_dimension": expected_quantity,
                "error_type": None,
                "reason": "Unit optional for this question.",
            }

        valid_units = cls.UNIT_DIMENSIONS.get((expected_quantity or "").lower(), [])
        if not valid_units:
            return {
                "is_valid": False,
                "unit_found": extracted,
                "expected_dimension": expected_quantity,
                "error_type": "UNKNOWN_DIMENSION",
                "reason": f"Quantity '{expected_quantity}' is not in the SI unit registry.",
            }

        norm_ext = extracted.lower().replace(" ", "")
        is_match = any(norm_ext == u.lower().replace(" ", "") for u in valid_units)
        if is_match:
            return {
                "is_valid": True,
                "unit_found": extracted,
                "expected_dimension": expected_quantity,
                "error_type": None,
                "reason": f"Unit '{extracted}' matches expected dimension '{expected_quantity}'.",
            }
        return {
            "is_valid": False,
            "unit_found": extracted,
            "expected_dimension": expected_quantity,
            "error_type": "INCORRECT_UNIT_DIMENSION",
            "reason": (
                f"Extracted unit '{extracted}' does not match expected dimension "
                f"'{expected_quantity}' ({', '.join(valid_units[:3])})."
            ),
        }
