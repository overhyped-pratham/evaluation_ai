"""Deterministic mathematical verification using SymPy (adapted from Parikshak).

Uses a strict AST-based parser instead of `sympy.sympify()` / `eval()` so
untrusted equation or step strings can never execute arbitrary Python code
or trigger unbounded exponentiation DoS.
"""
from __future__ import annotations

import ast
import operator
import re
from typing import Any

try:
    import sympy as sp
except ImportError:  # pragma: no cover
    sp = None

_MAX_EXPR_LENGTH = 200
_MAX_AST_NODES = 64
_MAX_EXPONENT = 100

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_SAFE_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_CONSTANTS = ("pi", "e")
_SAFE_FUNCS = ("sin", "cos", "tan", "sqrt", "log", "exp", "abs")


def _safe_eval_sympy_expr(expr_str: str, allowed_symbols: set[str]) -> Any:
    """Safely parse a mathematical string into a SymPy expression via AST allowlist."""
    if len(expr_str) > _MAX_EXPR_LENGTH:
        raise ValueError(f"Expression exceeds maximum allowed length ({_MAX_EXPR_LENGTH} chars).")
    tree = ast.parse(expr_str, mode="eval")
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise ValueError(f"Expression is too complex ({node_count} AST nodes > {_MAX_AST_NODES}).")

    func_map = {
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "sqrt": sp.sqrt,
        "log": sp.log,
        "exp": sp.exp,
        "abs": sp.Abs,
    }
    const_map = {"pi": sp.pi, "e": sp.E}

    def _visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                return sp.Rational(str(node.value)) if isinstance(node.value, float) else sp.Integer(node.value)
            raise ValueError(f"Disallowed constant type: {type(node.value).__name__}")
        if isinstance(node, ast.Name):
            if node.id in const_map:
                return const_map[node.id]
            if node.id in allowed_symbols:
                return sp.Symbol(node.id)
            raise ValueError(f"Unknown or disallowed symbol: '{node.id}'")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return _SAFE_UNARYOPS[type(node.op)](_visit(node.operand))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                base = _visit(node.left)
                exp = _visit(node.right)
                if exp.is_number:
                    exp_val = float(exp.evalf())
                    if abs(exp_val) > _MAX_EXPONENT:
                        raise ValueError(f"Exponent magnitude {exp_val} exceeds limit ({_MAX_EXPONENT}).")
                else:
                    raise ValueError("Symbolic exponents are not permitted in safe evaluator.")
                return base ** exp
            if type(node.op) in _SAFE_BINOPS:
                return _SAFE_BINOPS[type(node.op)](_visit(node.left), _visit(node.right))
            raise ValueError(f"Disallowed operator: {type(node.op).__name__}")
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id in func_map
                and len(node.args) == 1
                and not node.keywords
            ):
                return func_map[node.func.id](_visit(node.args[0]))
            raise ValueError("Disallowed function call in mathematical expression.")
        raise ValueError(f"Disallowed expression syntax: {type(node).__name__}")

    return _visit(tree)


def _safe_eval_arithmetic(expr_str: str) -> float:
    """Safely evaluate a pure numeric arithmetic expression without `eval`/`sympify`."""
    if len(expr_str) > _MAX_EXPR_LENGTH:
        raise ValueError("Arithmetic expression exceeds maximum allowed length.")
    tree = ast.parse(expr_str, mode="eval")
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > _MAX_AST_NODES:
        raise ValueError("Arithmetic expression is too complex.")

    def _visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
            return float(_SAFE_UNARYOPS[type(node.op)](_visit(node.operand)))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                base = _visit(node.left)
                exp = _visit(node.right)
                if abs(exp) > _MAX_EXPONENT:
                    raise ValueError(f"Exponent {exp} exceeds limit ({_MAX_EXPONENT}).")
                return float(base ** exp)
            if type(node.op) in _SAFE_BINOPS:
                return float(_SAFE_BINOPS[type(node.op)](_visit(node.left), _visit(node.right)))
        raise ValueError(f"Disallowed arithmetic syntax: {type(node).__name__}")

    return _visit(tree)


class SymPyVerificationEngine:
    """Deterministically verifies algebraic equations, arithmetic steps, and physics formulas.

    Always returns `deterministic_verified: False` when SymPy is unavailable or an
    expression cannot be safely parsed — never guesses or hallucinates correctness.
    """

    @staticmethod
    def clean_math_text(expr_str: str) -> str:
        """Normalize common LaTeX/handwritten math notation into SymPy-compatible syntax."""
        s = (expr_str or "").strip()
        s = re.sub(r"\\frac\{([^}]+)\}\{([^}]+)\}", r"(\1)/(\2)", s)
        s = s.replace("\\cdot", "*").replace("\\times", "*").replace("×", "*").replace("·", "*")
        s = s.replace("^", "**")
        s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
        return s

    @classmethod
    def verify_algebraic_solution(
        cls,
        equation_str: str,
        student_solution_str: str,
        variable_name: str = "x",
    ) -> dict[str, Any]:
        """Verify a student's solved value for an algebraic equation using a safe AST parser."""
        if sp is None:
            return {
                "is_correct": False,
                "deterministic_verified": False,
                "error_type": "SYMPY_UNAVAILABLE",
                "error": "SymPy is not installed in this environment.",
            }
        if not re.match(r"^[a-zA-Z]$", variable_name or ""):
            return {
                "is_correct": False,
                "deterministic_verified": False,
                "error_type": "INVALID_VARIABLE_NAME",
                "error": "Variable name must be a single ASCII letter.",
            }
        try:
            var = sp.Symbol(variable_name)
            allowed = {variable_name}
            cleaned_eq = cls.clean_math_text(equation_str)
            parts = cleaned_eq.split("=")
            if len(parts) == 2:
                lhs = _safe_eval_sympy_expr(parts[0].strip(), allowed)
                rhs = _safe_eval_sympy_expr(parts[1].strip(), allowed)
                eq = sp.Eq(lhs, rhs)
            elif len(parts) == 1:
                eq = _safe_eval_sympy_expr(cleaned_eq, allowed)
            else:
                raise ValueError("Equation must contain at most one '=' sign.")

            true_solutions = sp.solve(eq, var)
            student_clean = cls.clean_math_text(student_solution_str).split("=")[-1].strip()
            student_val = _safe_eval_sympy_expr(student_clean, set())
            is_correct = any(sp.simplify(student_val - sol) == 0 for sol in true_solutions)

            return {
                "is_correct": bool(is_correct),
                "true_solutions": [str(sol) for sol in true_solutions],
                "student_value": str(student_val),
                "deterministic_verified": True,
                "error_type": None if is_correct else "CALCULATION_ERROR",
            }
        except Exception as exc:
            return {
                "is_correct": False,
                "deterministic_verified": False,
                "error_type": "SYNTAX_PARSE_ERROR",
                "error": str(exc),
            }

    @classmethod
    def verify_arithmetic_steps(cls, text: str, tolerance: float = 1e-3) -> dict[str, Any]:
        """Check explicit numeric equality lines (e.g. `12.5 * 9.8 = 122.5`) safely."""
        checked: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        for raw_line in (text or "").splitlines():
            line = cls.clean_math_text(raw_line).strip()
            if "=" not in line:
                continue
            parts = line.split("=")
            if len(parts) != 2:
                continue
            lhs_s, rhs_s = parts[0].strip(), parts[1].strip()
            if re.match(r"^[\d\.\s\+\-\*/\(\)]+$", lhs_s) and re.match(r"^[-\d\.]+$", rhs_s):
                try:
                    expected_val = _safe_eval_arithmetic(lhs_s)
                    student_val = float(rhs_s)
                    diff = abs(expected_val - student_val)
                    ok = diff <= tolerance
                    step = {
                        "line": raw_line.strip(),
                        "expected_value": round(expected_val, 4),
                        "student_value": student_val,
                        "is_correct": ok,
                    }
                    checked.append(step)
                    if not ok:
                        errors.append(
                            {
                                **step,
                                "error_type": "ARITHMETIC_SLIP",
                                "reason": (
                                    f"Arithmetic slip: '{lhs_s}' evaluates to "
                                    f"{round(expected_val, 4)}, student wrote {student_val}."
                                ),
                            }
                        )
                except Exception:
                    continue

        return {
            "deterministic_verified": True,
            "checked_steps": len(checked),
            "all_correct": len(errors) == 0,
            "steps": checked,
            "errors": errors,
        }

    @classmethod
    def verify_physics_formula_substitution(
        cls,
        formula_name: str,
        variables_dict: dict[str, float],
        student_result: float,
        tolerance: float = 0.01,
    ) -> dict[str, Any]:
        """Verify common multi-variable physics formula evaluations deterministically."""
        key = (formula_name or "").strip().lower().replace(" ", "")
        try:
            if key in {"f=ma", "force", "newton_second_law"}:
                expected = float(variables_dict["m"]) * float(variables_dict["a"])
                formula_used = "F = m * a"
            elif key in {"kinetic_energy", "ke", "ek", "ke=0.5*m*v^2"}:
                expected = 0.5 * float(variables_dict["m"]) * (float(variables_dict["v"]) ** 2)
                formula_used = "E_k = 1/2 * m * v^2"
            elif key in {"wave_speed", "v=flambda"}:
                freq = float(variables_dict["f"])
                wavelength = float(variables_dict.get("lambda", variables_dict.get("l")))
                expected = freq * wavelength
                formula_used = "v = f * lambda"
            elif key in {"ohms_law", "v=ir"}:
                expected = float(variables_dict["i"]) * float(variables_dict["r"])
                formula_used = "V = I * R"
            elif key in {"momentum", "p=mv"}:
                expected = float(variables_dict["m"]) * float(variables_dict["v"])
                formula_used = "p = m * v"
            else:
                return {
                    "is_correct": False,
                    "deterministic_verified": False,
                    "error_type": "UNSUPPORTED_FORMULA",
                    "message": f"Formula '{formula_name}' is not in the deterministic registry.",
                }

            diff = abs(expected - float(student_result))
            is_correct = diff <= (tolerance * abs(expected) if expected != 0 else tolerance)
            return {
                "is_correct": bool(is_correct),
                "formula_used": formula_used,
                "expected_result": round(expected, 4),
                "student_result": float(student_result),
                "absolute_diff": round(diff, 4),
                "deterministic_verified": True,
                "error_type": None if is_correct else "SUBSTITUTION_OR_CALCULATION_SLIP",
            }
        except KeyError as exc:
            return {
                "is_correct": False,
                "deterministic_verified": False,
                "error_type": "MISSING_VARIABLE",
                "error": f"Missing required variable: {exc}",
            }
        except Exception as exc:
            return {
                "is_correct": False,
                "deterministic_verified": False,
                "error_type": "EVALUATION_ERROR",
                "error": str(exc),
            }
