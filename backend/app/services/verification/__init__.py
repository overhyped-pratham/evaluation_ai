"""Deterministic verification engines adapted from Parikshak for EvalAI.

All engines produce read-only advisory signals for teachers — they never
fabricate scores, override rubrics, or auto-approve student sheets.
"""
from app.services.verification.concept_graph import ConceptGraphExtractor
from app.services.verification.language_check import LanguageCheckEngine
from app.services.verification.relevance_guard import DocumentRelevanceGuard
from app.services.verification.sympy_verifier import SymPyVerificationEngine
from app.services.verification.unit_verifier import UnitVerificationEngine

__all__ = [
    "ConceptGraphExtractor",
    "DocumentRelevanceGuard",
    "LanguageCheckEngine",
    "SymPyVerificationEngine",
    "UnitVerificationEngine",
]
