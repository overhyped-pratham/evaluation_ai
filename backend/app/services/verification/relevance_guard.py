"""Deterministic subject-match and question-overlap relevance guard (adapted from Parikshak)."""
from __future__ import annotations

import re
from typing import Any


_DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "computer science": [
        "algorithm", "cloud", "distributed", "kubernetes", "docker", "mapreduce", "hadoop",
        "raft", "paxos", "cap theorem", "pacelc", "hypervisor", "virtualization", "container",
        "database", "sql", "dbms", "operating system", "network", "tcp", "http",
        "compiler", "automata", "cyber", "cryptography", "encryption", "python", "java",
        "node", "pod", "namenode", "datanode", "hdfs", "consensus", "latency", "throughput",
        "api", "microservice", "server", "client", "memory", "cpu", "thread", "process", "binary",
    ],
    "mathematics": [
        "derivative", "integral", "matrix", "determinant", "eigenvalue", "theorem", "proof",
        "equation", "polynomial", "calculus", "differential", "vector", "limit", "series",
        "probability", "variance", "sin", "cos", "tan", "logarithm", "lemma", "gamma", "beta",
        "laplace", "fourier", "algebra", "geometry", "trigonometry", "gradient",
    ],
    "physics": [
        "force", "mass", "acceleration", "newton", "momentum", "velocity", "energy", "joule",
        "work", "power", "watt", "thermodynamics", "adiabatic", "entropy", "voltage", "current",
        "resistance", "ohm", "magnetic", "electric", "wave", "frequency", "wavelength", "optics",
        "quantum", "relativity", "oscillator", "harmonic", "gravity", "kinematics", "pressure",
    ],
    "chemistry": [
        "molecule", "atom", "electron", "proton", "reaction", "enthalpy", "mole", "molarity",
        "acid", "base", "ph", "oxidation", "reduction", "catalyst", "bond", "covalent", "ionic",
        "orbital", "periodic", "organic", "polymer", "alkane", "benzene", "stoichiometry",
    ],
    "biology": [
        "cell", "dna", "rna", "protein", "mitosis", "meiosis", "enzyme", "photosynthesis",
        "respiration", "chromosome", "gene", "evolution", "neuron", "hormone", "organ", "tissue",
    ],
    "social science": [
        "history", "constitution", "parliament", "democracy", "economy", "gdp", "inflation",
        "treaty", "revolution", "empire", "geography", "climate", "monsoon", "river", "rights",
        "article", "amendment", "sociology", "policy", "government",
    ],
    "english": [
        "essay", "poem", "poetry", "stanza", "metaphor", "simile", "grammar", "tense", "verb",
        "noun", "adjective", "passage", "comprehension", "author", "novel", "character", "theme",
    ],
    "hindi": [
        "कविता", "भावार्थ", "व्याकरण", "संधि", "समास", "अलंकार", "निबंध", "लेखक", "कहानी", "उपसर्ग",
    ],
}

_STOPWORDS = {
    "explain", "describe", "define", "write", "state", "compare", "between",
    "detail", "using", "about", "which", "their", "given", "question",
    "answer", "marks", "following", "systems", "system",
}


def normalize_subject_bucket(subject: str) -> str:
    s = (subject or "").lower()
    if (
        any(
            k in s
            for k in [
                "cloud", "distributed", "computer", "computing", "software", "cyber",
                "database", "dbms", "network", "compiler", "algorithm", "cs-",
                "information technology", "machine learning",
            ]
        )
        or re.search(r"\b(it|ai|bca|mca|btech)\b", s)
    ):
        return "computer science"
    if any(k in s for k in ["math", "calculus", "algebra", "geometry", "trigonometry", "statistic"]):
        return "mathematics"
    if any(k in s for k in ["physic", "mechanics", "optics", "thermo"]):
        return "physics"
    if any(k in s for k in ["chem", "organic", "inorganic"]):
        return "chemistry"
    if any(k in s for k in ["bio", "botany", "zoology"]):
        return "biology"
    if any(k in s for k in ["social", "history", "geography", "civics", "political", "economics", "sociology"]):
        return "social science"
    if any(k in s for k in ["english", "literature", "grammar", "poetry"]):
        return "english"
    if any(k in s for k in ["hindi", "हिंदी", "sanskrit", "संस्कृत"]):
        return "hindi"
    return "general"


class DocumentRelevanceGuard:
    """Deterministic intake validator to catch wrong-subject or empty/irrelevant uploads."""

    @classmethod
    def validate(
        cls,
        student_text: str,
        expected_subject: str,
        questions: list[str] | None = None,
        ocr_confidence: float | None = None,
    ) -> dict[str, Any]:
        cleaned = (student_text or "").strip()
        if len(cleaned) < 15:
            return {
                "is_valid": False,
                "is_subject_match": False,
                "is_relevant_to_questions": False,
                "detected_subject": "Unknown / Unreadable",
                "expected_subject": expected_subject,
                "relevance_score": 0,
                "verdict": "LOW_QUALITY_OCR",
                "reason": "Too little readable text detected to evaluate as an answer sheet.",
            }

        lower = cleaned.lower()
        expected_bucket = normalize_subject_bucket(expected_subject)

        scores: dict[str, int] = {}
        for bucket, kws in _DOMAIN_KEYWORDS.items():
            scores[bucket] = sum(1 for kw in kws if re.search(rf"\b{re.escape(kw)}\b", lower))

        expected_score = scores.get(expected_bucket, 0)
        best_other_bucket = max(
            (b for b in scores if b != expected_bucket),
            key=lambda b: scores[b],
            default="",
        )
        best_other_score = scores.get(best_other_bucket, 0)

        q_tokens = set(re.findall(r"\b[a-zA-Z]{5,}\b", " ".join(questions or []).lower())) - _STOPWORDS
        q_hits = sum(1 for t in q_tokens if re.search(rf"\b{re.escape(t)}\b", lower))

        if expected_score == 0 and q_hits == 0:
            if best_other_score >= 2:
                return {
                    "is_valid": False,
                    "is_subject_match": False,
                    "is_relevant_to_questions": False,
                    "detected_subject": best_other_bucket.title(),
                    "expected_subject": expected_subject,
                    "relevance_score": 10,
                    "verdict": "SUBJECT_MISMATCH",
                    "reason": (
                        f"Subject mismatch: content appears to belong to '{best_other_bucket.title()}', "
                        f"not '{expected_subject}'."
                    ),
                }
            low_ocr = ocr_confidence is not None and ocr_confidence < 0.72
            return {
                "is_valid": False,
                "is_subject_match": False,
                "is_relevant_to_questions": False,
                "detected_subject": "Unrelated / Non-Exam Content",
                "expected_subject": expected_subject,
                "relevance_score": 5,
                "verdict": "LOW_QUALITY_OCR" if low_ocr else "IRRELEVANT_DOCUMENT",
                "reason": (
                    f"Extracted content does not match '{expected_subject}' "
                    "or any question in the active question paper."
                ),
            }

        if best_other_score >= expected_score + 3 and q_hits == 0:
            return {
                "is_valid": False,
                "is_subject_match": False,
                "is_relevant_to_questions": False,
                "detected_subject": best_other_bucket.title(),
                "expected_subject": expected_subject,
                "relevance_score": 20,
                "verdict": "SUBJECT_MISMATCH",
                "reason": (
                    f"Content strongly matches '{best_other_bucket.title()}' "
                    f"instead of '{expected_subject}'."
                ),
            }

        return {
            "is_valid": True,
            "is_subject_match": True,
            "is_relevant_to_questions": True,
            "detected_subject": expected_subject,
            "expected_subject": expected_subject,
            "relevance_score": min(100, 40 + expected_score * 10 + q_hits * 10),
            "verdict": "MATCH",
            "reason": f"Content matches expected subject '{expected_subject}'.",
        }
