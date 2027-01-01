"""Concept graph extractor and advisory coverage evaluator (adapted from Parikshak)."""
from __future__ import annotations

import re
from typing import Any


class ConceptGraphExtractor:
    """Builds a lightweight directed concept graph from a reference answer/key."""

    STOPWORDS = {
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "with",
        "by", "about", "against", "between", "into", "through", "during", "before",
        "after", "above", "below", "from", "up", "down", "of", "off", "over", "under",
        "again", "further", "then", "once", "here", "there", "when", "where", "why",
        "how", "all", "any", "both", "each", "few", "more", "most", "other", "some",
        "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
        "can", "will", "just", "should", "now", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "having", "do", "does", "did", "doing", "would",
        "could", "shall", "let", "given", "find", "determine", "calculate", "prove", "hence",
        "that", "this", "these", "those", "states", "state", "equals", "equal", "gives", "using",
    }

    @classmethod
    def build_profile(cls, question_id: str, model_solution_text: str) -> dict[str, Any]:
        """Extract keywords, formulas, and a 3-node directed concept graph from a reference answer."""
        text = (model_solution_text or "").strip()
        words = re.findall(r"[a-zA-Z]{3,}|[a-zA-Z0-9_\^=/\*\+\-]+", text)
        freq: dict[str, int] = {}
        for w in words:
            wl = w.lower()
            if wl not in cls.STOPWORDS and len(wl) > 2 and not wl.isnumeric():
                freq[wl] = freq.get(wl, 0) + 1

        top_keywords = [k.capitalize() for k, _ in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:10]]
        raw_formulas = re.findall(
            r"[a-zA-Z0-9_\(\)\.\^]+\s*=\s*[a-zA-Z0-9_\(\)\.\^\*/+\-]+(?:\s*[\*/+\-]\s*[a-zA-Z0-9_\(\)\.\^\*/+\-]+)*",
            text,
        )
        clean_formulas = sorted({f.strip() for f in raw_formulas if len(f.strip()) > 3})[:5]

        nodes: list[dict[str, Any]] = []
        if top_keywords:
            nodes.append(
                {
                    "id": "c1",
                    "label": f"{top_keywords[0]} Definition / Principle",
                    "category": "Core Principle",
                    "weight": 0.35,
                    "expected_terms": top_keywords[:3],
                }
            )
        c2_label = clean_formulas[0] if clean_formulas else (top_keywords[1] if len(top_keywords) > 1 else "Step Derivation")
        nodes.append(
            {
                "id": "c2",
                "label": f"Working / Derivation ({c2_label})",
                "category": "Step-wise Derivation",
                "weight": 0.40,
                "expected_terms": (top_keywords[2:5] if len(top_keywords) > 4 else top_keywords) + clean_formulas,
            }
        )
        c3_label = f"{top_keywords[-1]} Conclusion" if top_keywords else "Result & Units"
        nodes.append(
            {
                "id": "c3",
                "label": f"Final Result & Interpretation ({c3_label})",
                "category": "Conclusion & Accuracy",
                "weight": 0.25,
                "expected_terms": top_keywords[5:] if len(top_keywords) > 5 else top_keywords[-2:],
            }
        )

        edges = []
        if len(nodes) >= 2:
            edges.append(
                {
                    "source": nodes[0]["id"],
                    "target": nodes[1]["id"],
                    "relationship": "Derives / Leads To",
                }
            )
        if len(nodes) >= 3:
            edges.append(
                {
                    "source": nodes[1]["id"],
                    "target": nodes[2]["id"],
                    "relationship": "Evaluates To",
                }
            )

        return {
            "question_id": question_id,
            "extracted_keywords": top_keywords,
            "formulas_identified": clean_formulas,
            "concept_graph": {
                "nodes": nodes,
                "edges": edges,
                "total_nodes": len(nodes),
            },
        }

    @classmethod
    def evaluate_coverage(
        cls,
        student_text: str,
        profile: dict[str, Any],
    ) -> dict[str, Any]:
        """Compute advisory keyword and concept-node coverage against a concept profile."""
        student_lower = (student_text or "").lower()
        keywords = profile.get("extracted_keywords", [])
        nodes = profile.get("concept_graph", {}).get("nodes", [])

        matched_keywords: list[str] = []
        missing_keywords: list[str] = []
        for kw in keywords:
            kl = kw.lower()
            parts = [p for p in re.findall(r"[a-zA-Z0-9_\^]+", kl) if len(p) > 2]
            if kl in student_lower or any(p in student_lower for p in parts):
                matched_keywords.append(kw)
            else:
                missing_keywords.append(kw)

        covered_nodes: list[str] = []
        missing_nodes: list[str] = []
        for node in nodes:
            expected_terms = node.get("expected_terms", [])
            hits = [
                t
                for t in expected_terms
                if t.lower() in student_lower
                or any(p in student_lower for p in re.findall(r"[a-zA-Z0-9_\^]+", t.lower()) if len(p) > 1)
            ]
            if expected_terms and (len(hits) / len(expected_terms) >= 0.25 or len(hits) >= 1):
                covered_nodes.append(node["label"])
            elif not expected_terms:
                covered_nodes.append(node["label"])
            else:
                missing_nodes.append(node["label"])

        return {
            "advisory_only": True,
            "keyword_match_percentage": round((len(matched_keywords) / max(1, len(keywords))) * 100, 1) if keywords else 0.0,
            "matched_keywords": matched_keywords,
            "missing_keywords": missing_keywords,
            "concept_graph_coverage_percentage": round((len(covered_nodes) / max(1, len(nodes))) * 100, 1) if nodes else 0.0,
            "covered_concept_nodes": covered_nodes,
            "missing_concept_nodes": missing_nodes,
        }
