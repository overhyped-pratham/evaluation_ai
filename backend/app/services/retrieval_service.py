"""Phase 2 textbook RAG retrieval service using BGE-M3 + FAISS (§10.1, Appendix A8).

IMPORTANT:
- Does NOT download large model weights automatically on import.
- Retrieved passages are grounding context only; any RAG-drafted reference answer
  MUST be approved by a teacher before it can be used for grading.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class RetrievalUnavailableError(RuntimeError):
    """Raised when optional BGE-M3 / FAISS dependencies or index are not ready."""


@dataclass
class TextbookChunk:
    chunk_id: str
    source_title: str
    edition: str
    page: int
    text: str


@dataclass
class RetrievedPassage:
    chunk: TextbookChunk
    score: float


class EmbeddingProvider(Protocol):
    model_id: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


class BgeM3EmbeddingAdapter:
    """Lazy-loading adapter for BAAI/bge-m3 (never downloads weights unless called explicitly)."""

    model_id = "BAAI/bge-m3"

    def __init__(self) -> None:
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RetrievalUnavailableError(
                "sentence-transformers is not installed. Run BGE-M3 indexing in Kaggle "
                "or install optional RAG dependencies before enabling textbook retrieval."
            ) from exc
        self._model = SentenceTransformer(self.model_id)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self._ensure_loaded()
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [v.tolist() for v in vectors]


class TextbookRetriever:
    """Auditable FAISS-backed retriever storing source title, edition, page, and chunk_id."""

    def __init__(self, index_dir: Path, embedding_provider: EmbeddingProvider | None = None) -> None:
        self.index_dir = Path(index_dir)
        self.embedding_provider = embedding_provider or BgeM3EmbeddingAdapter()
        self.chunks_path = self.index_dir / "chunks.json"
        self.faiss_path = self.index_dir / "index.faiss"

    def build_index(self, chunks: list[TextbookChunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build textbook index from zero chunks.")
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise RetrievalUnavailableError(
                "faiss-cpu is not installed in this environment. Build the index in Kaggle "
                "or a compatible Python environment."
            ) from exc

        vectors = np.asarray(self.embedding_provider.embed_texts([c.text for c in chunks]), dtype="float32")
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise ValueError("Embedding output shape mismatch.")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)

        self.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(self.faiss_path))
        self.chunks_path.write_text(
            json.dumps([c.__dict__ for c in chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.35) -> list[RetrievedPassage]:
        if not self.faiss_path.exists() or not self.chunks_path.exists():
            raise RetrievalUnavailableError(
                f"Textbook FAISS index not found at {self.index_dir}."
            )
        try:
            import faiss
            import numpy as np
        except ImportError as exc:
            raise RetrievalUnavailableError("faiss-cpu is not installed.") from exc

        index = faiss.read_index(str(self.faiss_path))
        raw_chunks = json.loads(self.chunks_path.read_text(encoding="utf-8"))
        chunks = [TextbookChunk(**item) for item in raw_chunks]

        q_vec = np.asarray(self.embedding_provider.embed_texts([query]), dtype="float32")
        faiss.normalize_L2(q_vec)
        scores, indices = index.search(q_vec, min(top_k, len(chunks)))

        passages: list[RetrievedPassage] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or float(score) < min_score:
                continue
            passages.append(RetrievedPassage(chunk=chunks[int(idx)], score=round(float(score), 4)))
        return passages
