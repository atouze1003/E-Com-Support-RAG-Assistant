from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from backend.app.chunking import DocumentChunk


@dataclass(frozen=True)
class SearchResult:
    chunk: DocumentChunk
    score: float


class VectorIndex:
    def __init__(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self.chunks = chunks
        self.embeddings = embeddings

    @classmethod
    def build(cls, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> "VectorIndex":
        return cls(chunks=chunks, embeddings=embeddings)

    @classmethod
    def load(cls, path: Path) -> "VectorIndex":
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [DocumentChunk(**item) for item in payload["chunks"]]
        embeddings = payload["embeddings"]
        return cls(chunks=chunks, embeddings=embeddings)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunks": [asdict(chunk) for chunk in self.chunks],
            "embeddings": self.embeddings,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[SearchResult]:
        scored = [
            SearchResult(chunk=chunk, score=_dot(query_embedding, embedding))
            for chunk, embedding in zip(self.chunks, self.embeddings)
        ]
        return sorted(scored, key=lambda result: result.score, reverse=True)[:top_k]


def _dot(left: list[float], right: list[float]) -> float:
    return sum(a * b for a, b in zip(left, right))
