from __future__ import annotations

import time

from backend.app.config import settings
from backend.app.embeddings import EmbeddingModel, get_embedding_model
from backend.app.generation import generate_answer
from backend.app.retrieval import VectorIndex
from backend.app.schemas import QueryResponse, RetrievedChunk


def answer_question(
    question: str,
    top_k: int = 4,
    embedding_model: EmbeddingModel | None = None,
) -> QueryResponse:
    started = time.perf_counter()
    if not settings.vector_index_path.exists():
        raise FileNotFoundError(
            f"Vector index not found at {settings.vector_index_path}. Run ingestion first."
        )

    embedder = embedding_model or get_embedding_model()
    query_embedding = embedder.embed([question])[0]
    index = VectorIndex.load(settings.vector_index_path)
    results = index.search(query_embedding, top_k=top_k)
    answer, citations, grounding = generate_answer(question, results)
    latency_ms = int((time.perf_counter() - started) * 1000)

    return QueryResponse(
        answer=answer,
        citations=citations,
        grounding=grounding,
        retrieved_chunks=[
            RetrievedChunk(
                chunk_id=result.chunk.chunk_id,
                source=result.chunk.source,
                section=result.chunk.section,
                score=round(result.score, 4),
                text=result.chunk.text,
            )
            for result in results
        ],
        latency_ms=latency_ms,
    )
