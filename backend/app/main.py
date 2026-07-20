from __future__ import annotations

from fastapi import FastAPI

from backend.app.evaluation import evaluate
from backend.app.ingestion import ingest_documents
from backend.app.rag_pipeline import answer_question
from backend.app.schemas import (
    EvaluationResponse,
    IngestRequest,
    IngestResponse,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
)


app = FastAPI(title="E-Commerce Support RAG Assistant")

_query_count = 0
_latency_total_ms = 0


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    result = ingest_documents(
        strategy=request.strategy,
        chunk_size=request.chunk_size,
        overlap=request.overlap,
    )
    return IngestResponse(**result)


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    global _query_count, _latency_total_ms
    response = answer_question(request.question, top_k=request.top_k)
    _query_count += 1
    _latency_total_ms += response.latency_ms
    return response


@app.post("/evaluate", response_model=EvaluationResponse)
def run_evaluation(top_k: int = 4) -> EvaluationResponse:
    return EvaluationResponse(**evaluate(top_k=top_k))


@app.get("/metrics", response_model=MetricsResponse)
def metrics() -> MetricsResponse:
    average = _latency_total_ms / _query_count if _query_count else 0.0
    return MetricsResponse(queries_served=_query_count, average_latency_ms=average)
