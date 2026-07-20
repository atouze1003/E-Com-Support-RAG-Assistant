from __future__ import annotations

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    strategy: str = Field(default="section", pattern="^(section|fixed)$")
    chunk_size: int = Field(default=120, ge=40, le=1000)
    overlap: int = Field(default=25, ge=0, le=250)


class IngestResponse(BaseModel):
    chunks_indexed: int
    sources: list[str]
    strategy: str
    chunk_size: int
    overlap: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=4, ge=1, le=10)


class Citation(BaseModel):
    source: str
    section: str | None = None
    chunk_id: str
    text: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    source: str
    section: str | None = None
    score: float
    text: str


class Grounding(BaseModel):
    status: str
    support_level: str
    evidence_count: int


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    grounding: Grounding
    retrieved_chunks: list[RetrievedChunk]
    latency_ms: int


class MetricsResponse(BaseModel):
    queries_served: int
    average_latency_ms: float


class EvaluationResponse(BaseModel):
    questions: int
    recall_at_k: float
    mrr: float
    precision_at_k: float
    abstention_accuracy: float | None
    average_retrieval_latency_ms: float
