from __future__ import annotations

import csv
import time
from dataclasses import dataclass
from pathlib import Path

from backend.app.config import settings
from backend.app.embeddings import EmbeddingModel, get_embedding_model
from backend.app.generation import UNKNOWN_ANSWER, generate_answer
from backend.app.retrieval import VectorIndex


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    expected_source: str
    answerable: bool
    expected_keywords: list[str]


def load_eval_questions(path: Path = settings.eval_data_path) -> list[EvalQuestion]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        questions = []
        for row in reader:
            questions.append(
                EvalQuestion(
                    question=row["question"],
                    expected_source=row["expected_source"],
                    answerable=row["answerable"].lower() == "true",
                    expected_keywords=[
                        item.strip().lower()
                        for item in row.get("expected_keywords", "").split(";")
                        if item.strip()
                    ],
                )
            )
    return questions


def evaluate(
    top_k: int = 4,
    eval_path: Path = settings.eval_data_path,
    index_path: Path = settings.vector_index_path,
    embedding_model: EmbeddingModel | None = None,
) -> dict[str, float | int | None]:
    questions = load_eval_questions(eval_path)
    index = VectorIndex.load(index_path)
    embedder = embedding_model or get_embedding_model()

    source_hits = 0
    reciprocal_ranks: list[float] = []
    precision_scores: list[float] = []
    abstention_results: list[bool] = []
    retrieval_latencies: list[float] = []

    for item in questions:
        started = time.perf_counter()
        query_embedding = embedder.embed([item.question])[0]
        results = index.search(query_embedding, top_k=top_k)
        retrieval_latencies.append((time.perf_counter() - started) * 1000)

        ranks = [
            rank
            for rank, result in enumerate(results, start=1)
            if result.chunk.source == item.expected_source
        ]
        if item.answerable and ranks:
            source_hits += 1
            reciprocal_ranks.append(1.0 / ranks[0])
        elif item.answerable:
            reciprocal_ranks.append(0.0)

        relevant = [
            result
            for result in results
            if result.chunk.source == item.expected_source
            or _contains_keywords(result.chunk.text, item.expected_keywords)
        ]
        precision_scores.append(len(relevant) / max(len(results), 1))

        if not item.answerable:
            answer, _, grounding = generate_answer(item.question, results)
            abstention_results.append(
                grounding.status == "unsupported" or answer == UNKNOWN_ANSWER
            )

    answerable_count = sum(1 for item in questions if item.answerable)
    return {
        "questions": len(questions),
        "recall_at_k": source_hits / max(answerable_count, 1),
        "mrr": sum(reciprocal_ranks) / max(len(reciprocal_ranks), 1),
        "precision_at_k": sum(precision_scores) / max(len(precision_scores), 1),
        "abstention_accuracy": (
            sum(abstention_results) / len(abstention_results)
            if abstention_results
            else None
        ),
        "average_retrieval_latency_ms": (
            sum(retrieval_latencies) / max(len(retrieval_latencies), 1)
        ),
    }


def _contains_keywords(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return bool(keywords) and any(keyword in lowered for keyword in keywords)


def main() -> None:
    print(evaluate())


if __name__ == "__main__":
    main()
