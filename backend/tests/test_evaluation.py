from pathlib import Path

from backend.app.chunking import DocumentChunk
from backend.app.embeddings import HashingEmbeddingModel
from backend.app.evaluation import evaluate
from backend.app.retrieval import VectorIndex


def test_evaluation_computes_retrieval_metrics(tmp_path: Path) -> None:
    eval_path = tmp_path / "questions.csv"
    eval_path.write_text(
        "question,expected_source,answerable,expected_keywords\n"
        "How long is standard shipping?,shipping_policy.md,true,3 to 5 business days\n",
        encoding="utf-8",
    )
    index_path = tmp_path / "index.json"
    embedder = HashingEmbeddingModel()
    chunks = [
        DocumentChunk(
            chunk_id="shipping:0",
            text="Standard shipping arrives within 3 to 5 business days.",
            source="shipping_policy.md",
            section="Standard Shipping",
        )
    ]
    VectorIndex.build(chunks, embedder.embed([chunk.text for chunk in chunks])).save(index_path)

    result = evaluate(
        top_k=1,
        eval_path=eval_path,
        index_path=index_path,
        embedding_model=embedder,
    )

    assert result["recall_at_k"] == 1.0
    assert result["mrr"] == 1.0
