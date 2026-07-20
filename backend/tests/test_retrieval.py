from backend.app.chunking import DocumentChunk
from backend.app.embeddings import HashingEmbeddingModel
from backend.app.retrieval import VectorIndex


def test_vector_search_returns_best_matching_source() -> None:
    embedder = HashingEmbeddingModel()
    chunks = [
        DocumentChunk(
            chunk_id="returns:0",
            text="Eligible items may be returned within 30 days of delivery.",
            source="returns_policy.md",
            section="Return Window",
        ),
        DocumentChunk(
            chunk_id="shipping:0",
            text="Standard shipping usually arrives within 3 to 5 business days.",
            source="shipping_policy.md",
            section="Standard Shipping",
        ),
    ]
    index = VectorIndex.build(chunks, embedder.embed([chunk.text for chunk in chunks]))

    results = index.search(embedder.embed(["How long do returns take?"])[0], top_k=1)

    assert results[0].chunk.source == "returns_policy.md"
