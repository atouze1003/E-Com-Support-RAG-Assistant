from __future__ import annotations

from pathlib import Path

from backend.app.chunking import chunk_documents, load_markdown_documents
from backend.app.config import settings
from backend.app.embeddings import EmbeddingModel, get_embedding_model
from backend.app.retrieval import VectorIndex


def ingest_documents(
    raw_dir: Path = settings.raw_data_dir,
    index_path: Path = settings.vector_index_path,
    strategy: str = "section",
    chunk_size: int = 120,
    overlap: int = 25,
    embedding_model: EmbeddingModel | None = None,
) -> dict[str, object]:
    documents = load_markdown_documents(raw_dir)
    chunks = chunk_documents(
        documents=documents,
        strategy=strategy,
        chunk_size=chunk_size,
        overlap=overlap,
    )
    embedder = embedding_model or get_embedding_model()
    embeddings = embedder.embed([chunk.text for chunk in chunks])
    VectorIndex.build(chunks, embeddings).save(index_path)
    return {
        "chunks_indexed": len(chunks),
        "sources": sorted(documents.keys()),
        "strategy": strategy,
        "chunk_size": chunk_size,
        "overlap": overlap,
    }


def main() -> None:
    result = ingest_documents()
    print(result)


if __name__ == "__main__":
    main()
