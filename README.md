#

Customer support teams need answers that are grounded in policy documents, not answers that sound plausible but invent rules. This project is a retrieval-augmented generation assistant for e-commerce support questions with citations, retrieved evidence, and evaluation metrics.

## Goal

Build a small but realistic RAG system that:

- Answers questions from policy documents.
- Returns citations and retrieved chunks.
- Refuses unsupported questions.
- Measures retrieval quality, abstention behavior, and latency.

## Architecture

Documents -> chunking -> embeddings -> vector index -> retrieval -> grounded answer -> citations -> evaluation

The current MVP uses markdown policy documents, section-aware chunking, local embeddings, a persistent JSON vector index, and FastAPI endpoints. It supports `sentence-transformers` when installed and falls back to a deterministic hashing embedder for zero-cost local runs and tests.

## Dataset

The sample knowledge base is in [data/raw](/Users/alantouze/rag/data/raw):

- `shipping_policy.md`
- `returns_policy.md`
- `payment_policy.md`
- `cancellation_policy.md`
- `account_help.md`

The evaluation set is [data/eval/questions.csv](/Users/alantouze/rag/data/eval/questions.csv). It includes answerable and unanswerable questions so the system can be tested for hallucination-resistant behavior.

## API

Start the service:

```bash
cd /Users/alantouze/rag
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --reload
```

Ingest documents:

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"strategy":"section","chunk_size":120,"overlap":25}'
```

Ask a question:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Can I cancel my order after it ships?","top_k":4}'
```

Example response shape:

```json
{
  "answer": "Once an order has shipped, it cannot be canceled.",
  "citations": [
    {
      "source": "cancellation_policy.md",
      "section": "Canceling an Order",
      "chunk_id": "cancellation_policy.md:Canceling an Order:0",
      "text": "Customers can cancel an order..."
    }
  ],
  "grounding": {
    "status": "supported",
    "support_level": "strong",
    "evidence_count": 1
  },
  "retrieved_chunks": [],
  "latency_ms": 42
}
```

Run evaluation:

```bash
python -m backend.app.ingestion
python -m backend.app.evaluation
```

Or through the API:

```bash
curl -X POST "http://localhost:8000/evaluate?top_k=4"
```

## Metrics

Retrieval metrics:

- `Recall@k`: whether the expected source appears in the top-k retrieved chunks.
- `MRR`: how highly the expected source ranks.
- `Precision@k`: approximate relevance of retrieved chunks based on source and expected keywords.

Answer behavior:

- `abstention_accuracy`: whether unanswerable questions are refused.
- `grounding.status`: whether the answer is supported by retrieved context.

Operational metrics:

- `latency_ms` per query.
- `average_retrieval_latency_ms` during evaluation.

## Experiments To Run

Recommended first comparisons:

| Experiment        | Values                                                     |
| ----------------- | ---------------------------------------------------------- |
| Chunking strategy | `section`, `fixed`                                         |
| Chunk size        | `80`, `120`, `200`                                         |
| Top-k             | `2`, `4`, `6`                                              |
| Embeddings        | hashing fallback, `all-MiniLM-L6-v2`, later `bge-small-en` |

Record results in [reports/evaluation_results.md](/Users/alantouze/rag/reports/evaluation_results.md) and concrete misses in [reports/failure_analysis.md](/Users/alantouze/rag/reports/failure_analysis.md).

## Docker

```bash
cp .env.example .env
docker compose up --build
```

Then open `http://localhost:8000/docs`.

## Project Roadmap

Phase 1:

- Markdown ingestion
- Section-aware chunking
- Embeddings
- Vector retrieval
- FastAPI `/query`
- Citations and retrieved evidence

Phase 2:

- 50-100 labeled eval questions
- Recall@k, MRR, Precision@k
- Abstention checks
- Latency reporting
- Failure analysis

Phase 3:

- React or Next.js frontend
- Citation cards
- Retrieved evidence/debug panel
- User feedback buttons

Phase 4:

- Reranking
- Embedding model comparison
- Local LLM benchmark
- Fine-tuned reranker

## Resume Bullets

- Built a retrieval-augmented generation support assistant using FastAPI, local embeddings, vector search, and LLM-ready grounded generation to answer e-commerce policy questions with source citations.
- Created an evaluation pipeline for labeled support questions measuring Recall@k, MRR, Precision@k, abstention accuracy, and retrieval latency.
- Designed a hallucination-resistant answer flow that refuses unsupported questions and exposes retrieved evidence for debugging.
