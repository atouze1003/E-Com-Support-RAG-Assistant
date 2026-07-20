# Evaluation Results

This report is intentionally checked in as a template. Run the evaluation pipeline after ingestion and record the results here.

## Baseline

| Configuration | Recall@k | MRR | Precision@k | Abstention Accuracy | Avg Retrieval Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| section chunks, top_k=4, hashing embedder | 1.00 | 0.91 | 0.34 | 1.00 | 0.21 ms |

## Notes

- This baseline uses the deterministic hashing embedder, which is useful for tests but weaker than transformer embeddings.
- Precision@k is low because top-k retrieval intentionally returns extra context; compare this against smaller `top_k` values.
- Add transformer embedding results before using these numbers in a resume bullet.
