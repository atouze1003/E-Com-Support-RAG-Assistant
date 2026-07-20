from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    raw_data_dir: Path = ROOT_DIR / os.getenv("RAW_DATA_DIR", "data/raw")
    eval_data_path: Path = ROOT_DIR / os.getenv("EVAL_DATA_PATH", "data/eval/questions.csv")
    vector_index_path: Path = ROOT_DIR / os.getenv(
        "VECTOR_INDEX_PATH", "storage/vector_index.json"
    )
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_fallback: str = os.getenv("EMBEDDING_FALLBACK", "hashing")
    generation_provider: str = os.getenv("GENERATION_PROVIDER", "extractive")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None
    openai_model: str = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")


settings = Settings()
