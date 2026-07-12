"""Central configuration, read from the environment (see .env.example).

Import `settings` anywhere you need config; nothing else in the package reads
os.environ directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    vector_store_id: str
    review_model: str
    eval_model: str
    # Which retrieval backend to use: "openai" (hosted file_search) or "local"
    # (Legal-BERT flaw corpus). See legalchat.retrieval.
    retrieval_backend: str
    # Root of the local precedent corpus (used by the "local" backend).
    data_dir: str

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
            vector_store_id=os.environ.get("VECTOR_STORE_ID", ""),
            review_model=os.environ.get("REVIEW_MODEL", "o4-mini"),
            eval_model=os.environ.get("EVAL_MODEL", "o4-mini"),
            retrieval_backend=os.environ.get("RETRIEVAL_BACKEND", "openai"),
            data_dir=os.environ.get("DATA_DIR", "data"),
        )


settings = Settings.from_env()
