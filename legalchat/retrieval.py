"""Swappable precedent-retrieval backends.

Two backends satisfy one `Retriever` interface so the rest of the app never
cares which is in use (hybrid design):

- `OpenAIFileSearchRetriever`: retrieval happens *inside* the model call, via the
  OpenAI Responses `file_search` tool over a hosted vector store. Simplest; the
  current shipping behavior.
- `LocalBertRetriever`: retrieves top-k precedent "flaws" locally with Legal-BERT
  cosine similarity, then the caller injects them into the prompt as context.

The interface unifies both by exposing:
- `tools()`         -> tool configs to pass to the Responses API (empty for local)
- `context_for(t)`  -> extra precedent text to inject into the prompt (empty for openai)

so `analysis.review_contract` can drive either backend with the same code path.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Protocol

from .config import settings


class Retriever(Protocol):
    name: str

    def tools(self) -> list[dict]:
        """Tool configs to pass to the Responses API (retrieval-inside-model)."""
        ...

    def context_for(self, contract_text: str) -> str:
        """Precedent context to inject into the prompt (retrieve-then-inject)."""
        ...


@dataclass
class OpenAIFileSearchRetriever:
    """Hosted vector-store retrieval via the Responses `file_search` tool."""

    vector_store_id: str
    max_num_results: int = 15
    name: str = "openai"

    def tools(self) -> list[dict]:
        if not self.vector_store_id:
            raise ValueError(
                "VECTOR_STORE_ID is not set; the openai retrieval backend needs a "
                "hosted vector store. Set it in .env or run ingest.py to create one."
            )
        return [{
            "type": "file_search",
            "vector_store_ids": [self.vector_store_id],
            "max_num_results": self.max_num_results,
        }]

    def context_for(self, contract_text: str) -> str:
        return ""  # the model retrieves on its own via the tool


@dataclass
class LocalBertRetriever:
    """Legal-BERT cosine retrieval over a local ruling-flaw corpus.

    Expects, under `data_dir`:
      rulings/case_embeddings.csv          precomputed flaw embeddings
      rulings/Trial_678_rulings_output/*.json   the source rulings (with `flaws`)

    Build case_embeddings.csv with `python ingest.py --backend local`.
    Heavy deps (torch/transformers) are imported lazily so the openai backend
    stays lightweight.
    """

    data_dir: str
    top_k: int = 5
    name: str = "local"

    def _embeddings_path(self) -> str:
        return os.path.join(self.data_dir, "rulings", "case_embeddings.csv")

    def _rulings_dir(self) -> str:
        return os.path.join(self.data_dir, "rulings", "Trial_678_rulings_output")

    def _require_corpus(self) -> None:
        if not os.path.exists(self._embeddings_path()):
            raise FileNotFoundError(
                f"Local corpus not found at {self._embeddings_path()}. Recover the "
                "ruling corpus into data/ and run `python ingest.py --backend local`."
            )

    def tools(self) -> list[dict]:
        return []  # retrieval is done here, not by the model

    def context_for(self, contract_text: str) -> str:
        self._require_corpus()

        import numpy as np
        import pandas as pd
        from sklearn.metrics.pairwise import cosine_similarity

        from .embeddings import get_embedding, split_paragraphs_merge_short

        chunks = split_paragraphs_merge_short(contract_text)
        contract_matrix = np.vstack([get_embedding(c) for c in chunks])

        df_ruling = pd.read_csv(self._embeddings_path())
        ruling_matrix = df_ruling.drop(columns=["case", "flaw_index"])

        sims = cosine_similarity(contract_matrix, ruling_matrix)  # (chunks, flaws)
        # Best flaw per (chunk, flaw) pair, flattened, take the global top-k.
        flat = [
            (i, j, sims[i, j])
            for i in range(sims.shape[0])
            for j in range(sims.shape[1])
        ]
        flat.sort(key=lambda t: t[2], reverse=True)

        blocks = []
        for rank, (ci, ri, score) in enumerate(flat[: self.top_k], start=1):
            case = str(df_ruling.iloc[ri]["case"])
            flaw_index = int(df_ruling.iloc[ri]["flaw_index"])
            flaw_text = self._load_flaw_text(case, flaw_index)
            blocks.append(
                f"[Precedent {rank}] case={case} flaw_index={flaw_index} "
                f"(similarity={score:.3f})\n"
                f"Matched contract excerpt:\n{chunks[ci][:800]}\n"
                f"Precedent flaw:\n{flaw_text[:1200]}"
            )

        return (
            "Retrieved precedents from the local corpus (use these as the case "
            "grounding for your analysis):\n\n" + "\n\n".join(blocks)
        )

    def _load_flaw_text(self, case_filename: str, flaw_index: int) -> str:
        path = os.path.join(self._rulings_dir(), case_filename)
        try:
            with open(path, "r") as f:
                data = json.load(f)
            return str(data["flaws"][flaw_index])
        except (OSError, KeyError, IndexError, json.JSONDecodeError):
            return "(flaw text unavailable)"


def get_retriever() -> Retriever:
    """Factory: pick the backend from settings.retrieval_backend."""
    backend = settings.retrieval_backend
    if backend == "openai":
        return OpenAIFileSearchRetriever(vector_store_id=settings.vector_store_id)
    if backend == "local":
        return LocalBertRetriever(data_dir=settings.data_dir)
    raise ValueError(
        f"Unknown RETRIEVAL_BACKEND={backend!r}; expected 'openai' or 'local'."
    )
