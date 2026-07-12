"""Reproducibly (re)build the precedent corpus for either retrieval backend.

Local backend  -> embeds ruling "flaws" with Legal-BERT into case_embeddings.csv:
    python ingest.py --backend local

OpenAI backend -> creates a hosted vector store from precedent files and prints
its id (paste into VECTOR_STORE_ID):
    python ingest.py --backend openai

Expected layout under DATA_DIR (default ./data):
    rulings/Trial_678_rulings_output/*.json   source rulings, each with a `flaws` list
    precedents/*.{txt,pdf,docx}               files to upload to the OpenAI store

Recover the corpus into data/ first (it is gitignored and not shipped).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

from legalchat.config import settings


def build_local(data_dir: str, flaws_per_case: int = 3) -> str:
    """Embed ruling flaws with Legal-BERT and write case_embeddings.csv."""
    import pandas as pd

    from legalchat.embeddings import get_embedding

    rulings_dir = os.path.join(data_dir, "rulings", "Trial_678_rulings_output")
    if not os.path.isdir(rulings_dir):
        raise SystemExit(f"No rulings found at {rulings_dir}. Recover the corpus first.")

    rows = []
    for path in sorted(glob.glob(os.path.join(rulings_dir, "*.json"))):
        filename = os.path.basename(path)
        try:
            with open(path, "r") as f:
                data = json.load(f)
            for i in range(min(flaws_per_case, len(data.get("flaws", [])))):
                text = data["flaws"][i]["original_expressions"][0]
                embedding = get_embedding(text)
                row = {f"e{j}": v for j, v in enumerate(embedding)}
                row["case"] = filename
                row["flaw_index"] = i
                rows.append(row)
            print(f"embedded {filename}")
        except (OSError, KeyError, IndexError, json.JSONDecodeError):
            print(f"{filename}: unreadable/empty, SKIPPED")

    if not rows:
        raise SystemExit("No flaws embedded; nothing written.")

    out_path = os.path.join(data_dir, "rulings", "case_embeddings.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nWrote {len(rows)} flaw embeddings to {out_path}")
    return out_path


def build_openai(data_dir: str, store_name: str = "legalchat-precedents") -> str:
    """Create an OpenAI vector store from precedent files and return its id."""
    from openai import OpenAI

    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY is not set. See .env.example.")

    precedents_dir = os.path.join(data_dir, "precedents")
    paths = sorted(
        p for ext in ("txt", "pdf", "docx", "md")
        for p in glob.glob(os.path.join(precedents_dir, f"*.{ext}"))
    )
    if not paths:
        raise SystemExit(f"No precedent files found in {precedents_dir}.")

    client = OpenAI()
    store = client.vector_stores.create(name=store_name)
    print(f"Created vector store {store.id}; uploading {len(paths)} files...")

    streams = [open(p, "rb") for p in paths]
    try:
        client.vector_stores.file_batches.upload_and_poll(
            vector_store_id=store.id, files=streams
        )
    finally:
        for s in streams:
            s.close()

    print(f"\nDone. Set VECTOR_STORE_ID={store.id} in your .env")
    return store.id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["local", "openai"], required=True)
    parser.add_argument("--data-dir", default=settings.data_dir)
    args = parser.parse_args()

    if args.backend == "local":
        build_local(args.data_dir)
    else:
        build_openai(args.data_dir)


if __name__ == "__main__":
    main()
