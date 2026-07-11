"""List the OpenAI vector stores available to the configured account.

Usage:
    export OPENAI_API_KEY=sk-...   # or put it in a .env file (see .env.example)
    python test.py
"""
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")

client = OpenAI()

stores = client.vector_stores.list()
for vs in stores.data:
    print(vs.id, vs.name, getattr(vs, "file_counts", getattr(vs, "fileCounts", None)))
