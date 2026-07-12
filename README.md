# LegalChat

Information asymmetries in legal contracts aren't fair. Use LegalChat.

LegalChat is a precedent-grounded contract review assistant. Upload a commercial
contract and it surfaces the riskiest clauses, matches each to real court rulings
where similar language caused disputes, explains the risk by analogy, and proposes
redlines. A self-evaluation layer then scores the quality of the analysis.

## Prerequisites

- Python 3.10+
- An OpenAI API key
- A hosted OpenAI vector store containing the precedent corpus (its id goes in
  `VECTOR_STORE_ID`). Ingestion tooling to build this is coming in a later phase.

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure secrets
cp .env.example .env               # then edit .env and add your OPENAI_API_KEY
```

## Usage

```bash
streamlit run app.py
```

Open the app in your browser, upload a contract (`.txt`, `.pdf`, or `.docx`), and
review the analysis and evaluation.

## Retrieval backends (hybrid, swappable)

Precedent retrieval is pluggable via `RETRIEVAL_BACKEND`:

- `openai` (default) - hosted vector store via the Responses `file_search` tool.
  The model retrieves precedents itself. Build the store with
  `python ingest.py --backend openai` and set `VECTOR_STORE_ID`.
- `local` - Legal-BERT cosine retrieval over a local ruling-flaw corpus. Recover
  the corpus into `data/` (see below), then `python ingest.py --backend local`
  to build `case_embeddings.csv`. Retrieved precedents are injected into the prompt.

Both backends satisfy one `Retriever` interface (`legalchat/retrieval.py`), so the
app code is identical either way.

## Corpus data

The precedent corpus is gitignored and not shipped. Place it under `DATA_DIR`
(default `./data`):

```
data/rulings/Trial_678_rulings_output/*.json   source rulings (each has a `flaws` list)
data/rulings/case_embeddings.csv               built by ingest.py --backend local
data/precedents/*.{txt,pdf,docx}               files uploaded by ingest.py --backend openai
```

## Configuration

All configuration is read from environment variables (see `.env.example`):

| Variable            | Required | Description                                            |
|---------------------|----------|--------------------------------------------------------|
| `OPENAI_API_KEY`    | yes      | Your OpenAI API key.                                   |
| `VECTOR_STORE_ID`   | openai   | Hosted vector store id for precedent File Search.      |
| `RETRIEVAL_BACKEND` | no       | `openai` (default) or `local`.                         |
| `DATA_DIR`          | no       | Local corpus root (default `data`).                    |
| `REVIEW_MODEL`      | no       | Model for contract review (default `o4-mini`).         |
| `EVAL_MODEL`        | no       | Model for the evaluation pass (default `o4-mini`).     |

## Repository layout

- `app.py` - Streamlit entry point (thin UI over the `legalchat` package).
- `legalchat/` - the package:
  - `config.py` - env-based settings.
  - `retrieval.py` - `Retriever` interface + `openai` and `local` backends.
  - `embeddings.py` - Legal-BERT embeddings for the local backend.
  - `analysis.py` - contract-review call (drives either backend).
  - `evaluate.py` - LLM evaluation of the analysis.
- `ingest.py` - reproducibly (re)build the corpus for either backend.
- `test.py` - utility to list the account's OpenAI vector stores.
- `ruling_embedding.ipynb`, `evaluator.ipynb` - research reference notebooks.

## Security

Never commit secrets. `.env` is gitignored; use `.env.example` as the template.
