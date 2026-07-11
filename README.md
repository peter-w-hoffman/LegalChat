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
streamlit run chatbot_new_updated.py
```

Open the app in your browser, upload a contract (`.txt`, `.pdf`, or `.docx`), and
review the analysis and evaluation.

## Configuration

All configuration is read from environment variables (see `.env.example`):

| Variable          | Required | Description                                        |
|-------------------|----------|----------------------------------------------------|
| `OPENAI_API_KEY`  | yes      | Your OpenAI API key.                               |
| `VECTOR_STORE_ID` | yes      | Hosted vector store id for precedent File Search.  |
| `REVIEW_MODEL`    | no       | Model for contract review (default `o4-mini`).     |
| `EVAL_MODEL`      | no       | Model for the evaluation pass (default `o4-mini`). |

## Repository layout

- `chatbot_new_updated.py` - the Streamlit app (current entry point).
- `legal_bert_embed.py`, `contract_embed.py`, `ruling_embed.py`,
  `ruling_embedding.ipynb`, `reasoning.py` - the local Legal-BERT retrieval
  research pipeline (offline; to be wired into the app as a swappable backend).
- `convert_contract.py` - `.docx` to text conversion helper.
- `evaluator.ipynb` - scratch notebook for the evaluation logic.

## Security

Never commit secrets. `.env` is gitignored; use `.env.example` as the template.
