"""Contract-review analysis: drive the model with whichever retriever is active."""
from __future__ import annotations

from openai import OpenAI

from .config import settings
from .retrieval import Retriever

SYSTEM_PROMPT = """You are a very experienced contract-review paralegal for commercial agreements.
Your task:
- For clauses in the uploaded contract, identify AT MOST FIVE most problematic clauses.
- Compare them against precedents where similar wordings in the precedent (past cases/contracts) caused disputes. Try your BEST to FIND precedents, even if they are just remotely related!!!
- For each risky clause, explicitly:
  1. Show the exact clause text (or short excerpt).
  2. Identify similar expressions in past contracts/cases retrieved, please LIST them EXPLICITLY!
  3. Explain why those precedents led to disputes or legal issues.
  4. Explain why the current clause is problematic by analogy.
  5. Propose a redline (improved wording).
- CITE precedents inline as: CaseName (Year) - holding, with page/section if available.
- Quote sparingly (less than 300 words per precedent).
- It is always better to find some precedents versus none. However, if no relevant precedent is found, state clearly: "No supporting precedent found."
- NEVER TRUNCATE YOUR OUTPUT!!!
"""


def review_contract(
    file,
    retriever: Retriever,
    *,
    contract_text: str = "",
    questions: str = "",
    client: OpenAI | None = None,
) -> str:
    """Review an uploaded contract and return the human-readable analysis text.

    `retriever` decides how precedents are supplied:
    - openai backend: exposes a file_search tool; the model retrieves itself.
    - local backend: `contract_text` is required so precedents can be retrieved
      here and injected into the prompt.
    """
    client = client or OpenAI()

    contract_file = client.files.create(file=file, purpose="user_data")

    extra_context = retriever.context_for(contract_text) if contract_text else ""

    user_text = (
        "Task: Review the attached contract. Identify risky clauses, "
        "propose redlines, and cite supporting cases from the knowledge base. "
        + (f"\nSpecial questions: {questions}" if questions else "")
        + (f"\n\n{extra_context}" if extra_context else "")
    )

    tools = retriever.tools()
    kwargs = dict(
        model=settings.review_model,
        service_tier="priority",
        truncation="disabled",
        max_output_tokens=50000,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": user_text},
                    {"type": "input_file", "file_id": contract_file.id},
                ],
            },
        ],
    )
    if tools:
        # Only relevant when the model does its own file_search retrieval.
        kwargs["tools"] = tools
        kwargs["include"] = ["file_search_call.results"]

    resp = client.responses.create(**kwargs)

    text = getattr(resp, "output_text", None) or str(resp)
    return text
