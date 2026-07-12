"""LLM evaluation of the contract-review output.

An independent scorer grades the paralegal analysis and returns a structured
{evaluation, numeric_score} object. Kept separate from analysis so it can later
grow into the full rubric evaluator (Phase 3).
"""
from __future__ import annotations

import json

from openai import OpenAI

from .config import settings

EVAL_SCHEMA = {
    "type": "object",
    "properties": {
        "evaluation": {"type": "string"},
        "numeric_score": {"type": "number"},
    },
    "required": ["evaluation", "numeric_score"],
}

_DEFAULT_SYSTEM = (
    "You are a contract law attorney, with high attention to detail for errors in "
    "contracts. It is important that you spot all errors, especially errors in legal "
    "contract reasoning."
)

_USER_TEMPLATE = (
    "Someone has performed a legal contract analysis and it is now your job to "
    "evaluate their output. Their output has five parts. 1: Finds a clause of "
    "problematic text in a legal contract. 2: Identifies similar expressions in past "
    "contracts/cases retrieved. 3: Explains why those precedents led to disputes or "
    "legal issues. 4: Explains why the current clause is problematic by analogy. 5: "
    "Proposes an improved wording.\n\nProduce one overall evaluation and a score from "
    "1-10.\n\nHere is their analysis:\n\n{analysis}"
)


def evaluate(analysis: str, *, system_context: str = _DEFAULT_SYSTEM,
             model: str | None = None, client: OpenAI | None = None) -> dict:
    """Score `analysis`; returns a dict with keys `evaluation` and `numeric_score`.

    On a malformed model response, returns {"evaluation": <raw>, "numeric_score": None}.
    """
    client = client or OpenAI()
    resp = client.chat.completions.create(
        model=model or settings.eval_model,
        service_tier="priority",
        messages=[
            {"role": "system", "content": system_context},
            {"role": "user", "content": _USER_TEMPLATE.format(analysis=analysis)},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "Eval", "schema": EVAL_SCHEMA},
        },
    )
    content = resp.choices[0].message.content
    try:
        return json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return {"evaluation": content, "numeric_score": None}
