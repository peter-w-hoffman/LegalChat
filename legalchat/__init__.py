"""LegalChat: precedent-grounded contract review."""

from .analysis import review_contract
from .evaluate import evaluate
from .retrieval import get_retriever

__all__ = ["review_contract", "evaluate", "get_retriever"]
