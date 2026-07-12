"""Legal-BERT embeddings for the local retrieval backend.

Consolidated from the original legal_bert_embed.py. The model is loaded lazily on
first use so importing this module (or the openai backend) stays cheap.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

MODEL_NAME = "nlpaueb/legal-bert-base-uncased"

_tokenizer = None
_model = None
_device = torch.device("cpu")


def _load():
    global _tokenizer, _model
    if _model is None:
        from transformers import AutoModel, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        _model = AutoModel.from_pretrained(MODEL_NAME).to(_device)
        _model.eval()
    return _tokenizer, _model


def _tokenize_and_reshape(text: str, max_length: int = 512):
    tokenizer, _ = _load()
    encoded = tokenizer(text, return_tensors="pt")
    current_length = encoded.input_ids.size(1)
    padding_needed = (max_length - current_length % max_length) % max_length
    pad = (0, padding_needed)
    return {
        "input_ids": F.pad(encoded.input_ids, pad, value=tokenizer.pad_token_id)
        .reshape(-1, max_length).to(_device),
        "token_type_ids": F.pad(encoded.token_type_ids, pad, value=0)
        .reshape(-1, max_length).to(_device),
        "attention_mask": F.pad(encoded.attention_mask, pad, value=0)
        .reshape(-1, max_length).to(_device),
    }


def get_embedding(text: str):
    """Return a 1-D numpy embedding for `text` (mean over 512-token windows)."""
    _, model = _load()
    with torch.no_grad():
        tokens = _tokenize_and_reshape(text)
        output = model(**tokens).pooler_output
        return output.mean(dim=0).detach().cpu().numpy()


def split_paragraphs_merge_short(text: str, min_length: int = 1000) -> list[str]:
    """Split on blank lines, merging short paragraphs up to `min_length` chars."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buffer = ""
    for para in paragraphs:
        candidate = f"{buffer}\n\n{para}" if buffer else para
        if len(candidate) < min_length:
            buffer = candidate
        else:
            chunks.append(candidate)
            buffer = ""
    if buffer:
        chunks.append(buffer)
    return chunks
