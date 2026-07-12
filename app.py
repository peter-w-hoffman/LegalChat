"""LegalChat Streamlit app (entry point).

Run with:  streamlit run app.py

Thin UI over the `legalchat` package: pick a retriever, review the uploaded
contract, then score the analysis.
"""
import io

import streamlit as st
from openai import OpenAI

from legalchat import evaluate, get_retriever, review_contract
from legalchat.config import settings


def extract_text(uploaded_file) -> str:
    """Best-effort plain text from an uploaded file (needed by the local backend)."""
    name = uploaded_file.name.lower()
    raw = uploaded_file.getvalue()
    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(raw))
        return "\n".join(p.text for p in doc.paragraphs)
    if name.endswith(".txt"):
        return raw.decode("ISO-8859-1", errors="ignore")
    # PDF text extraction is not wired up yet; the openai backend reads it directly.
    return ""


st.title("☂️ LegalChat")
st.subheader("A legal associate for everyone.")

if not settings.openai_api_key:
    st.error("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    st.stop()

retriever = get_retriever()
st.caption(f"Retrieval backend: **{retriever.name}**")

if retriever.name == "openai" and not settings.vector_store_id:
    st.warning("VECTOR_STORE_ID is not set. Add it to .env or run `python ingest.py --backend openai`.")

uploaded_file = st.file_uploader("Upload a document", type=["txt", "pdf", "docx"])

if uploaded_file is not None:
    client = OpenAI()
    contract_text = extract_text(uploaded_file) if retriever.name == "local" else ""

    with st.spinner("Analyzing contract..."):
        analysis = review_contract(
            uploaded_file,
            retriever,
            contract_text=contract_text,
            client=client,
        )

    st.subheader("Analysis")
    st.write(analysis)

    with st.spinner("Evaluating quality..."):
        result = evaluate(analysis, client=client)

    st.subheader("Evaluation")
    score = result.get("numeric_score")
    st.metric("Score (1-10)", score if score is not None else "n/a")
    st.write(result.get("evaluation", ""))
