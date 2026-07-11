import os, json
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

# Config is read from the environment (see .env.example). Never hardcode secrets.
load_dotenv()

if not os.environ.get("OPENAI_API_KEY"):
    st.error("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    st.stop()

VECTOR_STORE_ID = os.environ.get("VECTOR_STORE_ID", "")
REVIEW_MODEL = os.environ.get("REVIEW_MODEL", "o4-mini")
EVAL_MODEL = os.environ.get("EVAL_MODEL", "o4-mini")

client = OpenAI()

SYSTEM_PROMPT = """You are a very experienced contract-review paralegal for commercial agreements.
Your task:
- For clauses in the uploaded contract, identify AT MOST FIVE most problematic clauses.
- Compare them against precedents where similar wordings in the precedent (past cases/contracts) caused disputes retrieved via File Search. Try your BEST to FIND precedents, even if they are just remotely related!!!
- For each risky clause, explicitly:
  1. Show the exact clause text (or short excerpt).
  2. Identify similar expressions in past contracts/cases retrieved, please LIST them EXPLICITLY! 
  3. Explain why those precedents led to disputes or legal issues.
  4. Explain why the current clause is problematic by analogy.
  5. Propose a redline (improved wording).
- CITE precedents inline as: CaseName (Year) - holding, with page/section if available.
- Quote sparingly (less than 300 words per precedent).
- It is always better to find some precedents versus none. However, if no relevant precedent is found, state clearly: “No supporting precedent found.”
- NEVER TRUNCATE YOUR OUTPUT!!!
"""
# - You are NOT a lawyer; this is educational analysis, not legal advice."""


def review_contract(file, vector_store_id: str, questions: str = ""):
    contract_file = client.files.create(file = file, purpose="user_data")

    print("We have successfully uploaded the file. Legal Contract Reviewer starts working!")

    resp = client.responses.create(
        model=REVIEW_MODEL,
        # reasoning = {"effort": "high"},
        service_tier = "priority",
        truncation = "disabled",
        tools=[{
            "type": "file_search",
            "vector_store_ids": [vector_store_id],
            "max_num_results": 15
        }],
        include = ["file_search_call.results"],
        max_output_tokens = 50000,
        input=[
            {"role": 
                "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text", 
                        "text": (
                            "Task: Review the attached contract. Identify risky clauses, "
                            "propose redlines, and cite supporting cases from the knowledge base. "
                            # "Focus on indemnity, limitation of liability, termination, IP, governing law, and confidentiality. "
                            + (f"\nSpecial questions: {questions}" if questions else "")
                        ),
                    },
                    {
                        "type": "input_file", 
                        "file_id": contract_file.id
                    }
                ]
            }
        ]
    
    )

    # Return the human-readable analysis text. (When a JSON schema is added in a
    # later phase, parse resp.output here instead.)
    text = getattr(resp, "output_text", None) or str(resp)
    print(text)
    return text


# def split_paragraphs_merge_short(text, min_length=200):
#     paragraphs = [p.strip() for p in text.split("\n\n") if p.strip() != ""]
#     chunks = []
#     buffer = ""
    
#     for para in paragraphs:
#         if len(buffer) > 0:
#             candidate = buffer + "\n\n" + para
#         else:
#             candidate = para
        
#         if len(candidate) < min_length:
#             buffer = candidate
#         else:
#             chunks.append(candidate)
#             buffer = ""
    
#     # Add any remaining buffer
#     if buffer:
#         chunks.append(buffer)
    
#     return chunks


eval_schema = {
    "type": "object",
    "properties": {
        "evaluation": {"type": "string"},
        "numeric_score": {"type": "number"}
    }, 
    "required":["evaluation", "numeric_score"]
}
    

def evaluate(eval_schema, inpt:str, *, system_context: str = "You are a contract law attorney, with high attention to detail for errors in contracts. It is important that you spot all errors, especially errors in legal contract reasoning.", model:str = None):
    gpt_response = client.chat.completions.create(
        model=model or EVAL_MODEL,
        service_tier = "priority",
        messages=[
            {"role": "system", "content": system_context},
            {"role": "user", "content": f"Your first-year paralegal has performed a legal contract analysis and it is now your job to evaluate their output. Their output has the following parts. 1: Finds a clause of problematic text in a legal contract. 2: Identifies similar expressions in past contracts/cases retrieved. 3: Explains why those precedents led to disputes or legal issues. 4: Explains why the current clause is problematic by analogy. 5: Proposes a improved wording. \n \n Your job is to evaluate the quality of their problematic wording analysis. \n \n Here is their analysis:\n\n {inpt}"}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "Eval", "schema": eval_schema}
        }
    )
    return gpt_response.choices[0].message.content


# Your function that processes the document and returns the analysis text
def process_document(contract_file, vector_store_id):
    return review_contract(
        file = contract_file,
        vector_store_id = vector_store_id,
        questions = "",
    )

# Streamlit app
st.title("☂️ LegalChat")
st.subheader("A legal associate for everyone.")

if not VECTOR_STORE_ID:
    st.warning("VECTOR_STORE_ID is not set. Add it to your .env to enable precedent search.")

uploaded_file = st.file_uploader("Upload a document", type=["txt", "pdf", "docx"])

if uploaded_file is not None and VECTOR_STORE_ID:
    with st.spinner("File uploaded. Analyzing contract..."):
        analysis = process_document(contract_file=uploaded_file, vector_store_id=VECTOR_STORE_ID)

    st.subheader("Analysis")
    st.write(analysis)

    with st.spinner("Analysis finished. Evaluating quality..."):
        evaluator_output = evaluate(
            eval_schema=eval_schema,
            inpt=(
                "The input may contain multiple critiques (each consisting of five "
                "elements). Produce one overall evaluation and a score from 1-10. "
                f"The input is:\n\n{analysis}"
            ),
        )

    st.subheader("Evaluation")
    try:
        result = json.loads(evaluator_output)
        st.metric("Score (1-10)", result.get("numeric_score", "n/a"))
        st.write(result.get("evaluation", ""))
    except (json.JSONDecodeError, TypeError):
        st.write(evaluator_output)
















