"""Streamlit app — ask the GRPO-trained PubMedQA model a biomedical yes/no/maybe question.

Run:  streamlit run app.py
Model: local folder `final_model/` if it exists, otherwise the Hub repo in $MODEL_ID.
"""
import os

import streamlit as st
import torch
# direct submodule imports: transformers' lazy top-level import is not thread-safe under Streamlit
from transformers.models.auto.modeling_auto import AutoModelForCausalLM
from transformers.models.auto.tokenization_auto import AutoTokenizer

from pubmedqa_rl import build_messages, extract_answer, generate_answers

MODEL_ID = os.environ.get(
    "MODEL_ID", "final_model" if os.path.isdir("final_model") else "ikrammaouche/pubmedqa-qwen2.5-0.5b-grpo"
)

EXAMPLE = {
    "question": "Do statins reduce the risk of cardiovascular events in elderly patients?",
    "context": (
        "Statins are widely prescribed for the prevention of cardiovascular disease. In a "
        "randomized controlled trial of 5,804 patients aged 70-82 years with a history of, or "
        "risk factors for, vascular disease, pravastatin 40 mg/day lowered LDL cholesterol by 34% "
        "and reduced the incidence of the combined endpoint of coronary death, non-fatal myocardial "
        "infarction and stroke by 15% over a mean follow-up of 3.2 years compared with placebo."
    ),
}

st.set_page_config(page_title="PubMedQA · RL model", page_icon="🩺", layout="centered")


@st.cache_resource(show_spinner="Loading model…")
def load():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    return tok, model


st.title("🩺 PubMedQA — yes / no / maybe")
st.caption(
    f"Qwen2.5-0.5B-Instruct fine-tuned with reinforcement learning (GRPO) · model: `{MODEL_ID}` · "
    "Educational demo — not medical advice."
)

if st.button("Fill with an example"):
    st.session_state.q, st.session_state.c = EXAMPLE["question"], EXAMPLE["context"]

question = st.text_input("Research question", key="q")
context = st.text_area("Abstract / context", height=220, key="c")

if st.button("Answer", type="primary", disabled=not (question and context)):
    tok, model = load()
    with st.spinner("Thinking…"):
        raw = generate_answers(model, tok, [build_messages(question, context)], batch_size=1)[0]
    answer = extract_answer(raw)
    colour = {"yes": "green", "no": "red", "maybe": "orange"}.get(answer, "gray")
    st.markdown(f"### Answer: :{colour}[{(answer or 'no valid answer').upper()}]")
    with st.expander("Raw model output"):
        st.code(raw)
