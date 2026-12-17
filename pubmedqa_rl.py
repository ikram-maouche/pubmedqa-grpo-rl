"""Core utilities for Option 2 — PubMedQA yes/no/maybe with GRPO.

Shared by the training notebook and the Streamlit app so the prompt format and
answer parsing are identical at training time and at inference time.
"""
import os
import re

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # Hub kernels need triton (not on Windows)

import torch

LABELS = ("yes", "no", "maybe")

SYSTEM_PROMPT = (
    "You are a biomedical research assistant. Read the abstract context and answer "
    "the research question with exactly one word: yes, no, or maybe."
)

MAX_CONTEXT_CHARS = 1000  # keeps prompts around ~280 tokens (fast training on a 6 GB GPU)

_ANSWER_RE = re.compile(r"\b(yes|no|maybe)\b", re.IGNORECASE)


def build_messages(question: str, context: str) -> list[dict]:
    """Chat messages for one PubMedQA item (context is truncated)."""
    context = context.strip()
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS].rsplit(" ", 1)[0] + " ..."
    user = (
        f"Context:\n{context}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer (yes, no, or maybe):"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def extract_answer(text: str):
    """The model's final answer = the LAST yes/no/maybe word in its output."""
    found = _ANSWER_RE.findall(text or "")
    return found[-1].lower() if found else None


def _completion_text(completion) -> str:
    # TRL passes conversational completions as [{"role": "assistant", "content": ...}]
    if isinstance(completion, list):
        return completion[0]["content"]
    return completion


def correctness_reward(completions, answer, **kwargs) -> list[float]:
    """Reward given by the lab (unchanged): 1 if the final answer is correct, else 0."""
    return [
        1.0 if extract_answer(_completion_text(c)) == gold else 0.0
        for c, gold in zip(completions, answer)
    ]


@torch.no_grad()
def generate_answers(model, tokenizer, message_lists, batch_size=16, max_new_tokens=16):
    """Greedy (deterministic) generation for evaluation / the app."""
    tokenizer.padding_side = "left"
    outputs = []
    model.eval()
    for i in range(0, len(message_lists), batch_size):
        chunk = message_lists[i : i + batch_size]
        texts = [
            tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in chunk
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        new_tokens = gen[:, enc["input_ids"].shape[1] :]
        outputs.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return outputs


def load_splits(seed: int = 42):
    """PubMedQA pqa_labeled (1,000 items) -> stratified 70/10/20 train/validation/test."""
    from datasets import ClassLabel, load_dataset

    raw = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    data = raw.map(
        lambda ex: {
            "question": ex["question"],
            "context": " ".join(ex["context"]["contexts"]),
            "answer": ex["final_decision"],
            "pubid": ex["pubid"],
        },
        remove_columns=raw.column_names,
    )
    data = data.map(lambda e: {"label_id": LABELS.index(e["answer"])}).cast_column(
        "label_id", ClassLabel(names=list(LABELS))
    )
    tmp = data.train_test_split(test_size=0.30, stratify_by_column="label_id", seed=seed)
    val_test = tmp["test"].train_test_split(test_size=2 / 3, stratify_by_column="label_id", seed=seed)
    return {"train": tmp["train"], "validation": val_test["train"], "test": val_test["test"]}
