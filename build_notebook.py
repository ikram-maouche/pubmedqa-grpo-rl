"""Builds train_pubmedqa_grpo.ipynb (run once; the notebook is then executed)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# LAB 04 — Option 2 (Healthcare): PubMedQA with Reinforcement Learning (GRPO)

**Task.** The model reads a biomedical question with its abstract context and answers **yes**, **no** or **maybe**.

**Model.** `Qwen/Qwen2.5-0.5B-Instruct` + LoRA adapters (PEFT), trained with **GRPO** (TRL).

**Reward (given by the lab, not modified).** `1` if the final answer is correct, else `0`.
The final answer is the *last* `yes`/`no`/`maybe` word in the model's output.

**Protocol.**
1. Split PubMedQA (`pqa_labeled`, 1,000 expert-labelled questions) into train / validation / test.
2. Evaluate the base model.
3. Run experiments on **validation**, changing **one hyperparameter at a time** relative to the current best run; log every run.
4. Keep the best setup, evaluate it **once** on the **test** set, show 5 examples, save and push to the Hugging Face Hub.
""")

code("""
import json, os, random, time, gc
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
import subprocess, sys
from pubmedqa_rl import build_messages, extract_answer, correctness_reward, generate_answers, load_splits, LABELS
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import transformers, trl, peft

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
print("torch", torch.__version__, "| transformers", transformers.__version__, "| trl", trl.__version__, "| peft", peft.__version__)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
""")

md("## 1. Data — train / validation / test split")
code("""
# stratified 70 / 10 / 20 split with a fixed seed (code in pubmedqa_rl.load_splits)
splits = load_splits(SEED)

for k, v in splits.items():
    dist = pd.Series(v["answer"]).value_counts().to_dict()
    print(f"{k:<10} size = {len(v):4d}   label distribution = {dist}")
""")

code("""
def to_grpo(ds):
    return ds.map(lambda e: {"prompt": build_messages(e["question"], e["context"])})

train_ds = to_grpo(splits["train"])
val_msgs = [build_messages(q, c) for q, c in zip(splits["validation"]["question"], splits["validation"]["context"])]
test_msgs = [build_messages(q, c) for q, c in zip(splits["test"]["question"], splits["test"]["context"])]
print(train_ds[0]["prompt"][1]["content"][:600], "...")
print("gold:", train_ds[0]["answer"])
""")

md("## 2. Evaluation helpers (accuracy = mean reward, plus macro-F1)")
code("""
from sklearn.metrics import f1_score

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token

def load_model(adapter=None):
    m = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float16, device_map="cuda")
    if adapter:
        m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    return m

def evaluate(model, msgs, golds):
    outs = generate_answers(model, tokenizer, msgs)
    preds = [extract_answer(o) for o in outs]
    rewards = correctness_reward(outs, golds)
    acc = float(np.mean(rewards))
    f1 = f1_score(golds, [p or "none" for p in preds], labels=list(LABELS), average="macro", zero_division=0)
    invalid = float(np.mean([p is None for p in preds]))
    return {"accuracy": acc, "macro_f1": f1, "invalid_rate": invalid}, outs, preds

def free():
    gc.collect(); torch.cuda.empty_cache()
""")

md("## 3. Baseline: the base model before RL (validation)")
code("""
base = load_model()
base_val, _, _ = evaluate(base, val_msgs, splits["validation"]["answer"])
del base; free()
print("Base model on validation:", base_val)
""")

md("""
## 4. Experiments — one hyperparameter at a time

Starting configuration = run `R0`. Each following run changes **exactly one** hyperparameter
with respect to the **best run so far** (the "parent"); if validation accuracy improves, it becomes the new best.
Everything else (data, reward, steps, LoRA rank, seed) stays fixed.\nBudget: two runs on a 6 GB laptop GPU (RTX 2060), ~12 min each.
""")
code("""
BASE_CFG = dict(
    learning_rate=1e-4,
    num_generations=4,
    temperature=1.2,
    beta=0.0,          # KL penalty
    lora_r=16,
)
MAX_STEPS = 40           # 40 steps x 8 prompts = 320 prompts ~ 0.45 epoch
EXPERIMENTS = [
    ("R0", {}),                          # starting point
    ("R1", {"learning_rate": 3e-4}),
]

def train_run(name, cfg):
    # Each run is a separate process (train_grpo.py), so GPU memory is fully released between runs.
    # If a run already finished (outputs/<name>/result.json exists) its saved result is reused.
    result_file = f"{OUT}/{name}/result.json"
    if os.path.exists(result_file) and json.load(open(result_file))["config"] == cfg:
        print(f"[{name}] already trained with this config -> reusing saved adapter and reward curve")
    else:
        cmd = [sys.executable, "train_grpo.py", "--name", name, "--config", json.dumps(cfg),
               "--steps", str(MAX_STEPS), "--seed", str(SEED), "--out", OUT]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-3000:])
        print(proc.stdout.strip().splitlines()[-1])
    res = json.load(open(result_file))
    return f"{OUT}/{name}/adapter", res["curve"], res["minutes"]
""")

code("""
log, curves = [], {}
best = None
for name, change in EXPERIMENTS:
    parent = best["name"] if best else "-"
    cfg = {**(best["cfg"] if best else BASE_CFG), **change}
    adapter, curve, minutes = train_run(name, cfg)
    m = load_model(adapter)
    val, _, _ = evaluate(m, val_msgs, splits["validation"]["answer"])
    del m; free()
    curves[name] = curve
    improved = best is None or val["accuracy"] > best["val"]["accuracy"]
    row = {"run": name, "parent": parent, "change": ", ".join(f"{k}={v}" for k, v in change.items()) or "(baseline config)",
           **{k: cfg[k] for k in BASE_CFG}, "val_accuracy": round(val["accuracy"], 3),
           "val_macro_f1": round(val["macro_f1"], 3), "train_minutes": round(minutes, 1),
           "kept": "yes" if improved else "no"}
    log.append(row)
    if improved:
        best = {"name": name, "cfg": cfg, "val": val, "adapter": adapter}
    print(row)
    pd.DataFrame(log).to_csv(f"{OUT}/experiment_log.csv", index=False)
    json.dump(curves, open(f"{OUT}/reward_curves.json", "w"))
""")

md("### Experiment log")
code("""
log_df = pd.DataFrame(log)
print(f"Base model (no RL) validation accuracy: {base_val['accuracy']:.3f}")
log_df
""")

md("### Reward curves (mean training reward per logging step)")
code("""
fig, ax = plt.subplots(figsize=(9, 4.5))
for name, curve in curves.items():
    if curve:
        s, r = zip(*curve)
        r_smooth = pd.Series(r).rolling(3, min_periods=1).mean()
        ax.plot(s, r_smooth, label=f"{name} ({log_df.set_index('run').loc[name, 'change']})")
ax.set_xlabel("training step"); ax.set_ylabel("mean reward (= train accuracy)")
ax.set_title("GRPO training reward — PubMedQA"); ax.grid(alpha=.3); ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/reward_curves.png", dpi=150); plt.show()
""")

md("""
## 5. Best setup → single evaluation on the test set

The best run's adapter (selected on validation only) is the final model. The test set is used **once**, here,
for both the base model and the trained model.
""")
code("""
print("Best run:", best["name"], best["cfg"])
FINAL_DIR = "final_model"
final = load_model(best["adapter"])
final.save_pretrained(FINAL_DIR); tokenizer.save_pretrained(FINAL_DIR)   # merged fp16 model

base = load_model()
base_test, base_outs, base_preds = evaluate(base, test_msgs, splits["test"]["answer"])
del base; free()
final_test, final_outs, final_preds = evaluate(final, test_msgs, splits["test"]["answer"])

results = pd.DataFrame([
    {"model": "Qwen2.5-0.5B-Instruct (before RL)", **{k: round(v, 3) for k, v in base_test.items()}},
    {"model": f"+ GRPO LoRA, best run {best['name']} (after RL)", **{k: round(v, 3) for k, v in final_test.items()}},
])
results.to_csv(f"{OUT}/test_results.csv", index=False)
results
""")

md("## 6. Five test examples (correct and failures)")
code("""
test = splits["test"]
correct = [i for i, p in enumerate(final_preds) if p == test[i]["answer"]]
wrong = [i for i, p in enumerate(final_preds) if p != test[i]["answer"]]
rng = random.Random(SEED)
picked = rng.sample(correct, 3) + rng.sample(wrong, 2)
examples = []
for i in picked:
    ex = {"question": test[i]["question"], "gold": test[i]["answer"],
          "before_RL": base_preds[i], "after_RL": final_preds[i],
          "raw_output": final_outs[i].strip(), "correct": final_preds[i] == test[i]["answer"]}
    examples.append(ex)
json.dump(examples, open(f"{OUT}/examples.json", "w"), indent=2)
pd.set_option("display.max_colwidth", 120)
pd.DataFrame(examples)
""")

md("## 7. Push the model to the Hugging Face Hub")
code("""
from huggingface_hub import HfApi, get_token
HUB_REPO = os.environ.get("HUB_REPO", "pubmedqa-qwen2.5-0.5b-grpo")
if get_token():
    api = HfApi(); user = api.whoami()["name"]
    repo_id = f"{user}/{HUB_REPO}"
    final.push_to_hub(repo_id); tokenizer.push_to_hub(repo_id)
    print("Pushed to https://huggingface.co/" + repo_id)
else:
    print("No Hugging Face token found — run `hf auth login`, then `python push_to_hub.py`.")
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "train_pubmedqa_grpo.ipynb")
print("written")
