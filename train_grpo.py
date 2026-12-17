"""One GRPO training run (called by the notebook, one subprocess per experiment so
that all GPU memory is released between runs).

    python train_grpo.py --name R0 --config '{"learning_rate": 1e-4, ...}' --steps 40
Writes outputs/<name>/adapter/ (LoRA weights) and outputs/<name>/result.json (reward curve, time).
"""
import argparse
import json
import os
import time

from pubmedqa_rl import build_messages, correctness_reward, load_splits  # sets USE_HUB_KERNELS

import torch
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--config", required=True, help="JSON: learning_rate, num_generations, temperature, beta, lora_r")
p.add_argument("--steps", type=int, default=40)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--out", default="outputs")
a = p.parse_args()
cfg = json.loads(a.config)

train_ds = load_splits(a.seed)["train"].map(lambda e: {"prompt": build_messages(e["question"], e["context"])})
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
G = cfg["num_generations"]
args = GRPOConfig(
    output_dir=f"{a.out}/{a.name}",
    learning_rate=cfg["learning_rate"],
    per_device_train_batch_size=G,   # one prompt (and its G completions) per micro-batch
    gradient_accumulation_steps=8,   # -> always 8 distinct prompts per optimizer step
    num_generations=G,
    temperature=cfg["temperature"],
    beta=cfg["beta"],
    max_completion_length=16,
    max_steps=a.steps,
    logging_steps=5,
    lr_scheduler_type="cosine",
    warmup_steps=3,
    fp16=True,
    gradient_checkpointing=True,
    save_strategy="no",
    report_to="none",
    seed=a.seed,
    disable_tqdm=True,
)
lora = LoraConfig(
    r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
trainer = GRPOTrainer(
    model=AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32),
    reward_funcs=correctness_reward, args=args, train_dataset=train_ds,
    processing_class=tokenizer, peft_config=lora,
)
t0 = time.time()
trainer.train()
trainer.model.save_pretrained(f"{a.out}/{a.name}/adapter")
result = {
    "curve": [(h["step"], h["reward"]) for h in trainer.state.log_history if "reward" in h],
    "minutes": (time.time() - t0) / 60,
    "config": cfg,
}
json.dump(result, open(f"{a.out}/{a.name}/result.json", "w"))
print("done", a.name, f"{result['minutes']:.1f} min")
