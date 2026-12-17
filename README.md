# PubMedQA × GRPO: teaching a 0.5B LLM to answer biomedical questions with RL

**LAB 04: Reinforcement Learning for LLMs (Option 2 · Healthcare)**: FNTIC / GenAI ING5, 2026/2027

## The task

The model reads a biomedical **research question** together with the **abstract context** from a PubMed paper and answers **`yes`**, **`no`** or **`maybe`**.

| | |
|---|---|
| Dataset | [PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) `pqa_labeled`: 1,000 expert-labelled questions |
| Base model | [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| Method | GRPO (TRL 1.20) + LoRA (r = 16, all attention/MLP projections) |
| Reward | **1 if the final answer is correct, 0 otherwise**: the final answer is the last `yes/no/maybe` word in the output (unchanged from the lab) |
| Hardware | 1× NVIDIA RTX 2060 (6 GB), about 12 min per training run |
| Trained model | https://huggingface.co/ikrammaouche/pubmedqa-qwen2.5-0.5b-grpo |
| Demo video | [docs/demo.mp4](docs/demo.mp4) (1 min: three questions answered in the Streamlit app) |

### Data splits (stratified, seed 42)

| split | size | yes / no / maybe |
|---|---|---|
| train | 700 | 386 / 237 / 77 |
| validation | 100 | 55 / 34 / 11 |
| test | 200 | 111 / 67 / 22 |

## Results

### Experiment log (validation set, one hyperparameter changed at a time)

| run | parent | change | lr | G | temperature | β (KL) | val accuracy | val macro-F1 | train time | kept |
|---|---|---|---|---|---|---|---|---|---|---|
| base model | – | no RL | – | – | – | – | 0.110 | 0.066 | – | – |
| R0 | – | starting config | 1e-4 | 4 | 1.2 | 0.0 | **0.570** | **0.292** | 11.8 min | ✅ |
| R1 | R0 | `learning_rate` 1e-4 → 3e-4 | 3e-4 | 4 | 1.2 | 0.0 | 0.550 | 0.237 | 12.1 min | ❌ |

Fixed for every run: 40 GRPO steps × 8 prompts per step, LoRA r = 16, max 16 completion tokens, seed 42.
An earlier attempt with `lr = 5e-5, temperature = 1.0` (60 steps) did **not learn** (val accuracy stayed 0.11). The base model
answers "maybe" so confidently that all 4 sampled answers in a group were identical, so every group advantage was 0 and there was no gradient. Raising the
sampling temperature to 1.2 and the LR to 1e-4 gave the groups enough diversity to learn.

![reward curves](outputs/reward_curves.png)

### Before / after RL: test set (200 questions, evaluated once)

| model | accuracy (= mean reward) | macro-F1 | invalid answers |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct (before RL) | 0.110 | 0.066 | 0 % |
| + GRPO LoRA, best run R0 (after RL) | **0.565** | **0.296** | 0 % |

**Honest reading of the result.** The base model answers almost everything with *maybe* (only 11 % of the data). RL
moved it to answer mostly *yes*, the majority class (55.5 % of the test set). This explains the large accuracy gain
(+45.5 points) and also why macro-F1 is still low: with this short training budget (320 prompts, < 0.5 epoch), the
model has not yet learned to separate *yes* from *no*. More steps, a larger model (1.5B), or class-balanced
sampling of the training prompts are the natural next experiments.

### 5 test examples (3 correct, 2 failures)

| # | question | gold | before RL | after RL | |
|---|---|---|---|---|---|
| 1 | Are physician estimates of asthma severity less accurate in black than in white patients? | yes | maybe | yes | ✅ |
| 2 | Does a special interest in laparoscopy affect the treatment of acute cholecystitis? | yes | maybe | yes | ✅ |
| 3 | Can transcranial direct current stimulation be useful in differentiating unresponsive wakefulness syndrome from minimally conscious state patients? | yes | maybe | yes | ✅ |
| 4 | Are WHO/UNAIDS/UNICEF-recommended replacement milks for infants of HIV-infected mothers appropriate in the South African context? | no | maybe | yes | ❌ |
| 5 | Cervical spine fractures in geriatric blunt trauma patients with low-energy mechanism: are clinical predictors adequate? | no | maybe | yes | ❌ |

## Web app (Streamlit)

![app](docs/app_screenshot.jpg)

## How to run

```bash
git clone https://github.com/ikram-maouche/pubmedqa-grpo-rl.git
cd pubmedqa-grpo-rl
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # for a GPU, install the CUDA build of torch first
```

**Run the app** (uses `final_model/` if present, otherwise the Hub model):

```bash
MODEL_ID=ikrammaouche/pubmedqa-qwen2.5-0.5b-grpo streamlit run app.py   # Windows: set MODEL_ID=... then streamlit run app.py
```

Open http://localhost:8501, paste a question and an abstract, and click **Answer**. The app runs on CPU or GPU.

**Re-train / reproduce** (GPU with ≥ 6 GB): open `train_pubmedqa_grpo.ipynb` (Jupyter, Colab or Kaggle) and run all cells.
Each experiment is launched as `python train_grpo.py --name R0 --config '{...}'` in its own process.
The notebook then evaluates on validation, picks the best run, evaluates once on test and saves `final_model/`.

**Push the model to the Hub**:

```bash
hf auth login
python push_to_hub.py pubmedqa-qwen2.5-0.5b-grpo
```

## Files

| file | role |
|---|---|
| `train_pubmedqa_grpo.ipynb` | executed notebook: splits, baseline, experiment log, reward curves, before/after, 5 examples |
| `train_grpo.py` | one GRPO training run (TRL `GRPOTrainer` + LoRA) |
| `pubmedqa_rl.py` | prompt, data split, answer parsing, **reward function**, batched generation |
| `app.py` | Streamlit web app |
| `push_to_hub.py` | uploads `final_model/` to the Hugging Face Hub |
| `outputs/` | `experiment_log.csv`, `reward_curves.png`, `test_results.csv`, `examples.json` |

No paid API or online service is used: the model is trained locally and the app runs it locally.

*Educational project, not medical advice.*
