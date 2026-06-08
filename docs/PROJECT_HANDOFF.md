# Full Codex Handoff: TinyMemCore / SEC Project

You are working independently in the local repo:

```bash
~/projects/coding-projects/tinymemcore
```

GitHub repo:

```text
https://github.com/nikhibdg/tinymemcore
```

Project name:

```text
TinyMemCore
```

Internal architecture codename:

```text
SEC = Sparse Episodic Cortex
```

## 0. Project objective

TinyMemCore is a research/engineering project testing whether a small transformer can separate:

```text
reasoning/computation → small dense transformer core
factual storage       → sparse learned memory bank
```

The hypothesis:

> A small dense transformer should not have to store all factual knowledge in dense MLP weights. Instead, facts can live in an external sparse learned key-value memory module, which the transformer queries and injects into hidden states.

This is not a production LLM project. It is an experimental architecture project with clean baselines, controlled synthetic data, and interpretable diagnostics.

## 1. Current repo state

Current files should roughly be:

```text
configs/
  tiny_overfit.yaml

src/sec/
  __init__.py
  tinycore.py
  synthetic_facts.py

scripts/
  train.py

tests/
  test_model_smoke.py

README.md
requirements.txt
.gitignore
```

Current model:

```text
TinyCoreLM
```

File:

```text
src/sec/tinycore.py
```

Current architecture:

```yaml
d_model: 256
n_layers: 4
n_heads: 4
mlp_ratio: 4.0
dropout: 0.0
max_seq_len: 64
```

Approximate model size:

```text
~3.2M parameters
```

Current model is a GPT-style causal language model:

```text
token ids
→ token embeddings + position embeddings
→ transformer blocks
→ final LayerNorm
→ tied LM head
→ next-token logits
```

The current synthetic fact generator creates examples like:

```text
Q: entity_0 lives_in ? A: city_6<eos>
Q: entity_17 works_at ? A: company_12<eos>
Q: entity_91 studied_at ? A: school_4<eos>
```

Relations:

```text
lives_in
born_in
works_at
likes
studied_at
```

Answers:

```text
city_i
company_i
thing_i
school_i
```

## 2. Completed milestone

Milestone 1 is complete.

Command that worked:

```bash
python scripts/train.py --config configs/tiny_overfit.yaml
```

Observed output:

```text
step=250 train_loss=0.2450 val_loss=0.5536
step=300 train_loss=0.2035 val_loss=0.6048
step=350 train_loss=0.1690 val_loss=0.7222
step=400 train_loss=0.1636 val_loss=0.7743
step=450 train_loss=0.1617 val_loss=0.7477
step=500 train_loss=0.1661 val_loss=0.7603
Saved checkpoint to experiments/tiny_overfit.pt
```

Sample generation:

```text
Q: entity_0 lives_in ? A: city_6<eos>>>>>>>>>>>>>
```

Interpretation:

* Model/training loop works.
* CUDA works.
* Transformer can memorize synthetic facts.
* Checkpointing works.
* Current EOS handling is broken because `<eos>` is treated as characters, not a special token.

## 3. Environment

Machine has working PyTorch/CUDA in the venv:

```text
PyTorch: 2.12.0.dev20260407+cu128
CUDA: 12.8
GPU: NVIDIA GeForce RTX 5060 Ti
```

Working check command:

```bash
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Expected output:

```text
2.12.0.dev20260407+cu128
12.8
True
NVIDIA GeForce RTX 5060 Ti
```

## 4. Development rules

Use branches per milestone.

Example:

```bash
git checkout main
git pull
git checkout -b milestone-2-fact-eval
```

Commit often.

Suggested commit style:

```bash
git commit -m "Add dense fact baseline config"
git commit -m "Add saved fact datasets and exact recall eval"
git commit -m "Add reasoning probe tasks"
git commit -m "Add read-only memory module"
```

Do not commit large checkpoints unless explicitly intended.

`.gitignore` should include:

```text
.venv/
__pycache__/
*.pyc
experiments/*.pt
.ipynb_checkpoints/
```

Small JSONL datasets for baseline reproducibility may be committed if they are not large.

## 5. Non-negotiable experimental hygiene

Before implementing memory, the project must have:

1. Saved datasets.
2. True `<eos>` token.
3. Answer-only loss masking.
4. Exact-match fact recall eval.
5. Reproducible train/val/memory splits.
6. Clear dense baseline.

Do not implement memory until these are done.

## 6. Full roadmap

### Milestone 1 — TinyCore foundation

Status: complete.

Goal:

```text
Verify that a custom small transformer trains on synthetic facts.
```

Already done:

* TinyCore model.
* Synthetic facts.
* Training loop.
* First overfit run.
* Checkpoint saving.

---

### Milestone 2 — Dense Fact Baseline Harness

Status: next immediate milestone.

Goal:

```text
Make the dense baseline reproducible and measurable.
```

This is still plumbing, not capacity science.

Do not claim 2k facts measures model capacity. A ~3.2M model may memorize 2k facts easily.

#### Required tasks

Add config:

```text
configs/dense_fact_baseline.yaml
```

Use:

```yaml
seed: 42
device: cuda

data:
  num_facts: 2000
  train_frac: 0.7
  val_frac: 0.1
  memory_write_frac: 0.1
  memory_eval_frac: 0.1
  max_seq_len: 64
  batch_size: 64
  save_dir: data/synthetic_facts/dense_fact_baseline
  regenerate: false

model:
  vocab_size: null
  d_model: 256
  n_layers: 4
  n_heads: 4
  mlp_ratio: 4.0
  dropout: 0.0

train:
  steps: 2000
  lr: 0.0005
  weight_decay: 0.01
  eval_every: 100
  ckpt_path: experiments/dense_fact_baseline.pt

eval:
  max_new_tokens: 16
  exact_match_normalize: true
```

Add saved JSONL dataset files:

```text
data/synthetic_facts/dense_fact_baseline/dataset.jsonl
data/synthetic_facts/dense_fact_baseline/train_seen.jsonl
data/synthetic_facts/dense_fact_baseline/val_seen.jsonl
data/synthetic_facts/dense_fact_baseline/memory_write.jsonl
data/synthetic_facts/dense_fact_baseline/memory_eval.jsonl
```

Each row:

```json
{
  "id": "fact_000001",
  "entity": "entity_1",
  "relation": "works_at",
  "answer": "company_17",
  "answer_type": "company",
  "prompt": "Q: entity_1 works_at ? A:",
  "text": "Q: entity_1 works_at ? A: company_17<eos>",
  "split": "train_seen",
  "seed": 42
}
```

Split definitions:

```text
train_seen   = facts trained into dense weights
val_seen     = validation facts for dense baseline
memory_write = facts reserved for later memory-write experiments
memory_eval  = facts reserved for later memory evaluation
```

For M2, dense training uses only:

```text
train_seen
```

Dense evaluation uses:

```text
val_seen
```

Memory splits are saved now but unused until memory milestones.

#### Tokenizer requirements

Upgrade tokenizer so:

```text
<pad> = real special token
<eos> = real special token
```

Char-level tokenization is okay for M2.

Implementation approach:

* Keep ordinary text as characters.
* Detect `<eos>` as one token.
* `tokenizer.pad_id` exists.
* `tokenizer.eos_id` exists.
* Generation stops at `eos_id`.
* Decode can reconstruct readable text.

Do not implement full symbolic tokenization yet unless very easy.

#### Dataset/loss requirements

Use answer-only loss masking.

For a row:

```json
{
  "prompt": "Q: entity_1 works_at ? A:",
  "answer": "company_17",
  "text": "Q: entity_1 works_at ? A: company_17<eos>"
}
```

The input should include:

```text
prompt + " " + answer + <eos>
```

Labels should be:

```text
-100 for prompt positions
real token ids for answer + eos positions
-100 for padding
```

Use:

```python
ignore_index=-100
```

in cross entropy.

#### Eval requirements

Create:

```text
src/sec/eval.py
```

Implement:

```python
def normalize_answer(text: str) -> str:
    ...

@torch.no_grad()
def generate_answer(model, tokenizer, prompt, device, max_new_tokens=16) -> str:
    ...

@torch.no_grad()
def fact_recall_accuracy(model, tokenizer, examples, device, max_new_tokens=16, limit=None):
    ...
```

Eval hygiene:

* greedy decode
* temperature 0
* stop at EOS
* normalize whitespace
* compare answer span only
* exact match

Return:

```python
{
    "accuracy": correct / total,
    "correct": correct,
    "total": total,
    "samples": [
        {
            "prompt": "...",
            "expected": "...",
            "generated": "...",
            "correct": True
        }
    ]
}
```

Training logs should print:

```text
step=100 train_loss=... val_loss=... val_recall=0.XXX correct=.../...
sample: prompt=... expected=... generated=... correct=...
```

#### M2 acceptance criteria

M2 is complete when:

1. `configs/dense_fact_baseline.yaml` exists.
2. Saved JSONL splits exist.
3. `<eos>` is a real token.
4. Generation stops at EOS.
5. Prompt tokens are masked from loss.
6. Exact-match recall is reported.
7. Dense baseline training finishes.
8. Checkpoint saves.
9. README explains how to run it.
10. Branch is committed and pushed.

Run:

```bash
python -m compileall src scripts
python scripts/train.py --config configs/tiny_overfit.yaml
python scripts/train.py --config configs/dense_fact_baseline.yaml
```

---

### Milestone 3 — Dense Capacity Sanity Sweep

Goal:

```text
Measure approximate dense memorization behavior.
```

Important: hold exposures/epochs roughly constant across dataset sizes. Do not fix only steps, because larger datasets would be under-trained.

Add configs for:

```text
5k facts
20k facts
80k facts
maybe 300k facts if runtime allows
```

Suggested files:

```text
configs/capacity_5k.yaml
configs/capacity_20k.yaml
configs/capacity_80k.yaml
configs/capacity_300k.yaml
```

Metrics:

```text
train recall
val recall
loss
tokens/sec
steps/sec
estimated exposures per fact
```

Do not spend too long on this before reasoning probes. A few points are enough.

Acceptance criteria:

* At least 2–3 dataset sizes run.
* Recall vs num facts can be plotted/logged.
* No memory module yet.

---

### Milestone 4 — Reasoning Probe / MLP Ratio Sweep

This is a kill-signal milestone for the SEC hypothesis.

Goal:

```text
Test whether dense reasoning survives when MLP width is reduced.
```

Why:

The core hypothesis requires that a narrower dense core can still reason once factual memorization is offloaded.

Add:

```text
src/sec/reasoning_tasks.py
scripts/train_reasoning.py or reuse train.py cleanly
configs/reasoning_mlp_4x.yaml
configs/reasoning_mlp_2x.yaml
configs/reasoning_mlp_1x.yaml
configs/reasoning_mlp_0_5x.yaml
```

Tasks:

```text
modular arithmetic
copy/reverse
symbol substitution
two-hop logic
```

Example modular arithmetic:

```text
Q: (17 + 23) mod 31 = ? A: 9<eos>
```

Example symbol substitution:

```text
Rules: A->B, B->C. Query: A maps to ? A: C<eos>
```

Example two-hop logic:

```text
A parent_of B. B parent_of C. A grandparent_of ? A: C<eos>
```

MLP ratios:

```text
4.0
2.0
1.0
0.5
```

Keep model depth and `d_model` fixed initially.

Metrics:

```text
exact-match reasoning accuracy
loss
parameter count
```

Acceptance criteria:

* Reasoning accuracy curve by `mlp_ratio`.
* If reasoning collapses at low MLP ratio, note it honestly.
* If reasoning holds at 1.0 or 0.5 ratio, SEC premise is supported.

---

### Milestone 5 — Read-Only Sparse Memory Module

Goal:

```text
Add deterministic/preloaded key-value memory and test whether it improves factual recall.
```

Do not implement learned writes yet.

Add:

```text
src/sec/memory.py
src/sec/tinycore_memory.py
configs/memory_read_baseline.yaml
```

Memory architecture:

```text
hidden state
→ query projection
→ top-k lookup over memory keys
→ weighted sum of values
→ learned gate
→ inject into hidden state
→ continue transformer
```

Implementation details:

* Memory keys: learned or deterministic embeddings of fact prompts.
* Memory values: learned or deterministic embeddings of answers.
* Top-k retrieval.
* Similarity: dot product or cosine.
* Gate: learned scalar/vector gate from hidden state.
* Inject at selected layers, e.g. middle block or two layers.
* Keep active dense params comparable to dense baseline.

Initial simple version:

```text
preload train/memory facts into memory
freeze or train memory depending on config
evaluate recall
```

Diagnostics required from the start:

```text
slot utilization
top-k retrieval precision
routing entropy
gate activation mean/std
memory collision rate
```

Metrics:

```text
fact recall
active dense params
memory params
total params
retrieval precision
gate stats
```

Comparisons:

```text
same-size dense TinyCore
larger dense TinyCore
TinyCore + read-only memory
```

Acceptance criteria:

* Memory model trains/runs.
* Recall metric works.
* Diagnostics print.
* Model actually uses memory, not just dense weights.

---

### Milestone 6 — RAG Baseline

Goal:

```text
Answer the obvious reviewer/interviewer question: why not just RAG?
```

Add:

```text
src/sec/rag_baseline.py
configs/rag_baseline.yaml
```

For synthetic facts, RAG can be simple but fair:

* Store facts as text.
* Retrieve by exact/entity/relation key or embedding-like sparse lookup.
* Feed retrieved fact into prompt.
* Evaluate exact answer recall.

Do not strawman RAG.

Compare:

```text
Dense TinyCore
TinyCore + sparse hidden-state memory
RAG baseline
larger dense TinyCore
```

Report:

```text
accuracy
latency/proxy cost
token overhead
implementation complexity
failure modes
```

---

### Milestone 7 — Learned Write Head

Goal:

```text
The model learns what to write into memory.
```

This is the novel part.

Add:

```text
src/sec/write_head.py
src/sec/memory_update.py
configs/learned_write.yaml
```

Components:

```text
write key projection
write value projection
write gate/policy
memory update rule
optional consolidation/replay
```

Questions:

* What facts are worth writing?
* How often does the model write?
* Does writing improve future recall?
* Does it avoid overwriting useful memory?

Diagnostics:

```text
write frequency
write gate distribution
slot overwrite rate
slot age
read-after-write accuracy
memory collision rate
```

Acceptance criteria:

* Learned write mechanism runs.
* It improves recall on facts not stored in dense weights.
* Diagnostics are interpretable.

---

### Milestone 8 — Continual Learning / Conflict Updates

Goal:

```text
Test whether memory handles updates better than fine-tuning.
```

Example:

```text
Initial:
entity_42 works_at company_3

Update:
entity_42 works_at company_9
```

Splits:

```text
old_facts
new_facts
conflict_facts
retention_eval
update_eval
```

Compare:

```text
memory update
LoRA fine-tune
full fine-tune
dense retraining
```

Metrics:

```text
new fact accuracy
old fact retention
conflict resolution accuracy
forgetting rate
update cost
training time
```

Acceptance criteria:

* Memory updates can change facts.
* Old unrelated facts are retained.
* Conflict behavior is measurable.
* Comparison against LoRA/full fine-tune exists.

---

### Milestone 9 — Writeup and Repo Polish

Goal:

```text
Make this usable for interviews, GitHub, and possibly a blog/research note.
```

Add:

```text
docs/architecture.md
docs/experiments.md
docs/results.md
docs/future_work.md
```

README should include:

* project motivation
* architecture diagram
* current status
* how to run experiments
* results table
* limitations
* roadmap

Be honest. Avoid overclaiming.

Correct framing:

```text
TinyMemCore explores whether sparse learned memory can improve factual recall and continual updates for small transformers at fixed active compute.
```

Avoid:

```text
50M model equals 8B model
brain-like AGI
solves continual learning
```

## 7. Full project comparison table to eventually produce

Target final table:

```text
Model / Method             Active Params   Memory Params   Facts   Recall   Update Cost   Notes
Dense TinyCore             X               0               N       ...
Larger Dense TinyCore      Y               0               N       ...
TinyCore + Read Memory     X               M               N       ...
TinyCore + Learned Writes  X               M               N       ...
RAG Baseline               X               external        N       ...
LoRA Update                X + adapter      0               N       ...
```

## 8. Important design principles

1. Always separate active dense compute from memory/storage params.
2. Never compare memory model to dense model without reporting memory size.
3. Use exact-match recall for facts.
4. Use reasoning accuracy for reasoning probes.
5. Keep train/val/memory splits reproducible.
6. Prefer simple, auditable synthetic tasks before complex datasets.
7. Add diagnostics when adding mechanisms.
8. Do not overclaim.

## 9. Immediate next action

Start with Milestone 2 only.

Commands:

```bash
cd ~/projects/coding-projects/tinymemcore
source .venv/bin/activate
git checkout main
git pull
git checkout -b milestone-2-fact-eval
```

Then implement:

```text
saved JSONL dataset
true EOS token
answer-only loss masking
exact-match recall eval
dense_fact_baseline.yaml
README update
```

Run:

```bash
python -m compileall src scripts
python scripts/train.py --config configs/tiny_overfit.yaml
python scripts/train.py --config configs/dense_fact_baseline.yaml
```

Commit:

```bash
git add .
git commit -m "Add dense fact baseline harness"
git push -u origin milestone-2-fact-eval
```

Then proceed to Milestone 3 or 4 depending on results.

Recommended order after M2:

```text
M3: quick dense capacity sanity, only a few points
M4: reasoning MLP-ratio probe
M5: read-only memory
```

Do not spend weeks on capacity sweeps before reasoning probes.
