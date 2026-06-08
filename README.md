
# TinyMemCore

SEC = Sparse Episodic Cortex / sparse learned memory for small transformers.

TinyMemCore is a small research codebase for testing whether a compact dense
transformer can separate computation from factual storage. Milestone 2 keeps the
project on a dense-only baseline: saved synthetic facts, answer-only loss, real
EOS handling, and exact-match recall.

No memory module is implemented yet.

## Setup

```bash
cd tinymemcore
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the first overfit test

```bash
python scripts/train.py --config configs/tiny_overfit.yaml
```

Expected behavior:
- Training loss should fall quickly.
- Validation accuracy is not important for the overfit run.
- The goal is to prove model, dataset, tokenizer, loop, checkpointing, and eval all work.

## Run the dense fact baseline

```bash
python scripts/train.py --config configs/dense_fact_baseline.yaml
```

This config uses 2,000 deterministic synthetic facts and writes reproducible
JSONL artifacts to:

```text
data/synthetic_facts/dense_fact_baseline/
```

The dense model trains only on `train_seen.jsonl`, validates on
`val_seen.jsonl`, and keeps `memory_write.jsonl` plus `memory_eval.jsonl`
reserved for later memory milestones. Training logs include validation loss,
exact-match validation recall, and one generated sample.

Checkpoints are saved under `experiments/` and are ignored by git.

## Next milestones

1. TinyCore baseline on synthetic facts.
2. Dense capacity sanity sweep.
3. Reasoning-only probes with varied MLP ratios.
4. Add memory module v1.
5. Compare memory model vs dense baseline.
