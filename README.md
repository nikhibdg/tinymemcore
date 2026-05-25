
# SEC Project Starter

SEC = Sparse Episodic Cortex / sparse learned memory for small transformers.

This starter gets you to the first milestone:

> Train a tiny transformer from scratch on synthetic fact-recall data and verify the plumbing works.

## Setup

```bash
cd sec_project_starter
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

## Next milestones

1. TinyCore baseline on synthetic facts.
2. Reasoning-only probes with varied MLP ratios.
3. Add memory module v1.
4. Compare memory model vs dense baseline.
