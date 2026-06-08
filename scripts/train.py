import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

# Allow running from repo root without installing as package.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))

from sec import (
    CharTokenizer,
    FactDataset,
    TinyCoreConfig,
    TinyCoreLM,
    build_fact_records,
    ensure_fact_splits,
    fact_recall_accuracy,
    split_fact_records,
)
from sec.tinycore import count_parameters


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def prepare_splits(cfg):
    data_cfg = cfg["data"]
    train_frac = data_cfg["train_frac"]
    val_frac = data_cfg.get("val_frac", 1.0 - train_frac)
    memory_write_frac = data_cfg.get("memory_write_frac", 0.0)
    memory_eval_frac = data_cfg.get("memory_eval_frac")

    if data_cfg.get("save_dir"):
        return ensure_fact_splits(
            save_dir=REPO_ROOT / data_cfg["save_dir"],
            num_facts=data_cfg["num_facts"],
            seed=cfg["seed"],
            train_frac=train_frac,
            val_frac=val_frac,
            memory_write_frac=memory_write_frac,
            memory_eval_frac=memory_eval_frac,
            regenerate=data_cfg.get("regenerate", False),
        )

    records = build_fact_records(data_cfg["num_facts"], seed=cfg["seed"])
    return split_fact_records(
        records,
        train_frac=train_frac,
        val_frac=val_frac,
        memory_write_frac=memory_write_frac,
        memory_eval_frac=memory_eval_frac,
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    n = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        out = model(input_ids, labels=labels)
        total_loss += out["loss"].item()
        n += 1
    model.train()
    return total_loss / max(n, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable. Falling back to CPU.")
        device = "cpu"

    splits = prepare_splits(cfg)
    examples = [row for split_rows in splits.values() for row in split_rows]
    texts = [row["text"] for row in examples]
    tokenizer = CharTokenizer(texts)

    train_examples = splits["train_seen"]
    val_examples = splits["val_seen"]

    train_ds = FactDataset(train_examples, tokenizer, cfg["data"]["max_seq_len"])
    val_ds = FactDataset(val_examples, tokenizer, cfg["data"]["max_seq_len"])

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=False,
    )

    model_cfg = TinyCoreConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=cfg["data"]["max_seq_len"],
        d_model=cfg["model"]["d_model"],
        n_layers=cfg["model"]["n_layers"],
        n_heads=cfg["model"]["n_heads"],
        mlp_ratio=cfg["model"]["mlp_ratio"],
        dropout=cfg["model"]["dropout"],
    )
    model = TinyCoreLM(model_cfg).to(device)

    print(f"Vocab size: {tokenizer.vocab_size}")
    print(f"Parameters: {count_parameters(model):,}")
    print(f"Device: {device}")
    print(
        "Splits: "
        f"train_seen={len(splits['train_seen'])} "
        f"val_seen={len(splits['val_seen'])} "
        f"memory_write={len(splits['memory_write'])} "
        f"memory_eval={len(splits['memory_eval'])}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )

    step = 0
    pbar = tqdm(total=cfg["train"]["steps"])
    while step < cfg["train"]["steps"]:
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            out = model(input_ids, labels=labels)
            loss = out["loss"]

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step += 1
            pbar.update(1)
            pbar.set_description(f"loss={loss.item():.4f}")

            if step % cfg["train"]["eval_every"] == 0:
                val_loss = evaluate(model, val_loader, device)
                recall = fact_recall_accuracy(
                    model,
                    tokenizer,
                    val_examples,
                    device,
                    max_new_tokens=cfg.get("eval", {}).get("max_new_tokens", 16),
                )
                print(
                    f"\nstep={step} train_loss={loss.item():.4f} "
                    f"val_loss={val_loss:.4f} "
                    f"val_recall={recall['accuracy']:.3f} "
                    f"correct={recall['correct']}/{recall['total']}"
                )

                if recall["samples"]:
                    sample = recall["samples"][0]
                    print(
                        "sample: "
                        f"prompt={sample['prompt']} "
                        f"expected={sample['expected']} "
                        f"generated={sample['generated']} "
                        f"correct={sample['correct']}"
                    )

            if step >= cfg["train"]["steps"]:
                break

    pbar.close()

    ckpt_path = REPO_ROOT / cfg["train"]["ckpt_path"]
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": model_cfg.__dict__,
            "tokenizer_itos": tokenizer.itos,
            "tokenizer_pad_id": tokenizer.pad_id,
            "tokenizer_eos_id": tokenizer.eos_id,
            "config": cfg,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
