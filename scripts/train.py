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

from sec import TinyCoreLM, TinyCoreConfig, FactDataset, CharTokenizer, build_fact_examples
from sec.tinycore import count_parameters


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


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

    examples = build_fact_examples(cfg["data"]["num_facts"], seed=cfg["seed"])
    texts = [full for _, full in examples]
    tokenizer = CharTokenizer(texts)

    split = int(len(texts) * cfg["data"]["train_frac"])
    train_texts = texts[:split]
    val_texts = texts[split:]

    train_ds = FactDataset(train_texts, tokenizer, cfg["data"]["max_seq_len"])
    val_ds = FactDataset(val_texts, tokenizer, cfg["data"]["max_seq_len"])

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
                print(f"\nstep={step} train_loss={loss.item():.4f} val_loss={val_loss:.4f}")

                # quick qualitative sample
                prompt, _ = examples[0]
                prompt_ids = torch.tensor([tokenizer.encode(prompt)], device=device)
                gen = model.generate(prompt_ids, max_new_tokens=24)[0].tolist()
                print("sample:", tokenizer.decode(gen))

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
            "config": cfg,
        },
        ckpt_path,
    )
    print(f"Saved checkpoint to {ckpt_path}")


if __name__ == "__main__":
    main()
