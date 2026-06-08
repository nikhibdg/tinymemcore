import random
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
from torch.utils.data import Dataset

SPLIT_NAMES = ("train_seen", "val_seen", "memory_write", "memory_eval")


def _answer_type(relation: str) -> str:
    if relation in {"lives_in", "born_in"}:
        return "city"
    if relation == "works_at":
        return "company"
    if relation == "studied_at":
        return "school"
    if relation == "likes":
        return "thing"
    raise ValueError(f"Unknown relation: {relation}")


def build_fact_records(num_facts: int, seed: int = 42) -> List[Dict[str, Any]]:
    """
    Creates deterministic synthetic fact records.

    Rows intentionally keep prompt and answer separate so training can mask
    prompt tokens from the loss and evaluation can compare only answer spans.
    """
    rng = random.Random(seed)
    relations = ["lives_in", "works_at", "likes", "born_in", "studied_at"]
    cities = [f"city_{i}" for i in range(max(32, num_facts // 2))]
    companies = [f"company_{i}" for i in range(max(32, num_facts // 2))]
    things = [f"thing_{i}" for i in range(max(32, num_facts // 2))]
    schools = [f"school_{i}" for i in range(max(32, num_facts // 2))]

    answer_pool = {
        "lives_in": cities,
        "born_in": cities,
        "works_at": companies,
        "likes": things,
        "studied_at": schools,
    }

    records = []
    for i in range(num_facts):
        entity = f"entity_{i}"
        relation = rng.choice(relations)
        answer = rng.choice(answer_pool[relation])
        prompt = f"Q: {entity} {relation} ? A:"
        records.append(
            {
                "id": f"fact_{i:06d}",
                "entity": entity,
                "relation": relation,
                "answer": answer,
                "answer_type": _answer_type(relation),
                "prompt": prompt,
                "text": f"{prompt} {answer}<eos>",
                "split": None,
                "seed": seed,
            }
        )
    return records


def split_fact_records(
    records: List[Dict[str, Any]],
    train_frac: float,
    val_frac: float,
    memory_write_frac: float = 0.0,
    memory_eval_frac: float | None = None,
) -> Dict[str, List[Dict[str, Any]]]:
    num_facts = len(records)
    train_n = int(num_facts * train_frac)
    val_n = int(num_facts * val_frac)
    memory_write_n = int(num_facts * memory_write_frac)

    used = train_n + val_n + memory_write_n
    if memory_eval_frac is None:
        memory_eval_n = num_facts - used
    else:
        memory_eval_n = int(num_facts * memory_eval_frac)

    if used + memory_eval_n > num_facts:
        raise ValueError("Configured split fractions allocate more facts than exist.")

    split_counts = {
        "train_seen": train_n,
        "val_seen": val_n,
        "memory_write": memory_write_n,
        "memory_eval": num_facts - used,
    }
    if memory_eval_frac is not None and split_counts["memory_eval"] != memory_eval_n:
        split_counts["memory_eval"] = memory_eval_n

    splits: Dict[str, List[Dict[str, Any]]] = {}
    start = 0
    for split_name in SPLIT_NAMES:
        end = start + split_counts[split_name]
        split_rows = []
        for row in records[start:end]:
            split_row = dict(row)
            split_row["split"] = split_name
            split_rows.append(split_row)
        splits[split_name] = split_rows
        start = end

    if start < num_facts:
        for row in records[start:]:
            split_row = dict(row)
            split_row["split"] = "memory_eval"
            splits["memory_eval"].append(split_row)

    return splits


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_fact_splits(save_dir: Path, splits: Dict[str, List[Dict[str, Any]]]) -> None:
    all_rows = []
    for split_name in SPLIT_NAMES:
        rows = splits[split_name]
        all_rows.extend(rows)
        write_jsonl(save_dir / f"{split_name}.jsonl", rows)
    write_jsonl(save_dir / "dataset.jsonl", all_rows)


def load_fact_splits(save_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    return {split_name: read_jsonl(save_dir / f"{split_name}.jsonl") for split_name in SPLIT_NAMES}


def ensure_fact_splits(
    save_dir: Path,
    num_facts: int,
    seed: int,
    train_frac: float,
    val_frac: float,
    memory_write_frac: float = 0.0,
    memory_eval_frac: float | None = None,
    regenerate: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    split_paths = [save_dir / f"{split_name}.jsonl" for split_name in SPLIT_NAMES]
    dataset_path = save_dir / "dataset.jsonl"
    if not regenerate and dataset_path.exists() and all(path.exists() for path in split_paths):
        return load_fact_splits(save_dir)

    records = build_fact_records(num_facts=num_facts, seed=seed)
    splits = split_fact_records(
        records,
        train_frac=train_frac,
        val_frac=val_frac,
        memory_write_frac=memory_write_frac,
        memory_eval_frac=memory_eval_frac,
    )
    save_fact_splits(save_dir, splits)
    return splits


def build_fact_examples(num_facts: int, seed: int = 42) -> List[Tuple[str, str]]:
    """
    Creates simple synthetic facts.

    Example:
      prompt: "entity_17 lives_in"
      answer: "city_42"

    The LM sees:
      "Q: entity_17 lives_in ? A: city_42<eos>"
    """
    return [(row["prompt"], row["text"]) for row in build_fact_records(num_facts, seed)]


class CharTokenizer:
    """
    Minimal character tokenizer for synthetic experiments.
    Keeps ordinary text as characters while treating <pad> and <eos> as real
    special tokens.
    """
    pad_token = "<pad>"
    eos_token = "<eos>"

    def __init__(self, texts: List[str]):
        chars = sorted({tok for text in texts for tok in self._scan(text) if tok != self.eos_token})
        special = [self.pad_token, self.eos_token]
        self.itos = special + chars
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}
        self.pad_id = self.stoi[self.pad_token]
        self.eos_id = self.stoi[self.eos_token]

    def _scan(self, text: str) -> List[str]:
        tokens = []
        i = 0
        while i < len(text):
            if text.startswith(self.eos_token, i):
                tokens.append(self.eos_token)
                i += len(self.eos_token)
            else:
                tokens.append(text[i])
                i += 1
        return tokens

    def encode(self, text: str) -> List[int]:
        return [self.stoi[token] for token in self._scan(text)]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[i] for i in ids if i != self.pad_id)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)


class FactDataset(Dataset):
    def __init__(self, examples: List[str | Dict[str, Any]], tokenizer: CharTokenizer, max_seq_len: int):
        self.examples = examples
        self.tok = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        example = self.examples[idx]
        if isinstance(example, str):
            text = example
            prompt_len = 0
        else:
            text = example["text"]
            prompt_len = len(self.tok.encode(example["prompt"] + " "))

        ids = self.tok.encode(text)[: self.max_seq_len]

        # causal LM: input predicts next token
        x = ids[:-1]
        y = ids[1:]

        if prompt_len > 0:
            first_answer_label_idx = max(prompt_len - 1, 0)
            y = [-100 if i < first_answer_label_idx else label for i, label in enumerate(y)]

        pad_len = self.max_seq_len - 1 - len(x)
        if pad_len > 0:
            x = x + [self.tok.pad_id] * pad_len
            y = y + [-100] * pad_len

        return {
            "input_ids": torch.tensor(x, dtype=torch.long),
            "labels": torch.tensor(y, dtype=torch.long),
        }
