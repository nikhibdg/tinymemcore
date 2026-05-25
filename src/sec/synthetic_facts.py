import random
from dataclasses import dataclass
from typing import List, Tuple, Dict

import torch
from torch.utils.data import Dataset


def build_fact_examples(num_facts: int, seed: int = 42) -> List[Tuple[str, str]]:
    """
    Creates simple synthetic facts.

    Example:
      prompt: "entity_17 lives_in"
      answer: "city_42"

    The LM sees:
      "Q: entity_17 lives_in ? A: city_42<eos>"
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

    examples = []
    for i in range(num_facts):
        entity = f"entity_{i}"
        rel = rng.choice(relations)
        ans = rng.choice(answer_pool[rel])
        prompt = f"Q: {entity} {rel} ? A:"
        full = f"{prompt} {ans}<eos>"
        examples.append((prompt, full))
    return examples


class CharTokenizer:
    """
    Minimal character tokenizer for synthetic experiments.
    This keeps the first milestone simple and dependency-free.
    """
    def __init__(self, texts: List[str]):
        chars = sorted(set("".join(texts)))
        special = ["<pad>"]
        self.itos = special + chars
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}
        self.pad_id = self.stoi["<pad>"]

    def encode(self, text: str) -> List[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[i] for i in ids if i != self.pad_id)

    @property
    def vocab_size(self) -> int:
        return len(self.itos)


class FactDataset(Dataset):
    def __init__(self, texts: List[str], tokenizer: CharTokenizer, max_seq_len: int):
        self.texts = texts
        self.tok = tokenizer
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ids = self.tok.encode(self.texts[idx])
        ids = ids[: self.max_seq_len]

        # causal LM: input predicts next token
        x = ids[:-1]
        y = ids[1:]

        pad_len = self.max_seq_len - 1 - len(x)
        if pad_len > 0:
            x = x + [self.tok.pad_id] * pad_len
            y = y + [self.tok.pad_id] * pad_len

        return {
            "input_ids": torch.tensor(x, dtype=torch.long),
            "labels": torch.tensor(y, dtype=torch.long),
        }
