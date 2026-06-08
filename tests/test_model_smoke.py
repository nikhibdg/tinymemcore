import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))

from sec.tinycore import TinyCoreLM, TinyCoreConfig
from sec.synthetic_facts import CharTokenizer, FactDataset


def test_forward_smoke():
    cfg = TinyCoreConfig(
        vocab_size=32,
        max_seq_len=16,
        d_model=64,
        n_layers=2,
        n_heads=4,
        mlp_ratio=2.0,
    )
    model = TinyCoreLM(cfg)
    x = torch.randint(0, 32, (2, 16))
    out = model(x, labels=x)
    assert out["loss"] is not None
    assert out["logits"].shape == (2, 16, 32)


def test_tokenizer_treats_eos_as_special_token():
    tokenizer = CharTokenizer(["Q: entity_1 works_at ? A: company_17<eos>"])
    ids = tokenizer.encode("company_17<eos>")

    assert ids[-1] == tokenizer.eos_id
    assert tokenizer.decode(ids) == "company_17<eos>"
    assert tokenizer.pad_id != tokenizer.eos_id


def test_fact_dataset_masks_prompt_and_padding_labels():
    row = {
        "prompt": "Q: entity_1 works_at ? A:",
        "answer": "company_17",
        "text": "Q: entity_1 works_at ? A: company_17<eos>",
    }
    tokenizer = CharTokenizer([row["text"]])
    item = FactDataset([row], tokenizer, max_seq_len=64)[0]
    prompt_len = len(tokenizer.encode(row["prompt"] + " "))
    answer_ids = tokenizer.encode(row["answer"])

    labels = item["labels"].tolist()
    assert all(label == -100 for label in labels[: prompt_len - 1])
    assert labels[prompt_len - 1] == answer_ids[0]
    assert tokenizer.eos_id in labels
    assert all(label == -100 for label in labels[labels.index(tokenizer.eos_id) + 1 :])


def test_generate_stops_at_eos():
    class AlwaysEosLM(TinyCoreLM):
        def __init__(self, cfg, eos_id):
            super().__init__(cfg)
            self.eos_id = eos_id

        def forward(self, input_ids, labels=None):
            bsz, seq_len = input_ids.shape
            logits = torch.zeros(bsz, seq_len, self.cfg.vocab_size, device=input_ids.device)
            logits[:, :, self.eos_id] = 1.0
            return {"loss": None, "logits": logits}

    cfg = TinyCoreConfig(vocab_size=8, max_seq_len=8, d_model=16, n_layers=1, n_heads=4)
    model = AlwaysEosLM(cfg, eos_id=3)
    generated = model.generate(torch.tensor([[1, 2]]), max_new_tokens=5, eos_id=3)

    assert generated.tolist() == [[1, 2, 3]]
