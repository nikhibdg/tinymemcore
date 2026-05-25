import sys
from pathlib import Path
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT / "src"))

from sec.tinycore import TinyCoreLM, TinyCoreConfig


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
