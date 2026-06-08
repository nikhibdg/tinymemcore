from typing import Any, Dict, List

import torch


def normalize_answer(text: str) -> str:
    text = text.replace("<eos>", "")
    return " ".join(text.strip().split())


@torch.no_grad()
def generate_answer(model, tokenizer, prompt: str, device, max_new_tokens: int = 16) -> str:
    model.eval()
    context = prompt if prompt.endswith(" ") else f"{prompt} "
    prompt_ids = tokenizer.encode(context)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    generated = model.generate(input_ids, max_new_tokens=max_new_tokens, eos_id=tokenizer.eos_id)
    new_ids = generated[0, len(prompt_ids) :].tolist()

    if tokenizer.eos_id in new_ids:
        new_ids = new_ids[: new_ids.index(tokenizer.eos_id)]

    return normalize_answer(tokenizer.decode(new_ids))


@torch.no_grad()
def fact_recall_accuracy(
    model,
    tokenizer,
    examples: List[Dict[str, Any]],
    device,
    max_new_tokens: int = 16,
    limit: int | None = None,
):
    rows = examples[:limit] if limit is not None else examples
    correct = 0
    samples = []

    for row in rows:
        expected = normalize_answer(row["answer"])
        generated = generate_answer(
            model,
            tokenizer,
            row["prompt"],
            device,
            max_new_tokens=max_new_tokens,
        )
        is_correct = generated == expected
        correct += int(is_correct)
        samples.append(
            {
                "prompt": row["prompt"],
                "expected": expected,
                "generated": generated,
                "correct": is_correct,
            }
        )

    total = len(rows)
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "samples": samples,
    }
