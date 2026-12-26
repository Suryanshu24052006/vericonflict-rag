"""Fine-tune DeBERTa-v3-base for NLI on FEVER + SICK, in FP16, on one 16 GB T4.

    pip install -e ".[ml]" && python scripts/train_nli_kaggle_t4.py --out models/nli

Writes the model, tokenizer and metrics.json (test scores, fitted temperature, measured peak
VRAM and minutes per epoch). To use it:

    VERICONFLICT_NLI_MODEL=models/nli VERICONFLICT_NLI_TEMPERATURE=<temperature from metrics.json>
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from vericonflict.conflict_model import fit_temperature

LABELS = ["entailment", "neutral", "contradiction"]
FEVER = ("pietrolesci/nli_fever", "1eddac63112eee1fdf1966e0bca27a5ff248c772")
SICK = ("yangwang825/sick", "4c90d63ab7702fcb591bb3a4d5d9bd1ccff50127")

Example = tuple[str, str, int]  # premise, hypothesis, label


def load_hub_data(max_fever: int, seed: int) -> dict[str, list[Example]]:
    from datasets import load_dataset

    fever = load_dataset(FEVER[0], revision=FEVER[1])
    sick = load_dataset(SICK[0], revision=SICK[1])

    def fever_rows(split: str) -> list[Example]:
        # This dataset stores the claim under "premise" and the evidence under "hypothesis".
        # At inference the evidence is the premise, so the columns are swapped back here.
        return [
            (r["hypothesis"], r["premise"], int(r["label"]))
            for r in fever[split]
            if r["label"] in (0, 1, 2) and r["hypothesis"]
        ]

    def sick_rows(split: str) -> list[Example]:
        return [(r["text1"], r["text2"], int(r["label"])) for r in sick[split]]

    rng = random.Random(seed)
    train = fever_rows("train")
    rng.shuffle(train)
    # Hold out by claim, so no claim appears in both training and calibration.
    claims = sorted({hypothesis for _, hypothesis, _ in train[:max_fever]})
    held_out = set(rng.sample(claims, max(1, len(claims) // 20)))
    kept = train[:max_fever]
    return {
        "train": [e for e in kept if e[1] not in held_out] + sick_rows("train"),
        "calibration": [e for e in kept if e[1] in held_out] + sick_rows("validation"),
        "fever_dev": fever_rows("dev"),
        "sick_test": sick_rows("test"),
    }


def load_jsonl_data(path: Path) -> dict[str, list[Example]]:
    """One file of {"premise", "hypothesis", "label"} rows, split 80/10/10. For smoke tests."""
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    examples = [(r["premise"], r["hypothesis"], LABELS.index(r["label"])) for r in rows]
    a, b = int(len(examples) * 0.8), int(len(examples) * 0.9)
    return {"train": examples[:a], "calibration": examples[a:b], "test": examples[b:]}


def f1_scores(labels: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    scores = {}
    for i, name in enumerate(LABELS):
        tp = int(((predicted == i) & (labels == i)).sum())
        total = int((predicted == i).sum() + (labels == i).sum())
        scores[f"f1_{name}"] = 2 * tp / total if total else 0.0
    scores["f1_macro"] = float(np.mean(list(scores.values())))
    scores["accuracy"] = float((predicted == labels).mean())
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", default="microsoft/deberta-v3-base")
    parser.add_argument("--out", type=Path, default=Path("models/nli"))
    parser.add_argument("--data-jsonl", type=Path, help="train on a local file instead")
    parser.add_argument("--max-fever", type=int, default=60_000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    data = (
        load_jsonl_data(args.data_jsonl)
        if args.data_jsonl
        else load_hub_data(args.max_fever, args.seed)
    )
    print({name: len(rows) for name, rows in data.items()}, flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # Weights stay in FP32; autocast runs the forward pass in FP16. Loading the weights in FP16
    # would make GradScaler fail with "Attempting to unscale FP16 gradients".
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=3,
        id2label=dict(enumerate(LABELS)),
        label2id={name: i for i, name in enumerate(LABELS)},
        dtype=torch.float32,
        ignore_mismatched_sizes=True,
    ).to(device)

    def collate(batch: list[Example]) -> dict[str, torch.Tensor]:
        encoded = tokenizer(
            [p for p, _, _ in batch],
            [h for _, h, _ in batch],
            truncation="longest_first",
            max_length=args.max_length,
            padding=True,
            return_tensors="pt",
        )
        return {**encoded, "labels": torch.tensor([label for _, _, label in batch])}

    def predict(rows: list[Example]) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        probs = []
        with torch.inference_mode(), torch.autocast(device.type, torch.float16, enabled=amp):
            for batch in DataLoader(rows, batch_size=args.batch_size * 4, collate_fn=collate):
                batch.pop("labels")
                logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
                probs.append(logits.float().softmax(-1).cpu().numpy())
        return np.concatenate(probs), np.array([label for _, _, label in rows])

    loader = DataLoader(
        data["train"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed),
        pin_memory=amp,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    updates = -(-len(loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, updates // 10, updates)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    if amp:
        torch.cuda.reset_peak_memory_stats()

    minutes = []
    for epoch in range(args.epochs):
        model.train()
        start = time.perf_counter()
        for step, batch in enumerate(loader, start=1):
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device.type, torch.float16, enabled=amp):
                loss = model(**inputs).loss
            scaler.scale(loss / args.grad_accum).backward()
            if step % args.grad_accum == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= scale:  # the step was not skipped for overflow
                    scheduler.step()
            if step % 200 == 0:
                print(f"epoch {epoch + 1} step {step}/{len(loader)} loss {loss:.4f}", flush=True)
        minutes.append((time.perf_counter() - start) / 60)

    calibration_probs, calibration_labels = predict(data["calibration"])
    metrics: dict[str, Any] = {
        "base_model": args.model,
        "train_examples": len(data["train"]),
        "temperature": fit_temperature(calibration_probs, calibration_labels.tolist()),
        "minutes_per_epoch": minutes,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30 if amp else None,
    }
    for name, rows in data.items():
        if name not in ("train", "calibration"):
            probs, labels = predict(rows)
            metrics[name] = f1_scores(labels, probs.argmax(axis=1))
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
