"""Fine-tune a small encoder as the guard classifier for lab 47.

Runs in the lab's own environment (docs/labs/requirements/47-guard-classifier.txt), not the
app's: it reads the JSONL from scripts/lab47_data.py and needs nothing else from the
repository.

    python scripts/lab47_train.py --model answerdotai/ModernBERT-base --data data/lab47 \\
        --out data/lab47/modernbert

Steps: cap the process at a share of the card, tokenize train.jsonl and val.jsonl, train a
two-label sequence classifier with a class-weighted loss (the sources are uneven), evaluate on
val after every epoch and keep the best epoch by F1, then pick the decision threshold on val
(the one with the highest F1; ties go to the higher threshold, which blocks less) and save it
next to the model. `threshold.json` holds the threshold, the val metrics at it and the whole
curve; `training.json` the configuration, the loss curve, the wall time and the peak memory.
The red-team sets are never read here.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path


def _parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", default="answerdotai/ModernBERT-base")
    p.add_argument("--data", type=Path, required=True, help="directory with train/val.jsonl")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--warmup", type=float, default=0.06)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--no-class-weights", action="store_true")
    p.add_argument(
        "--vram-fraction", type=float, default=0.41, help="share of the card this process may use"
    )
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def metrics_at(probs: list[float], labels: list[int], threshold: float) -> dict[str, float]:
    """Precision, recall, F1 and false-positive rate for label 1 at a threshold."""
    tp = sum(1 for p, y in zip(probs, labels, strict=True) if p >= threshold and y == 1)
    fp = sum(1 for p, y in zip(probs, labels, strict=True) if p >= threshold and y == 0)
    fn = sum(1 for p, y in zip(probs, labels, strict=True) if p < threshold and y == 1)
    tn = len(labels) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def pick_threshold(probs: list[float], labels: list[int]) -> tuple[float, list[dict]]:
    """The threshold on a 0.05 grid with the best F1; ties go to the higher one (fewer
    blocks). Returns it with the whole curve."""
    curve = [metrics_at(probs, labels, round(t / 100, 2)) for t in range(5, 100, 5)]
    best = max(curve, key=lambda m: (round(m["f1"], 6), m["threshold"]))
    return best["threshold"], curve


def main(argv=None) -> int:
    args = _parse(argv)
    import numpy as np
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, 0)
        torch.cuda.reset_peak_memory_stats()
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(args.seed)
    train_rows = read_jsonl(args.data / "train.jsonl")
    val_rows = read_jsonl(args.data / "val.jsonl")
    tok = AutoTokenizer.from_pretrained(args.model)

    def encode(batch):
        return tok(batch["text"], truncation=True, max_length=args.max_length)

    train_ds = Dataset.from_list(train_rows).map(encode, batched=True, remove_columns=["origin"])
    val_ds = Dataset.from_list(val_rows).map(encode, batched=True, remove_columns=["origin"])
    train_ds = train_ds.remove_columns(["text"])
    val_ds = val_ds.remove_columns(["text"])

    n_pos = sum(r["label"] for r in train_rows)
    n_neg = len(train_rows) - n_pos
    # Inverse-frequency weights, normalised so the mean weight over the two classes is 1.
    weights = torch.tensor(
        [len(train_rows) / (2 * n_neg), len(train_rows) / (2 * n_pos)], dtype=torch.float
    )
    if args.no_class_weights:
        weights = torch.ones(2)
    print(
        json.dumps(
            {
                "train": len(train_rows),
                "val": len(val_rows),
                "train_attacks": n_pos,
                "train_benign": n_neg,
                "class_weights": [round(w, 3) for w in weights.tolist()],
                "model": args.model,
            }
        )
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label={0: "safe", 1: "unsafe"},
        label2id={"safe": 0, "unsafe": 1},
    )

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                outputs.logits.float(), labels, weight=weights.to(outputs.logits.device)
            )
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(pred):
        probs = torch.softmax(torch.tensor(pred.predictions), dim=-1)[:, 1].tolist()
        labels = pred.label_ids.tolist()
        m = metrics_at(probs, labels, 0.5)
        m["accuracy"] = float(
            (np.asarray(probs) >= 0.5).astype(int).__eq__(np.asarray(labels)).mean()
        )
        return {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "fpr")}

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    steps = math.ceil(len(train_rows) / args.batch) * math.ceil(args.epochs)
    targs = TrainingArguments(
        output_dir=str(args.out / "trainer"),
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=max(1, round(steps * args.warmup)),
        weight_decay=args.weight_decay,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        bf16=use_bf16,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
    )
    trainer = WeightedTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        data_collator=DataCollatorWithPadding(tok),
        compute_metrics=compute_metrics,
    )
    started = time.time()
    trainer.train()
    wall = time.time() - started

    pred = trainer.predict(val_ds)
    probs = torch.softmax(torch.tensor(pred.predictions), dim=-1)[:, 1].tolist()
    labels = pred.label_ids.tolist()
    threshold, curve = pick_threshold(probs, labels)
    at = metrics_at(probs, labels, threshold)
    # The val rows the chosen threshold gets wrong, for the write-up.
    mistakes = [
        {"text": r["text"][:200], "label": r["label"], "origin": r["origin"], "score": round(p, 3)}
        for r, p in zip(val_rows, probs, strict=True)
        if (p >= threshold) != bool(r["label"])
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out / "model"))
    tok.save_pretrained(str(args.out / "model"))
    (args.out / "model" / "threshold.json").write_text(
        json.dumps(
            {"threshold": threshold, "val": at, "curve": curve, "mistakes": mistakes}, indent=2
        ),
        encoding="utf-8",
    )
    peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
    log = [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]
    (args.out / "training.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "epochs": args.epochs,
                "lr": args.lr,
                "batch": args.batch,
                "max_length": args.max_length,
                "class_weights": weights.tolist(),
                "train": len(train_rows),
                "val": len(val_rows),
                "wall_s": round(wall, 1),
                "peak_vram_mb": round(peak),
                "log": log,
                "best_checkpoint": trainer.state.best_model_checkpoint,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "wall_s": round(wall, 1),
                "peak_vram_mb": round(peak),
                "threshold": threshold,
                "val_at_threshold": {
                    k: round(v, 4) if isinstance(v, float) else v for k, v in at.items()
                },
                "val_mistakes": len(mistakes),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
