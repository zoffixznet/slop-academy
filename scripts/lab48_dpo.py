"""Preference-tune a small chat model with DPO and LoRA on the lab 48 pairs.

Runs in the lab's own environment (docs/labs/requirements/48-dpo-from-feedback.txt), not the
app's: it reads the JSONL from scripts/lab48_pairs.py and needs nothing else from the
repository.

    python scripts/lab48_dpo.py --base Qwen/Qwen3-1.7B --pairs data/lab48/pairs.jsonl \\
        --out data/lab48/run-1.7b --qlora
    python scripts/lab48_dpo.py --base Qwen/Qwen3-1.7B --out data/lab48/run-1.7b --merge-only

Steps: cap the process at a share of the card, render and count every pair (pairs longer
than --max-length are dropped, not truncated: a cut prompt is a different prompt), hold out a
share of the questions as the eval set, train the adapter with the reference log-probabilities
computed once up front (with LoRA the reference is the base with the adapter off), save it,
then merge it into the base in bf16 on the CPU and save the merged model with the tokenizer.
`training.json` in the output directory records the configuration, the reward curves
(`rewards/accuracies`, `rewards/margins`, the eval ones), the wall time and the peak memory.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path


def _parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--base", default="Qwen/Qwen3-1.7B")
    p.add_argument("--pairs", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--qlora", action="store_true", help="load the base in 4-bit NF4")
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=6144, help="prompt plus reply, in tokens")
    p.add_argument("--eval-fraction", type=float, default=0.1, help="share of questions held out")
    p.add_argument(
        "--vram-fraction", type=float, default=0.41, help="share of the card this process may use"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--render", action="store_true", help="print the first rendered pair and stop")
    p.add_argument(
        "--merge-only", action="store_true", help="only merge the saved adapter (no GPU)"
    )
    return p.parse_args(argv)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def split_by_question(
    pairs: list[dict], fraction: float, seed: int
) -> tuple[list[dict], list[dict]]:
    """Eval pairs come from whole questions, never from the other pair of a training
    question. At least one question is held out whenever the fraction is above zero."""
    questions = sorted({p["question_id"] for p in pairs})
    if fraction <= 0 or len(questions) < 2:
        return pairs, []
    rng = random.Random(seed)
    rng.shuffle(questions)
    held = set(questions[: max(1, round(len(questions) * fraction))])
    return [p for p in pairs if p["question_id"] not in held], [
        p for p in pairs if p["question_id"] in held
    ]


def warmup_steps(total_steps: int, ratio: float = 0.05) -> int:
    """A 5% warmup in whole steps, at least one."""
    return max(1, round(total_steps * ratio))


def example(row: dict) -> dict:
    return {
        "prompt": row["prompt"],
        "chosen": row["chosen"],
        "rejected": row["rejected"],
        "chat_template_kwargs": row.get("chat_template_kwargs", {}),
    }


def merge(base: str, out: Path, tok) -> None:
    """Merge the adapter into the base in bf16 on the CPU, never on top of 4-bit weights."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map={"": "cpu"})
    merged = PeftModel.from_pretrained(model, str(out / "adapter")).merge_and_unload()
    merged.save_pretrained(str(out / "merged"), safe_serialization=True)
    tok.save_pretrained(str(out / "merged"))
    print(f"merged model -> {out / 'merged'}")


def main(argv=None) -> int:
    args = _parse(argv)
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, 0)
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import DPOConfig, DPOTrainer

    tok = AutoTokenizer.from_pretrained(args.base)
    if args.merge_only:
        merge(args.base, args.out, tok)
        return 0
    if args.pairs is None:
        raise SystemExit("--pairs is needed unless --merge-only")
    rows = read_jsonl(args.pairs)

    def render(row: dict, side: str, generation: bool = False) -> str:
        msgs = row["prompt"] if generation else row["prompt"] + row[side]
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=generation,
            **row.get("chat_template_kwargs", {}),
        )

    first = rows[0]
    full, prompt_only = render(first, "chosen"), render(first, "chosen", generation=True)
    assert full.startswith(prompt_only), "the prompt rendering is not a prefix of the full one"
    if args.render:
        print(full)
        print(f"\n[chosen reply starts at character {len(prompt_only)}]")
        return 0

    def tokens(row: dict, side: str) -> int:
        return len(tok(render(row, side))["input_ids"])

    lengths = [max(tokens(r, "chosen"), tokens(r, "rejected")) for r in rows]
    keep = [r for r, n in zip(rows, lengths, strict=True) if n <= args.max_length]
    train_rows, eval_rows = split_by_question(keep, args.eval_fraction, args.seed)
    reply_tokens = {
        side: [len(tok(r[side][0]["content"])["input_ids"]) for r in keep]
        for side in ("chosen", "rejected")
    }
    lengths_sorted = sorted(lengths)
    stats = {
        "pairs": len(rows),
        "train": len(train_rows),
        "eval": len(eval_rows),
        "dropped_over_max_length": len(rows) - len(keep),
        "tokens_max": lengths_sorted[-1],
        "tokens_p95": lengths_sorted[int(0.95 * (len(lengths_sorted) - 1))],
        "tokens_median": lengths_sorted[len(lengths_sorted) // 2],
        "chosen_reply_tokens_mean": round(sum(reply_tokens["chosen"]) / len(keep), 1),
        "rejected_reply_tokens_mean": round(sum(reply_tokens["rejected"]) / len(keep), 1),
        "by_origin": {
            o: sum(r["origin"] == o for r in keep) for o in sorted({r["origin"] for r in keep})
        },
    }
    print(json.dumps(stats))
    if not train_rows:
        raise SystemExit("no training pairs left")

    quant = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        if args.qlora
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        quantization_config=quant,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    peft_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    steps_per_epoch = math.ceil(len(train_rows) / args.grad_accum)
    total_steps = math.ceil(steps_per_epoch * args.epochs)
    config = DPOConfig(
        output_dir=str(args.out / "trainer"),
        beta=args.beta,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps(total_steps),  # transformers 5 has no warmup_ratio
        logging_steps=2,
        eval_strategy="steps" if eval_rows else "no",
        eval_steps=max(1, steps_per_epoch // 2),
        bf16=True,
        gradient_checkpointing=True,
        max_length=args.max_length,
        precompute_ref_log_probs=True,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
        max_grad_norm=1.0,
    )
    trainer = DPOTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list([example(r) for r in train_rows]),
        eval_dataset=Dataset.from_list([example(r) for r in eval_rows]) if eval_rows else None,
        processing_class=tok,
        peft_config=peft_config,
    )
    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    print(f"trainable parameters: {trainable:,} of {total:,}")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    trainer.train()
    wall = time.time() - started
    peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
    reserved = torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0
    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out / "adapter"))
    record = {
        "base": args.base,
        "qlora": args.qlora,
        "beta": args.beta,
        "rank": args.rank,
        "alpha": args.alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "trainable_parameters": trainable,
        "data": stats,
        "wall_s": round(wall, 1),
        "peak_allocated_gb": round(peak / 1e9, 2),
        "peak_reserved_gb": round(reserved / 1e9, 2),
        "log_history": trainer.state.log_history,
    }
    (args.out / "training.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in record.items() if k != "log_history"}))

    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    merge(args.base, args.out, tok)
    return 0


if __name__ == "__main__":
    sys.exit(main())
