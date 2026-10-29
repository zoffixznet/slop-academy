"""LoRA fine-tune a small chat model on the grader's prompt-completion rows (lab 46).

Runs in the lab's own environment (docs/labs/requirements/46-fine-tune-the-grader.txt), not
the app's: it reads the JSONL from scripts/lab46_export.py and needs nothing else from the
repository.

    python scripts/lab46_train.py --base Qwen/Qwen3-1.7B --data data/lab46/grades.jsonl \\
        --heldout data/lab46/heldout.txt --out data/lab46/run-1.7b --qlora
    python scripts/lab46_train.py --base Qwen/Qwen3-0.6B --out data/lab46/run-0.6b

Steps: cap the process at a share of the card, render and count every example, train the
adapter with completion-only loss (TRL's default for prompt-completion data) and the held-out
rows as the eval set, save the adapter, generate a few held-out grades with it, then merge it
into the base in bf16 on the CPU and save the merged model in safetensors with the tokenizer.
`training.json` in the output directory records the configuration, the loss curve, the wall
time and the peak memory.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path


def _parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--base", default="Qwen/Qwen3-1.7B")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--heldout", type=Path, default=None, help="ids file; default: the rows' heldout flag"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--qlora", action="store_true", help="load the base in 4-bit NF4")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-length", type=int, default=4096)
    p.add_argument(
        "--vram-fraction", type=float, default=0.41, help="share of the card this process may use"
    )
    p.add_argument("--evals-per-epoch", type=int, default=2)
    p.add_argument(
        "--generate", type=int, default=3, help="held-out grades to generate with the adapter"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--render", action="store_true", help="print the first rendered example and stop"
    )
    p.add_argument(
        "--merge-only", action="store_true", help="only merge the saved adapter (no GPU)"
    )
    return p.parse_args(argv)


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


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_ids(path: Path) -> set[str]:
    return {
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    }


def example(row: dict) -> dict:
    return {
        "prompt": row["prompt"],
        "completion": row["completion"],
        "chat_template_kwargs": row.get("chat_template_kwargs", {}),
    }


def warmup_steps(examples: int, grad_accum: int, epochs: int, ratio: float = 0.03) -> int:
    """Warmup as a whole number of optimizer steps: newer transformers dropped `warmup_ratio`
    and read a fractional `warmup_steps` as a ratio, older ones only take whole steps."""
    total = math.ceil(examples / grad_accum) * epochs
    return max(1, math.ceil(total * ratio))


def main(argv=None) -> int:
    args = _parse(argv)
    import torch

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, 0)
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    if args.merge_only:
        merge(args.base, args.out, AutoTokenizer.from_pretrained(args.base))
        return 0
    rows = read_jsonl(args.data)
    heldout = (
        read_ids(args.heldout) if args.heldout else {r["question_id"] for r in rows if r["heldout"]}
    )
    train_rows = [r for r in rows if r["question_id"] not in heldout]
    eval_rows = [r for r in rows if r["question_id"] in heldout]
    tok = AutoTokenizer.from_pretrained(args.base)

    def render(row: dict, generation: bool = False) -> str:
        msgs = row["prompt"] if generation else row["prompt"] + row["completion"]
        return tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=generation,
            **row.get("chat_template_kwargs", {}),
        )

    first = train_rows[0]
    full, prompt_only = render(first), render(first, generation=True)
    assert full.startswith(prompt_only), "the prompt rendering is not a prefix of the full one"
    if args.render:
        print(full)
        print(f"\n[completion starts at character {len(prompt_only)}]")
        return 0
    lengths = [len(tok(render(r))["input_ids"]) for r in rows]
    completion_lengths = [len(tok(r["completion"][0]["content"])["input_ids"]) for r in rows]
    too_long = [r for r, n in zip(rows, lengths, strict=True) if n > args.max_length]
    train_rows = [r for r in train_rows if r not in too_long]
    eval_rows = [r for r in eval_rows if r not in too_long]
    lengths_sorted = sorted(lengths)
    stats = {
        "examples": len(rows),
        "train": len(train_rows),
        "eval": len(eval_rows),
        "dropped_over_max_length": len(too_long),
        "tokens_max": lengths_sorted[-1],
        "tokens_p95": lengths_sorted[int(0.95 * (len(lengths_sorted) - 1))],
        "tokens_median": lengths_sorted[len(lengths_sorted) // 2],
        "completion_tokens_mean": sum(completion_lengths) / len(completion_lengths),
    }
    print(json.dumps(stats))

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
    eval_steps = max(1, steps_per_epoch // max(1, args.evals_per_epoch))
    config = SFTConfig(
        output_dir=str(args.out / "trainer"),
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps(len(train_rows), args.grad_accum, args.epochs),
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=eval_steps,
        bf16=True,
        gradient_checkpointing=True,
        max_length=args.max_length,
        completion_only_loss=True,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=0,
        max_grad_norm=1.0,
    )
    trainer = SFTTrainer(
        model=model,
        args=config,
        train_dataset=Dataset.from_list([example(r) for r in train_rows]),
        eval_dataset=Dataset.from_list([example(r) for r in eval_rows]),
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

    if args.generate:
        picked, seen = [], set()
        for r in eval_rows:
            if r["rung"] not in seen:
                picked.append(r)
                seen.add(r["rung"])
            if len(picked) >= args.generate:
                break
        trainer.model.eval()
        with (args.out / "samples.jsonl").open("w", encoding="utf-8") as fh:
            for r in picked:
                ids = tok(render(r, generation=True), return_tensors="pt").to(trainer.model.device)
                with torch.no_grad():
                    out = trainer.model.generate(
                        **ids, max_new_tokens=700, do_sample=False, pad_token_id=tok.pad_token_id
                    )
                text = tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
                fh.write(
                    json.dumps(
                        {
                            "question_id": r["question_id"],
                            "rung": r["rung"],
                            "teacher": r["completion"][0]["content"],
                            "student": text,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(f"{len(picked)} held-out generations -> {args.out / 'samples.jsonl'}")

    del trainer, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    merge(args.base, args.out, tok)
    return 0


if __name__ == "__main__":
    sys.exit(main())
