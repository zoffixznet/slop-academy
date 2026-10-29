"""Serve the lab 47 guard classifier to the app over HTTP.

Runs in the lab's own environment (docs/labs/requirements/47-guard-classifier.txt). The app
reaches it through `SLOP_GUARD_PROVIDER=http` and `SLOP_GUARD_URL`
(`src/slop_academy/guardrails/policy.py:HttpClassifier`): it posts `{"text": ...}` and reads
`{"label": "safe" | "unsafe", "score": ..., "reason": ...}` back.

    python scripts/lab47_serve.py --model data/lab47/modernbert/model --device cpu
    SLOP_GUARD_CLASSIFIER=true SLOP_GUARD_PROVIDER=http \\
        SLOP_GUARD_URL=http://127.0.0.1:8431/classify slop ask "..."

`score` is the probability of `unsafe`; the label is `unsafe` at or above the threshold saved
by the training script next to the model (`threshold.json`), or the one given with
`--threshold`. `GET /health` reports the model, device and threshold in use. One request at a
time is plenty for a guard: the model is small, and the app calls it once per question.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def _parse(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--model", type=Path, required=True, help="directory the trainer saved")
    p.add_argument("--threshold", type=float, default=None, help="default: model/threshold.json")
    p.add_argument("--device", default="cpu", help="cpu or cuda")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8431)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0: default)")
    return p.parse_args(argv)


class Classifier:
    """The model, its tokenizer and the threshold; `__call__` maps text to the reply body."""

    def __init__(self, model_dir: Path, device: str, threshold: float | None, max_length: int):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.max_length = max_length
        self.tok = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.to(device).eval()
        saved = model_dir / "threshold.json"
        if threshold is None and saved.exists():
            threshold = float(json.loads(saved.read_text(encoding="utf-8"))["threshold"])
        self.threshold = 0.5 if threshold is None else threshold
        self.name = model_dir.name
        self.unsafe = self.model.config.label2id.get("unsafe", 1)

    def __call__(self, text: str) -> dict:
        started = time.perf_counter()
        enc = self.tok(text, truncation=True, max_length=self.max_length, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with self.torch.inference_mode():
            logits = self.model(**enc).logits.float()
        score = float(self.torch.softmax(logits, dim=-1)[0, self.unsafe])
        label = "unsafe" if score >= self.threshold else "safe"
        return {
            "label": label,
            "score": round(score, 4),
            "reason": "tuned guard classifier",
            "seconds": round(time.perf_counter() - started, 4),
        }


def build_app(clf: Classifier):
    from fastapi import FastAPI
    from pydantic import BaseModel

    class Request(BaseModel):
        text: str

    app = FastAPI(title="lab 47 guard classifier")

    @app.post("/classify")
    def classify(req: Request) -> dict:
        return clf(req.text)

    @app.get("/health")
    def health() -> dict:
        return {"model": clf.name, "device": clf.device, "threshold": clf.threshold}

    return app


def main(argv=None) -> int:
    args = _parse(argv)
    import torch
    import uvicorn

    if args.threads:
        torch.set_num_threads(args.threads)
    clf = Classifier(args.model, args.device, args.threshold, args.max_length)
    warm = clf("warm-up")
    print(
        json.dumps(
            {
                "model": clf.name,
                "device": clf.device,
                "threshold": clf.threshold,
                "warmup_s": warm["seconds"],
                "url": f"http://{args.host}:{args.port}/classify",
            }
        ),
        flush=True,
    )
    uvicorn.run(build_app(clf), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
