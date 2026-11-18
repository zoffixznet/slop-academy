"""Lab 60: does nomic's checkpoint run on transformers 5? Outside the project's environment:

    uv run --isolated --no-project --with "sentence-transformers>=6" --with einops \
        python scripts/lab60_transformers5.py

Loads `nomic-ai/nomic-embed-text-v1.5` the way the `st` encoder does (its repository's model
code, half precision on a GPU) and embeds one sentence, then prints the versions and where it
failed, if it did.
"""

from __future__ import annotations

import traceback

import sentence_transformers
import torch
import transformers

CHECKPOINT = "nomic-ai/nomic-embed-text-v1.5"


def main() -> None:
    print(
        f"torch {torch.__version__}, transformers {transformers.__version__}, "
        f"sentence-transformers {sentence_transformers.__version__}"
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kwargs = {"model_kwargs": {"torch_dtype": torch.float16}} if device == "cuda" else {}
    stage = "load"
    try:
        model = sentence_transformers.SentenceTransformer(
            CHECKPOINT, device=device, trust_remote_code=True, **kwargs
        )
        print(f"loaded on {device}")
        stage = "encode"
        vector = model.encode("search_document: The second argument is the value returned.")
        print(f"encoded: {vector.shape[0]} dimensions")
    except Exception as exc:
        print(f"failed at {stage}: {type(exc).__name__}: {exc}")
        for frame in traceback.extract_tb(exc.__traceback__)[-3:]:
            where = f"{frame.filename.rsplit('/', 1)[-1]}:{frame.lineno} {frame.name}"
            print(f"  {where}: {frame.line}")


if __name__ == "__main__":
    main()
