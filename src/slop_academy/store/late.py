"""Late chunking (lab 60): embed the document, then pool each chunk from its token span.

A long-context embedder reads a whole document (or as much of it as its window holds) and
returns one vector per token; a chunk's vector is the mean of the tokens in its span, so a
pronoun or "the second argument" carries what the rest of the document said. The text that
gets stored and cited does not change. Nothing here needs the chat model.

The embedder runs in process (`SentenceTransformerEncoder`, the `st` entry of
`DENSE_PROVIDERS`, selected with SLOP_EMBED_PROVIDER=st and SLOP_EMBED_MODEL=<checkpoint>),
because Ollama's embedding endpoint returns one pooled vector per input and no token
vectors. The query side goes through the same checkpoint: the index records the encoder's
name, and the store refuses a search from any other embedder.
"""

from __future__ import annotations

import bisect
import time
from typing import TYPE_CHECKING, Any

import numpy as np

from ..errors import ConfigError
from ..logs import get_logger, log_event
from .embeddings import prefixes_for
from .spans import Spans
from .transform import ChunkTransform

if TYPE_CHECKING:
    from ..config import Settings
    from ..corpus.load import Document
    from ..schemas import Chunk

log = get_logger("ingest.late")

NAME = "late-v1"
MAX_SEQ_LENGTH = 8192
# Characters of the document before a window's first chunk, when the window does not start
# at the top of the document: left context for the first chunks of a later window.
LEAD_CHARS = 2_000
# Checkpoints whose model code lives in their repository rather than in transformers, and may
# therefore run it when they load (`trust_remote_code`). That is Python from the model hub
# executed with this process's rights, so it is on for the names read and listed here and off
# for every other value of SLOP_EMBED_MODEL.
REMOTE_CODE_CHECKPOINTS = frozenset(
    {"nomic-ai/nomic-embed-text-v1", "nomic-ai/nomic-embed-text-v1.5"}
)


class SentenceTransformerEncoder:
    """A sentence-transformers checkpoint in this process. `name` is `st:<checkpoint>`, so an
    index built with it never passes for one built with the Ollama tag of the same weights."""

    def __init__(
        self,
        model: str,
        device: str = "",
        max_seq_length: int = MAX_SEQ_LENGTH,
        batch_size: int = 16,
    ) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ConfigError(
                "the st embedding provider needs sentence-transformers",
                hint="run `uv sync --group latechunk`",
            ) from exc
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs: dict[str, Any] = {}
        if self.device.startswith("cuda"):
            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        try:
            self._model = SentenceTransformer(
                model,
                device=self.device,
                trust_remote_code=model in REMOTE_CODE_CHECKPOINTS,
                **kwargs,
            )
        except ValueError as exc:
            if "trust_remote_code" not in str(exc):
                raise
            raise ConfigError(
                f"{model} needs code from its repository to load",
                hint="read that code, then add the checkpoint to REMOTE_CODE_CHECKPOINTS in "
                "store/late.py: loading it runs that code on this computer",
            ) from exc
        self._model.max_seq_length = max_seq_length
        self.max_seq_length = max_seq_length
        self.model = model
        self.name = f"st:{model}"
        self.batch_size = batch_size
        self.doc_prefix, self.query_prefix = prefixes_for(model)
        log_event(log, "embed.loaded", model=model, device=self.device, max_tokens=max_seq_length)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self._model.encode(
            [self.doc_prefix + t for t in texts],
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self._model.encode(
            self.query_prefix + text, normalize_embeddings=True, convert_to_numpy=True
        )
        return vec.tolist()

    def offsets(self, text: str) -> list[tuple[int, int]]:
        """Character offsets of every token of `text`, untruncated and without the special
        tokens: what a window is sized with."""
        encoded = self._model.tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        return [tuple(o) for o in encoded["offset_mapping"]]

    def token_embeddings(self, text: str) -> tuple[list[tuple[int, int]], np.ndarray]:
        """One vector per token of `text` (truncated at the window), with each token's
        character offsets; special tokens have offsets (0, 0) and are never pooled."""
        encoded = self._model.tokenizer(
            text, return_offsets_mapping=True, truncation=True, max_length=self.max_seq_length
        )
        vectors = self._model.encode(text, output_value="token_embeddings", convert_to_tensor=True)
        offsets = [tuple(o) for o in encoded["offset_mapping"]]
        if len(offsets) != vectors.shape[0]:
            raise RuntimeError(
                f"{self.model} returned {vectors.shape[0]} token vectors for {len(offsets)} tokens"
            )
        return offsets, vectors.float().cpu().numpy()


# One loaded checkpoint per process: the provider's encoder and the transform share it.
_encoders: dict[tuple[str, str, int], SentenceTransformerEncoder] = {}


def shared_encoder(settings: Settings) -> SentenceTransformerEncoder:
    key = (settings.embed_model, settings.embed_device, MAX_SEQ_LENGTH)
    if key not in _encoders:
        _encoders[key] = SentenceTransformerEncoder(settings.embed_model, settings.embed_device)
    return _encoders[key]


def pool(
    vectors: np.ndarray, offsets: list[tuple[int, int]], start: int, end: int
) -> list[float] | None:
    """The unit-length mean of the token vectors (one row per token) whose span overlaps
    [start, end), or None when no token does."""
    rows = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]
    if not rows:
        return None
    mean = vectors[rows].astype(np.float64).mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm == 0.0:
        return None
    return (mean / norm).tolist()


def windows(
    spans: list[tuple[int, int] | None],
    offsets: list[tuple[int, int]],
    max_tokens: int,
    lead_chars: int = LEAD_CHARS,
) -> list[tuple[int, int, list[int]]]:
    """Group the chunks (by index into `spans`, in document order) into `(start, end,
    indexes)` character windows of at most `max_tokens` tokens of the document. A window runs
    from `lead_chars` before its first chunk (never before the previous window's last chunk
    ends, unless the first chunk starts earlier: overlapping chunks keep their head) to the
    end of its last chunk. A chunk alone too long for a window is kept on its own and
    truncated by the encoder."""
    starts = [a for a, _ in offsets]
    ends = [b for _, b in offsets]

    def tokens_between(char_start: int, char_end: int) -> int:
        return bisect.bisect_left(starts, char_end) - bisect.bisect_right(ends, char_start)

    order = sorted((i for i, s in enumerate(spans) if s is not None), key=lambda i: spans[i])
    out: list[tuple[int, int, list[int]]] = []
    floor = 0  # the earliest character the next window may start at
    i = 0
    while i < len(order):
        first = spans[order[i]]
        assert first is not None
        window_start = min(first[0], max(floor, first[0] - lead_chars))
        window_end = first[1]
        members = [order[i]]
        i += 1
        while i < len(order):
            span = spans[order[i]]
            assert span is not None
            if tokens_between(window_start, max(window_end, span[1])) > max_tokens:
                break
            window_end = max(window_end, span[1])
            members.append(order[i])
            i += 1
        out.append((window_start, window_end, members))
        floor = window_end
    return out


class LateChunkingTransform(ChunkTransform):
    name = NAME

    def __init__(self, encoder: SentenceTransformerEncoder, lead_chars: int = LEAD_CHARS) -> None:
        self.encoder = encoder
        self.lead_chars = lead_chars
        # The window keeps room for the two special tokens and the document prefix.
        self.max_tokens = encoder.max_seq_length - 2 - len(encoder.offsets(encoder.doc_prefix))
        self.calls = 0  # forward passes
        self.fallbacks = 0  # chunks embedded on their own because their span was not found
        self.truncated = 0  # chunks whose span ran past the window and were pooled in part

    def embed(self, doc: Document, chunks: list[Chunk], texts: list[str]) -> list[list[float]]:
        began = time.perf_counter()
        spans = Spans(doc)
        found = [spans.find(c) if c.kind == "chunk" else None for c in chunks]
        vectors: list[list[float] | None] = [None] * len(chunks)
        offsets = self.encoder.offsets(doc.text)
        grouped = windows(found, offsets, self.max_tokens, self.lead_chars)
        prefix = self.encoder.doc_prefix
        truncated = 0
        for start, end, members in grouped:
            token_offsets, token_vectors = self.encoder.token_embeddings(
                prefix + doc.text[start:end]
            )
            self.calls += 1
            covered = max((b for _, b in token_offsets), default=0)
            for i in members:
                span = found[i]
                assert span is not None
                a, b = span[0] - start + len(prefix), span[1] - start + len(prefix)
                if b > covered:
                    truncated += 1
                vectors[i] = pool(token_vectors, token_offsets, a, b)
        missing = [i for i, v in enumerate(vectors) if v is None]
        if missing:
            fresh = self.encoder.embed_documents([texts[i] for i in missing])
            for i, vec in zip(missing, fresh, strict=True):
                vectors[i] = vec
            self.calls += 1
        self.fallbacks += len(missing)
        self.truncated += truncated
        log_event(
            log,
            "late.document",
            source=doc.source,
            path=doc.path,
            tokens=len(offsets),
            chunks=len(chunks),
            windows=len(grouped),
            fallbacks=len(missing),
            truncated=truncated,
            seconds=round(time.perf_counter() - began, 3),
        )
        return [v for v in vectors if v is not None]


def late_chunking_transform(settings: Settings) -> LateChunkingTransform:
    """The registry's factory. The transform pools from the same checkpoint the `st` provider
    searches with, so it refuses any other provider rather than mixing two runtimes."""
    if settings.embed_provider != "st":
        raise ConfigError(
            "the late-v1 chunk transform needs the in-process embedder",
            hint="set SLOP_EMBED_PROVIDER=st and SLOP_EMBED_MODEL to the checkpoint "
            "(for example nomic-ai/nomic-embed-text-v1.5)",
        )
    return LateChunkingTransform(shared_encoder(settings))
