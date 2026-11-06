"""Dense and sparse encoders behind small protocols, so tests can swap in fakes."""

from __future__ import annotations

import hashlib
import math
import os
import re
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from ..config import cpu_base
from ..errors import ConfigError
from ..logs import get_logger, log_event
from ..ollama_api import OllamaClient

if TYPE_CHECKING:
    from ..config import Settings

log = get_logger("embed")

# Task prefixes per embedding model family, (document prefix, query prefix). Getting these
# wrong does not fail loudly, it just quietly lowers retrieval quality.
QUERY_INSTRUCTION = (
    "Given a question about building LLM applications, retrieve documentation passages "
    "that answer it"
)
PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "qwen3-embedding": ("", f"Instruct: {QUERY_INSTRUCTION}\nQuery: "),
    "embeddinggemma": ("title: none | text: ", "task: search result | query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
}


def prefixes_for(model: str) -> tuple[str, str]:
    """Match on the family name anywhere in the tag, so derived tags such as
    `slop-nomic-embed-text` or `nomic-embed-text-cpu:latest` get the base model's prefixes."""
    name = model.split(":")[0]
    for family, prefixes in PREFIXES.items():
        if family in name:
            return prefixes
    return ("", "")


class DenseEncoder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


@dataclass
class SparseVec:
    indices: list[int]
    values: list[float]


class SparseEncoder(Protocol):
    name: str

    def encode_documents(self, texts: list[str]) -> list[SparseVec]: ...
    def encode_query(self, text: str) -> SparseVec: ...


class OllamaEncoder:
    def __init__(
        self, client: OllamaClient, model: str, batch_size: int = 32, keep_alive: str | None = None
    ) -> None:
        self.client = client
        self.model = model
        self.keep_alive = keep_alive
        self.name = f"ollama:{cpu_base(model)}"
        self.batch_size = batch_size
        self.doc_prefix, self.query_prefix = prefixes_for(model)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self.doc_prefix + t for t in texts[i : i + self.batch_size]]
            out.extend(self.client.embed(self.model, batch, keep_alive=self.keep_alive))
        log_event(log, "embed.documents", model=self.model, count=len(texts))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self.client.embed(
            self.model, [self.query_prefix + text], keep_alive=self.keep_alive
        )[0]


def default_model_cache() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "fastembed"


class FastEmbedBM25:
    """BM25 term weights from fastembed; Qdrant applies IDF at query time (Modifier.IDF)."""

    name = "fastembed:Qdrant/bm25"

    def __init__(self, cache_dir: Path | None = None) -> None:
        from fastembed import SparseTextEmbedding

        # fastembed defaults to a cache under the system temp dir, which is cleared on reboot
        # and then downloaded again. Keep it in the user's cache dir unless overridden.
        cache = os.environ.get("FASTEMBED_CACHE_PATH") or str(cache_dir or default_model_cache())
        try:
            self._model = SparseTextEmbedding("Qdrant/bm25", cache_dir=cache)
        except ValueError as exc:
            raise ConfigError(
                "could not load the Qdrant/bm25 sparse model (it downloads once from Hugging Face)",
                hint="connect to the network once, or set FASTEMBED_CACHE_PATH to a copy",
            ) from exc

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        return [SparseVec(e.indices.tolist(), e.values.tolist()) for e in self._model.embed(texts)]

    def encode_query(self, text: str) -> SparseVec:
        e = next(iter(self._model.query_embed(text)))
        return SparseVec(e.indices.tolist(), e.values.tolist())


_TOKEN = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
        "do",
        "does",
        "can",
    ]
)


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


class HashingBM25:
    """Dependency-free BM25-style sparse encoder (no stemming). Used in tests."""

    name = "hashing-bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75, avg_len: float = 150.0) -> None:
        self.k1, self.b, self.avg_len = k1, b, avg_len

    def _index(self, token: str) -> int:
        return zlib.crc32(token.encode()) & 0x7FFFFFFF

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        vecs = []
        for text in texts:
            toks = _tokens(text)
            tf: dict[int, int] = {}
            for t in toks:
                tf[self._index(t)] = tf.get(self._index(t), 0) + 1
            norm = self.k1 * (1 - self.b + self.b * len(toks) / self.avg_len)
            idx = sorted(tf)
            vecs.append(SparseVec(idx, [tf[i] * (self.k1 + 1) / (tf[i] + norm) for i in idx]))
        return vecs

    def encode_query(self, text: str) -> SparseVec:
        idx = sorted({self._index(t) for t in _tokens(text)})
        return SparseVec(idx, [1.0] * len(idx))


class HashEmbedder:
    """Deterministic fake dense encoder: hashed bag of words, L2-normalised. Tests only."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.name = f"hash:{dim}"

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for t in _tokens(text):
            h = int(hashlib.md5(t.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) % 2 else -1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


# Where dense vectors come from, keyed by SLOP_EMBED_PROVIDER. Each factory builds an encoder
# for SLOP_EMBED_MODEL from the settings. An encoder's `name` is what the index records and
# checks every search against, so a provider names its encoders `<provider>:<model>` (Ollama's
# are `ollama:<tag>`) and two providers can never pass for each other. Only Ollama ships;
# another provider (an in-process sentence-transformers model, a local embeddings server) is
# one more entry here.
DenseFactory = Callable[["Settings"], DenseEncoder]


def _ollama_encoder(settings: Settings) -> DenseEncoder:
    client = OllamaClient(settings.ollama_base_url, timeout=settings.embed_timeout_s)
    return OllamaEncoder(
        client, settings.ollama_tag(settings.embed_model), keep_alive=settings.ollama_keep_alive
    )


def _st_encoder(settings: Settings) -> DenseEncoder:
    """A sentence-transformers checkpoint in this process (store/late.py, lab 60): the one
    provider that returns token vectors, which late chunking pools per chunk."""
    from .late import shared_encoder

    return shared_encoder(settings)


DENSE_PROVIDERS: dict[str, DenseFactory] = {"ollama": _ollama_encoder, "st": _st_encoder}


def dense_encoder(settings: Settings) -> DenseEncoder:
    """The dense encoder SLOP_EMBED_PROVIDER and SLOP_EMBED_MODEL select."""
    factory = DENSE_PROVIDERS.get(settings.embed_provider)
    if factory is None:
        raise ConfigError(
            f"unknown embedding provider {settings.embed_provider!r}",
            hint=f"SLOP_EMBED_PROVIDER is one of: {', '.join(sorted(DENSE_PROVIDERS))}",
        )
    return factory(settings)


def encoder_name(settings: Settings) -> str:
    """The name the configured encoder records in the index, without building it (which can
    mean loading a model). Matches `DenseEncoder.name` for providers that follow the
    `<provider>:<model>` convention above. For Ollama that is the tag the runtime sends, so
    CPU mode compares like with like."""
    if settings.embed_provider == "ollama":
        return f"ollama:{cpu_base(settings.ollama_tag(settings.embed_model))}"
    return f"{settings.embed_provider}:{settings.embed_model}"
