"""Chunk transforms: an ingest stage between chunking and embedding.

`ingest_documents` hands every new or changed document, with the chunks the chunker cut from
it, to the configured transform and indexes what comes back. A transform can rewrite what
the embedder sees (`Chunk.context`, a line written at ingest time that goes above the text
in both vectors and never into the text a citation quotes), add synthetic nodes beside the
leaves (a `Chunk.kind` other than "chunk", with the leaves it stands for in
`Chunk.children`), or supply the dense vectors itself when a method embeds the document as a
whole and pools per chunk. Nothing is registered by default; lab 60 adds the transforms. The
transform's name is one of the collection's build settings, so switching it rebuilds the
index the way a new chunk size does.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..errors import ConfigError

if TYPE_CHECKING:
    from ..config import Settings
    from ..corpus.load import Document
    from ..schemas import Chunk


class ChunkTransform:
    """Base class: both stages are no-ops. Override one or both.

    `name` is recorded with the collection, so it has to change whenever the output would (a
    new prompt, another summary model), or unchanged documents keep their old chunks on the
    next ingest. `calls` counts the model calls made so far; the ingest report copies it, so
    keep it current in a transform that calls a model."""

    name: str = "none"
    calls: int = 0

    def transform(self, doc: Document, chunks: list[Chunk]) -> list[Chunk]:
        """The chunks to index for `doc`: the chunker's as they are, rewritten, with extra
        nodes, or both. Every chunk keeps the document's source, path and doc_hash: that is
        what ties it to the document when the next ingest decides what changed."""
        return chunks

    def embed(
        self, doc: Document, chunks: list[Chunk], texts: list[str]
    ) -> list[list[float]] | None:
        """Dense vectors for `chunks`, one per chunk in order, or None to embed `texts` (what
        ingest sends the encoder for each chunk: heading path, context and text) the usual
        way. The sparse vectors always come from `texts`."""
        return None


class ScopedTransform(ChunkTransform):
    """`inner` on the documents `allows(source, path)` admits; the rest pass through as the
    chunker cut them. The scope is part of the name, so changing it rebuilds the index."""

    def __init__(
        self, inner: ChunkTransform, scope: str, allows: Callable[[str, str], bool]
    ) -> None:
        self.inner = inner
        self.name = f"{inner.name}@{scope}"
        self.allows = allows
        self.skipped = 0  # documents left untransformed

    @property
    def calls(self) -> int:  # type: ignore[override]
        return self.inner.calls

    def transform(self, doc: Document, chunks: list[Chunk]) -> list[Chunk]:
        if not self.allows(doc.source, doc.path):
            self.skipped += 1
            return chunks
        return self.inner.transform(doc, chunks)

    def embed(
        self, doc: Document, chunks: list[Chunk], texts: list[str]
    ) -> list[list[float]] | None:
        if not self.allows(doc.source, doc.path):
            return None
        return self.inner.embed(doc, chunks, texts)


TransformFactory = Callable[["Settings"], ChunkTransform]


def _contextual(settings: Settings) -> ChunkTransform:
    from .contextual import contextual_transform

    return contextual_transform(settings)


def _late(settings: Settings) -> ChunkTransform:
    from .late import late_chunking_transform

    return late_chunking_transform(settings)


def _raptor(settings: Settings) -> ChunkTransform:
    from .raptor import raptor_transform

    return raptor_transform(settings)


# Registry keyed by SLOP_CHUNK_TRANSFORM. A factory gets the settings, so a transform that
# calls a model builds it from them, and runs once per `slop ingest`. "none" is not an entry:
# it means no stage at all. The three entries are lab 60's: a context line per chunk from the
# chat model (store/contextual.py), vectors pooled from a whole-document embedding
# (store/late.py, needs the `st` embedding provider) and a summary tree per document
# (store/raptor.py). The modules import lazily, so the registry costs nothing to import.
CHUNK_TRANSFORMS: dict[str, TransformFactory] = {
    "contextual-v1": _contextual,
    "late-v1": _late,
    "raptor-v1": _raptor,
}


def chunk_transform(settings: Settings) -> ChunkTransform | None:
    """The transform SLOP_CHUNK_TRANSFORM selects, or None for "none"."""
    name = settings.chunk_transform
    if name == "none":
        return None
    factory = CHUNK_TRANSFORMS.get(name)
    if factory is None:
        known = ", ".join(sorted(CHUNK_TRANSFORMS)) or "nothing is registered yet"
        raise ConfigError(
            f"unknown chunk transform {name!r}",
            hint=f"SLOP_CHUNK_TRANSFORM is none or a name in CHUNK_TRANSFORMS "
            f"(store/transform.py): {known}",
        )
    transform = factory(settings)
    if not settings.transform_scope:
        return transform
    from ..evals.datasets import load_dataset

    dataset = load_dataset(settings.transform_scope)
    if dataset.retrieval is None:
        raise ConfigError(
            f"dataset {settings.transform_scope!r} has no retrieval scope",
            hint="SLOP_TRANSFORM_SCOPE names a dataset with a `retrieval:` block, or is empty",
        )
    return ScopedTransform(transform, dataset.name, dataset.retrieval.allows)
