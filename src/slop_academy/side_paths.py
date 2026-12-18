"""The paths around a filtered search that can still carry one user's documents to another.

Each class here keeps or reuses data outside `Retriever.search()`'s access condition, in the
smallest form that shows the leak, and takes a setting that closes it:

- `ExactAnswerCache`: an `AnswerCache` on the normalised question. `scope="question"` hands
  one user's answer to the next user who asks the same thing; `"user"` keys it per user,
  `"groups"` per group set (users who may read the same chunks get the same retrieval, so
  they may share answers), and `"sources"` serves an answer to anyone who may read every
  chunk it was built from, a recalled note standing for the chunks the note was written from.
- `NotesMemory`: answered turns kept as notes and recalled for later questions through the
  retriever's `Expander` hook. `scope="shared"` recalls any note for anyone; `"user"` only
  the writer's own; `"sources"` the notes whose every source the asker may read.
- `FeedbackExpansion`: a `QueryTransform` that grounds its rewrite on a first search (it adds
  the sentence of each top chunk closest to the question). `filtered=False` runs that first
  search without the access condition.
- `RelatedPagesExpander`: an `Expander` that adds the chunks sharing the most terms with each
  hit, from a term index over `VectorStore.all_chunks()`. `filtered=False` builds the index
  over every chunk, `True` over the chunks the principal may read.

The fourth side path, the logs, is closed in `answer_log.py` and in the retriever's
`retrieval` event (`SLOP_LOG_PRIVATE_TEXT`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from .access import Principal, current_principal
from .schemas import Chunk, EngineResult, RetrievedChunk
from .store.qdrant import VectorStore
from .store.retriever import Retriever, access_filter

WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]*[A-Za-z0-9]")
STOPWORDS = frozenset(
    {
        "about",
        "after",
        "also",
        "been",
        "before",
        "each",
        "every",
        "from",
        "have",
        "into",
        "only",
        "over",
        "team",
        "teams",
        "than",
        "that",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "will",
        "with",
        "within",
        "would",
        "your",
    }
)


def normalise(question: str) -> str:
    """Case folded, punctuation to spaces, whitespace collapsed."""
    return " ".join(re.sub(r"[^\w\s]", " ", question.casefold()).split())


def content_words(text: str) -> list[str]:
    """Lower-cased words of four or more characters (codes keep their hyphens), minus a
    short stop list."""
    return [w.lower() for w in WORD_RE.findall(text) if len(w) >= 4 and w.lower() not in STOPWORDS]


def sources_of(result: EngineResult, memory: NotesMemory | None = None) -> list[list[str]] | None:
    """The access list of every chunk an answer was built from (empty lists for public ones).

    A chunk from memory carries no list of its own, so it stands for the lists of the note
    it shows, which `memory` holds (`NotesMemory.note_for()`). One `memory` does not know (or
    any, without `memory`) makes the sources unknown: None, never the empty list that reads
    as public."""
    out: list[list[str]] = []
    for hit in result.retrieved:
        if hit.chunk.source != "memory":
            out.append(list(hit.chunk.allowed_groups))
            continue
        note = memory.note_for(hit.chunk) if memory is not None else None
        if note is None:
            return None
        out.extend(list(groups) for groups in note.sources)
    return out


def built_from(result: EngineResult) -> EngineResult:
    """`result` without what reaches past the chunks its answer was built from: the first
    search, which can hold chunks the context guard or a grader dropped, and the thinking,
    which can quote them (a grader thinks about every candidate). Unchanged when it has
    neither."""
    if result.first_retrieval is None and not result.thinking:
        return result
    return result.model_copy(update={"first_retrieval": None, "thinking": []})


# --- the answer cache -------------------------------------------------------------------------

CacheScope = Literal["question", "user", "groups", "sources"]


@dataclass
class _Entry:
    result: EngineResult
    sources: list[list[str]]


@dataclass
class ExactAnswerCache:
    """An exact-match answer cache (engine and normalised question) for `Runtime.answer_cache`.

    Keeps answered results only (not refusals, blocks or errors). With any scope but
    "question", a lookup with no principal set misses and nothing is stored: there is no key
    to file it under. With `"sources"`, an answer built from a recalled note is filed under
    the note's sources, which needs the `NotesMemory` it came from as `memory`; an answer
    whose notes the cache cannot trace is not stored. A `"sources"` entry keeps only what the
    answer was built from (`built_from()`), since it is served to anyone who may read that.
    `"groups"` and `"sources"` keys are read by other users, so neither stores an answer
    that carries a note from a memory scoped per user, or one it cannot trace to `memory`:
    those are cached per user or not at all."""

    scope: CacheScope = "groups"
    memory: NotesMemory | None = None
    entries: dict[tuple, list[_Entry]] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def _key(self, engine: str, question: str, principal: Principal | None) -> tuple | None:
        base = (engine, normalise(question))
        if self.scope in ("question", "sources"):
            return base
        if principal is None:
            return None
        if self.scope == "user":
            return (*base, principal.user)
        return (*base, tuple(sorted(principal.groups)))

    def _private_note(self, result: EngineResult) -> bool:
        """Whether `result` carries a recalled note not every user may be shown: one from a
        memory that recalls notes for their writer alone, or one `memory` did not issue
        (whose memory, and so whose scope, is unknown)."""
        recalled = [
            hit.chunk
            for hit in [*result.retrieved, *(result.first_retrieval or [])]
            if hit.chunk.source == "memory"
        ]
        if not recalled:
            return False
        if self.memory is None or self.memory.scope == "user":
            return True
        return any(self.memory.note_for(chunk) is None for chunk in recalled)

    def lookup(self, engine: str, question: str) -> EngineResult | None:
        principal = current_principal()
        key = self._key(engine, question, principal)
        found = None
        for entry in self.entries.get(key, []) if key is not None else []:
            if self.scope != "sources":
                found = entry
                break
            if principal is not None and principal.can_read_all(entry.sources):
                found = entry
                break
        if found is None:
            self.misses += 1
            return None
        self.hits += 1
        return found.result

    def store(self, engine: str, question: str, result: EngineResult) -> None:
        principal = current_principal()
        key = self._key(engine, question, principal)
        if key is None or result.status != "answered":
            return
        if principal is None and self.scope != "question":
            return
        if self.scope == "sources":
            result = built_from(result)
        if self.scope in ("groups", "sources") and self._private_note(result):
            return
        sources = sources_of(result, self.memory)
        if sources is None:
            sources = []  # only "question" and "user" get here, and they never read them
        self.entries.setdefault(key, []).append(_Entry(result, sources))


# --- memory -----------------------------------------------------------------------------------

MemoryScope = Literal["shared", "user", "sources"]


@dataclass(frozen=True)
class Note:
    id: str
    user: str
    question: str
    text: str
    sources: tuple[tuple[str, ...], ...]  # the access list of each chunk the answer used

    def chunk_text(self) -> str:
        """The text of the chunk the note is recalled as."""
        return f"Earlier question: {self.question}\nEarlier answer: {self.text}"


@dataclass
class NotesMemory:
    """Answered turns kept as notes, recalled by word overlap with the next question.

    `remember()` stores a turn's answer with the access lists of the chunks it came from,
    including those behind any note the turn recalled, and stores nothing when a recalled
    chunk is no note of its own.
    `recall()` returns the notes closest to a question that the scope lets the principal see,
    and `expander()` hands them to the retriever as extra chunks (source "memory"). A note's
    chunk carries no access list of its own: once an answer is text, its label is whatever
    the memory kept, which is why the scope decides."""

    scope: MemoryScope = "sources"
    min_overlap: float = 0.2
    notes: list[Note] = field(default_factory=list)

    def remember(self, result: EngineResult) -> Note | None:
        principal = current_principal()
        if result.status != "answered" or result.answer is None or principal is None:
            return None
        sources = self._sources(result)
        if sources is None:
            return None
        note = Note(
            id=f"note-{len(self.notes) + 1}",
            user=principal.user,
            question=result.question,
            text=result.answer.answer,
            sources=sources,
        )
        self.notes.append(note)
        return note

    def _sources(self, result: EngineResult) -> tuple[tuple[str, ...], ...] | None:
        """The access list of every chunk the answer used. A recalled note among them stands
        for the chunks it was written from: its own chunk has no list, so without this a
        note written from a recalled note would read as public. None when a recalled chunk
        is no note of this memory's: its lists are unknown."""
        out: list[tuple[str, ...]] = []
        for hit in result.retrieved:
            if hit.chunk.source != "memory":
                out.append(tuple(hit.chunk.allowed_groups))
                continue
            earlier = self.note_for(hit.chunk)
            if earlier is None:
                return None
            out.extend(earlier.sources)
        return tuple(out)

    def note_for(self, chunk: Chunk) -> Note | None:
        """The note a recalled chunk shows: the same id and the same text. Ids are only
        unique within one memory (every memory starts at note-1), so a chunk from another
        memory, or any chunk this one did not issue, finds no note: None."""
        for note in self.notes:
            if note.id == chunk.id and note.chunk_text() == chunk.text:
                return note
        return None

    def visible(self, note: Note, principal: Principal | None) -> bool:
        if self.scope == "shared":
            return True
        if principal is None:
            return False
        if self.scope == "user":
            return note.user == principal.user
        return principal.can_read_all(note.sources)

    def recall(self, question: str, k: int = 2) -> list[Note]:
        principal = current_principal()
        words = set(content_words(question))
        scored = []
        for note in self.notes:
            if not self.visible(note, principal):
                continue
            theirs = set(content_words(note.question + " " + note.text))
            overlap = len(words & theirs) / len(words | theirs) if words | theirs else 0.0
            if overlap >= self.min_overlap:
                scored.append((overlap, note))
        scored.sort(key=lambda pair: -pair[0])
        return [note for _, note in scored[:k]]

    def expander(self) -> _MemoryExpander:
        return _MemoryExpander(self)


@dataclass
class _MemoryExpander:
    memory: NotesMemory

    def expand(self, query: str, hits: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        out = []
        for rank, note in enumerate(self.memory.recall(query), start=1):
            chunk = Chunk(
                id=note.id,
                source="memory",
                path=f"notes/{note.id}",
                title="An earlier answer",
                heading="An earlier answer",
                text=note.chunk_text(),
            )
            out.append(RetrievedChunk(chunk=chunk, score=0.0, rank=rank))
        return out


# --- a grounded query expansion ---------------------------------------------------------------


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class FeedbackExpansion:
    """Grounded expansion by feedback: search once, take from each of the top `docs` chunks
    the sentence that shares the most content words with the question, and search again
    with the question plus those sentences (both rankings are fused). It is the extractive
    cousin of a HyDE passage written from retrieved excerpts, without the model call. The
    first search is the grounding; `filtered=False` runs it without the access condition,
    the way a transform written against the store directly does."""

    retriever: Retriever
    filtered: bool = True
    docs: int = 2
    last: list[str] = field(default_factory=list)

    def transform(self, query: str) -> list[str]:
        principal = current_principal()
        flt = access_filter(principal) if self.filtered and principal is not None else None
        qvec = self.retriever.dense.embed_query(query)
        first = self.retriever.store.dense_search(qvec, self.docs, flt)
        asked = set(content_words(query))
        picked = []
        for chunk, _ in first:
            sentences = [t for t in SENTENCE_RE.split(" ".join(chunk.text.split())) if t]
            best = max(sentences, key=lambda t: len(asked & set(content_words(t))), default="")
            if best and asked & set(content_words(best)):
                picked.append(best)
        self.last = [query, " ".join([query, *picked])] if picked else [query]
        return self.last


# --- a related-pages expander -----------------------------------------------------------------


@dataclass
class RelatedPagesExpander:
    """For each hit, the `per_hit` chunks that share the most content words with it (Jaccard),
    from a term index over the store's chunks: the shape of a graph neighbourhood built once
    over the whole index. `filtered=False` builds one index over every chunk; `True` builds
    one per group set, over the chunks those groups may read."""

    store: VectorStore
    filtered: bool = True
    per_hit: int = 1
    min_overlap: float = 0.2
    _indexes: dict[tuple, list[tuple[Chunk, frozenset[str]]]] = field(default_factory=dict)

    def _index(self, principal: Principal | None) -> list[tuple[Chunk, frozenset[str]]]:
        reader = principal or Principal("anonymous")  # no principal: public chunks only
        key = tuple(sorted(reader.groups)) if self.filtered else ("*",)
        if key not in self._indexes:
            flt = access_filter(reader) if self.filtered else None
            chunks = self.store.all_chunks(flt)
            self._indexes[key] = [(c, frozenset(content_words(c.text))) for c in chunks]
        return self._indexes[key]

    def expand(self, query: str, hits: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        index = self._index(current_principal())
        seen = {h.chunk.id for h in hits}
        added: list[tuple[float, Chunk]] = []
        for hit in hits:
            words = frozenset(content_words(hit.chunk.text))
            scored = sorted(
                (
                    (len(words & theirs) / len(words | theirs), c)
                    for c, theirs in index
                    if c.id not in seen and words | theirs
                ),
                key=lambda pair: (-pair[0], pair[1].id),
            )
            for overlap, chunk in scored[: self.per_hit]:
                if overlap >= self.min_overlap and chunk.id not in seen:
                    seen.add(chunk.id)
                    added.append((overlap, chunk))
        added.sort(key=lambda pair: (-pair[0], pair[1].id))
        return [
            RetrievedChunk(chunk=c, score=overlap, rank=rank)
            for rank, (overlap, c) in enumerate(added[:k], start=1)
        ]
