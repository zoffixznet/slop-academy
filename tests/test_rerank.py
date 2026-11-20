"""Lab 02 solution, part 1: a fastembed cross-encoder behind the retriever's `Reranker`
protocol, chosen by the `reranker` setting. A fake scorer stands in for the model."""

from __future__ import annotations

from qdrant_client import QdrantClient

from slop_academy.config import Settings
from slop_academy.evals.experiments import SETTING_DEFAULTS, SETTING_KEYS
from slop_academy.runtime import build_runtime
from slop_academy.store.embeddings import HashEmbedder, HashingBM25
from slop_academy.store.rerank import CrossEncoderReranker


class WordScorer(CrossEncoderReranker):
    """Scores a passage by how often the query's last word appears in it."""

    def scores(self, query, texts):
        word = query.split()[-1].lower()
        return [float(t.lower().count(word)) for t in texts]


def test_a_reranker_reorders_sets_its_score_and_renumbers_the_ranks(runtime):
    runtime.retriever.reranker = WordScorer()
    hits = runtime.retriever.search("how do checkpoints work interrupt")
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == float(hits[0].chunk.text.lower().count("interrupt"))


def test_the_setting_wires_a_reranker_and_the_default_leaves_rrf(tmp_path):
    def rt(**kw):
        return build_runtime(
            Settings(data_dir=tmp_path / "data", **kw),
            client=QdrantClient(":memory:"),
            dense=HashEmbedder(),
            sparse=HashingBM25(),
        )

    assert rt().retriever.reranker is None
    reranker = rt(reranker="BAAI/bge-reranker-v2-m3").retriever.reranker
    assert isinstance(reranker, CrossEncoderReranker)
    assert reranker.model_name == "BAAI/bge-reranker-v2-m3" and reranker._model is None
    assert "reranker" in SETTING_KEYS and SETTING_DEFAULTS["reranker"] == ""
