"""Experiment records name the weights behind each Ollama tag, not just the tag."""

from __future__ import annotations

from slop_academy.errors import OllamaUnavailable
from slop_academy.evals.experiments import (
    experiment_record,
    model_weights,
    ollama_models,
    settings_differences,
)

CHAT = "slop-qwen3-4b-instruct"
EMBED = "slop-nomic-embed-text"
GUARD = "slop-llama-guard3"


class FakeTags:
    def __init__(self, entries=None, error=None):
        self.entries = entries or []
        self.error = error
        self.calls = 0

    def tags(self):
        self.calls += 1
        if self.error:
            raise self.error
        return self.entries


def test_the_run_names_every_ollama_tag_it_can_call_once(settings):
    assert ollama_models(settings) == [CHAT, EMBED, GUARD]
    cloud = settings.model_copy(update={"judge_model": "anthropic:claude-sonnet-4-5"})
    assert ollama_models(cloud) == [CHAT, EMBED, GUARD]
    hosted = settings.model_copy(
        update={"chat_model": "openai:gpt-4.1-mini", "guard_provider": "openai"}
    )
    assert ollama_models(hosted) == [EMBED]


def test_weights_come_from_the_tag_list_with_latest_folded(settings):
    client = FakeTags(
        [
            {"name": f"{CHAT}:latest", "digest": "a" * 64},
            {"name": f"{EMBED}:latest", "digest": "b" * 64},
            {"name": "qwen3:4b-instruct", "digest": "c" * 64},
        ]
    )
    assert model_weights(settings, client) == {CHAT: "a" * 64, EMBED: "b" * 64, GUARD: None}
    assert client.calls == 1


def test_an_unreachable_server_leaves_the_weights_empty(settings):
    assert model_weights(settings, FakeTags(error=OllamaUnavailable("down"))) == {}
    # With no client given, the lookup goes to the network, which unit tests block.
    assert experiment_record(settings, ["golden"])["weights"] == {}


def test_a_record_can_skip_the_lookup(settings):
    assert experiment_record(settings, ["golden"], weights={})["weights"] == {}


def test_the_diff_shows_new_weights_behind_the_same_tag(settings):
    before = experiment_record(settings, ["golden"], weights={CHAT: "a" * 64, EMBED: "b" * 64})
    after = experiment_record(settings, ["golden"], weights={CHAT: "d" * 64, EMBED: "b" * 64})
    assert settings_differences(before, after) == {f"weights:{CHAT}": ("a" * 64, "d" * 64)}


def test_weights_one_record_lacks_are_not_a_difference(settings):
    older = experiment_record(settings, ["golden"], weights={})
    del older["weights"]
    newer = experiment_record(settings, ["golden"], weights={CHAT: "a" * 64})
    missing = experiment_record(settings, ["golden"], weights={CHAT: None})
    assert settings_differences(older, newer) == {}
    assert settings_differences(missing, newer) == {}
