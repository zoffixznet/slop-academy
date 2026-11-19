"""Property tests for experiment records: what is written is what is read back, from wherever
the command runs, and comparing two records reports exactly the settings that differ."""

from __future__ import annotations

import functools
import math

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from slop_academy.config import Settings, checkout_root
from slop_academy.evals import experiments
from slop_academy.evals.experiments import (
    SETTING_DEFAULTS,
    SETTING_KEYS,
    dataset_label,
    experiment_record,
    read_record,
    relative_dataset_names,
    settings_differences,
    write_record,
)

SETTINGS = settings(
    max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

json_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-(2**53), 2**53),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=30),
)
json_values = st.recursive(
    json_scalars,
    lambda inner: st.one_of(
        st.lists(inner, max_size=4), st.dictionaries(st.text(max_size=10), inner, max_size=4)
    ),
    max_leaves=12,
)
dataset_names = st.one_of(
    st.sampled_from(["golden", "redteam", "golden-hard", "redteam-v2"]),
    st.from_regex(r"evals/datasets/[a-z][a-z0-9-]{0,12}\.yaml", fullmatch=True),
)
records = st.fixed_dictionaries(
    {
        "name": st.one_of(st.none(), st.text(max_size=30)),
        "note": st.text(max_size=60),
        "created": st.just("2026-01-01T00:00:00+00:00"),
        "git": st.fixed_dictionaries(
            {
                "commit": st.one_of(st.none(), st.from_regex(r"[0-9a-f]{40}", fullmatch=True)),
                "dirty": st.one_of(st.none(), st.booleans()),
            }
        ),
        "settings": st.dictionaries(st.sampled_from(SETTING_KEYS), json_values),
        "datasets": st.lists(
            st.fixed_dictionaries(
                {
                    "name": dataset_names,
                    "sha": st.one_of(st.none(), st.from_regex(r"[0-9a-f]{12}", fullmatch=True)),
                    "cases": st.one_of(st.none(), st.integers(0, 500)),
                }
            ),
            max_size=3,
        ),
    },
    optional={"extra": json_values},
)


@pytest.fixture(params=["outside", "root", "subdir"])
def cwd(request, monkeypatch, tmp_path):
    """Run from outside any checkout, from the checkout root, and from a directory inside it."""
    root = checkout_root()
    target = {"outside": tmp_path, "root": root, "subdir": root / "evals" / "datasets"}
    monkeypatch.chdir(target[request.param])
    return request.param


@SETTINGS
@given(record=records)
def test_a_record_reads_back_as_written(record, cwd, tmp_path_factory):
    run_dir = tmp_path_factory.mktemp("run")
    write_record(record, run_dir)
    assert read_record(run_dir) == record


@SETTINGS
@given(record=records)
def test_relabelling_dataset_names_is_idempotent(record, cwd):
    once = relative_dataset_names({**record, "datasets": [dict(d) for d in record["datasets"]]})
    twice = relative_dataset_names({**once, "datasets": [dict(d) for d in once["datasets"]]})
    assert once == twice


@SETTINGS
@given(name=dataset_names)
def test_absolute_dataset_paths_inside_the_checkout_become_relative(name):
    root = checkout_root()
    if name.endswith(".yaml"):
        assert dataset_label(str(root / name)) == name
    else:
        assert dataset_label(name) == name


def _values_equal(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return a == b


@SETTINGS
@given(
    a=st.dictionaries(st.sampled_from(SETTING_KEYS), json_scalars),
    b=st.dictionaries(st.sampled_from(SETTING_KEYS), json_scalars),
)
def test_settings_differences_are_exact_and_symmetric(a, b):
    ra, rb = {"settings": a}, {"settings": b}
    diff = settings_differences(ra, rb)

    def value(d, k):
        return d.get(k, SETTING_DEFAULTS.get(k))

    expected = {k for k in set(a) | set(b) if not _values_equal(value(a, k), value(b, k))}
    assert set(diff) == expected
    assert list(diff) == sorted(diff)
    for k, (va, vb) in diff.items():
        assert (va, vb) == (value(a, k), value(b, k))
    assert {k: (y, x) for k, (x, y) in diff.items()} == settings_differences(rb, ra)
    assert settings_differences(ra, ra) == {}


_dataset_version = functools.cache(experiments.dataset_version)


@SETTINGS
@given(
    temperature=st.floats(0, 2, allow_nan=False),
    top_k=st.integers(1, 50),
    num_ctx=st.integers(512, 32768),
    name=st.one_of(st.none(), st.text(max_size=20)),
    datasets=st.lists(st.sampled_from(["golden", "redteam"]), max_size=2),
)
def test_a_real_record_survives_the_round_trip(
    temperature, top_k, num_ctx, name, datasets, tmp_path_factory, monkeypatch
):
    # The version of a dataset file is the same for every example, and parsing the golden set
    # takes most of a fifth of a second, so each file is versioned once per run.
    monkeypatch.setattr(
        experiments,
        "dataset_version",
        lambda d, directory=None: dict(_dataset_version(d, directory)),
    )
    s = Settings(temperature=temperature, top_k=top_k, num_ctx=num_ctx)
    record = experiment_record(s, datasets, name=name, note="n")
    run_dir = tmp_path_factory.mktemp("run")
    write_record(record, run_dir)
    back = read_record(run_dir)
    assert back == record
    # Nothing in the effective settings changes type on the way through JSON, so a run
    # compared with its own saved record shows no differences.
    assert settings_differences(record, back) == {}
