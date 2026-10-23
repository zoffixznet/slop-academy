"""The `slow` marker that `make test-fast` filters on stays accurate: property tests and the
tests that build a git worktree of the checkout carry it, and most of the suite does not."""

from __future__ import annotations

import pytest


def _slow(item) -> bool:
    return item.get_closest_marker("slow") is not None


def test_property_tests_are_marked_slow(request):
    items = request.session.items
    for item in items:
        if getattr(getattr(item, "obj", None), "is_hypothesis_test", False):
            assert _slow(item), item.nodeid


def test_worktree_tests_are_marked_slow(request):
    for item in request.session.items:
        if "checkout_snapshot" in getattr(item, "fixturenames", ()):
            assert _slow(item), f"{item.nodeid} builds a worktree; mark it slow"


def test_most_of_the_suite_is_fast(request):
    items = request.session.items
    if len({item.path for item in items}) < 20:
        pytest.skip("only meaningful when the whole suite is collected")
    fast = [item for item in items if not _slow(item)]
    assert len(fast) > len(items) / 2
