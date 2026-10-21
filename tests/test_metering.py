"""The usage meter: what a unit of work used, however it ended."""

from __future__ import annotations

import threading

from slop_academy import metering
from slop_academy.schemas import Usage


def test_meter_sees_tracked_usages_and_direct_records():
    with metering.meter() as m:
        usage = Usage()
        metering.track(usage)
        usage.add_tokens(100, 20)
        metering.record(50, 7)  # the screener's shape: a call with no Usage of its own
        # later additions count too, even from another thread
        t = threading.Thread(target=lambda: usage.add_tokens(None, 3))
        t.start()
        t.join()
    assert (m.input_tokens, m.output_tokens, m.llm_calls) == (150, 30, 1)
    assert metering._current.get() is None  # the scope is closed


def test_meter_keeps_counting_after_its_code_raises():
    m = metering.Meter()
    try:
        with metering.meter(m):
            u = Usage()
            metering.track(u)
            u.add_tokens(10, 5)
            raise RuntimeError("the model server went away")
    except RuntimeError:
        pass
    assert m.output_tokens == 5


def test_without_a_meter_nothing_happens():
    u = Usage()
    metering.track(u)
    metering.record(1, 1)
    u.add_tokens(1, 1)
    assert u.output_tokens == 1
