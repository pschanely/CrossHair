import gc
import sys
import time
from fractions import Fraction
from math import inf, nan

import pytest

from crosshair.core import proxy_for_type, standalone_statespace
from crosshair.libimpl.timelib import EarliestPossibleTime
from crosshair.statespace import CANNOT_CONFIRM, CONFIRMED, POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing


@pytest.mark.demo
def test_time():
    def f():
        """
        Can time go backwards?

        NOTE: CrossHair allows time() to produce ANY value.
        Although highly unlikely, it's possible that the system clock
        is set backwards while a program executes.
        (BTW: use time.monotonic if you don't want it to go backwards!)

        CrossHair's counterexample includes a monkey-patching context
        manager that lets you reproduce the issue, e.g.:
            with crosshair.patch_to_return({time.time: [2.0, 1.0]}):
                f()

        post: _ >= 0
        """
        start = time.time()
        return time.time() - start

    check_states(f, POST_FAIL)


def test_time_ns():
    def f():
        """post: _ >= 0"""
        start = time.time_ns()
        return time.time_ns() - start

    check_states(f, POST_FAIL)


def test_time_has_realistic_upper_bound():
    def f():
        """post: _ < 1e300"""
        return time.time()

    check_states(f, CONFIRMED)


def test_time_ns_has_realistic_upper_bound():
    def f():
        """post: _ < 2**100"""
        return time.time_ns()

    check_states(f, CONFIRMED)


@pytest.mark.demo
def test_monotonic():
    def f():
        """
        Can time increase by one second between monotonic() calls?

        post: _ != 1.0
        """
        start = time.monotonic()
        end = time.monotonic()
        return end - start

    check_states(f, POST_FAIL)


def test_monotonic_confirm():
    def f():
        """post: _ >= 0"""
        start = time.monotonic()
        return time.monotonic() - start

    check_states(f, CONFIRMED)


# Clocks are looked up by name because Pyodide has no time.thread_time().
@pytest.mark.parametrize("name", ["monotonic_ns", "perf_counter_ns", "thread_time_ns"])
def test_clock_ns(name):
    clock = getattr(time, name)

    def f():
        """post: _ >= 0"""
        start = clock()
        return clock() - start

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.parametrize("name", ["perf_counter", "thread_time"])
def test_clock_can_advance_by_any_amount(name):
    clock = getattr(time, name)

    def f():
        """post: _ < 1.0"""
        start = clock()
        return clock() - start

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("name", ["perf_counter", "thread_time"])
def test_clock_does_not_go_backwards(name):
    clock = getattr(time, name)

    def f():
        """post: _ >= 0"""
        start = clock()
        return clock() - start

    check_states(f, CONFIRMED)


@pytest.mark.parametrize(
    "name, other_name",
    [("monotonic", "perf_counter"), ("process_time", "thread_time")],
)
def test_clocks_are_independent(name, other_name):
    clock, other_clock = getattr(time, name), getattr(time, other_name)

    def f():
        """post: _ >= 0"""
        start = clock()
        return other_clock() - start

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("clock", [time.monotonic, time.perf_counter])
def test_gc_callbacks_read_the_real_clock(clock):
    readings = []

    def on_gc(phase, info):
        readings.append(clock())

    collections_remaining = [gc.collect]

    def f(x: int):
        """post: True"""
        if collections_remaining:
            collections_remaining.pop()()
        return "positive" if x > 0 else "not positive"

    gc.callbacks.append(on_gc)
    try:
        check_states(f, CONFIRMED)
    finally:
        gc.callbacks.remove(on_gc)
    assert set(map(type, readings)) == {float}


@pytest.mark.parametrize("clock", [time.monotonic, time.perf_counter])
def test_sleep(clock):
    def f():
        """post: _ >= 60.0"""
        start = clock()
        time.sleep(60.01)
        return clock() - start

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.parametrize(
    "duration, error",
    [
        (-1, ValueError),
        (-0.5, ValueError),
        (nan, ValueError),
        (inf, OverflowError),
        (-inf, OverflowError),
        ("1", TypeError),
        (1j, TypeError),
    ],
)
def test_sleep_rejects_invalid_duration(space, duration, error):
    with pytest.raises(error), ResumedTracing():
        time.sleep(duration)
    assert space.extra(EarliestPossibleTime).monotonic == 0.0


@pytest.mark.skipif(sys.version_info < (3, 15), reason="Requires Python 3.15+")
def test_sleep_accepts_any_real_number(space):
    with ResumedTracing():
        time.sleep(Fraction(1, 2))
    assert space.extra(EarliestPossibleTime).monotonic == 0.5


def test_sleep_rejects_symbolic_negative_duration(space):
    duration = proxy_for_type(float, "duration")
    with pytest.raises(ValueError, match="must be non-negative"), ResumedTracing():
        space.add(duration < 0)
        time.sleep(duration)


def test_strptime_with_symbolic_format_does_not_leak_into_cache():
    with standalone_statespace as space:
        fmt = proxy_for_type(str, "fmt")
        space.add(fmt == "%Y %j")
        time.strptime("2000 012", fmt)
    assert time.strptime("2000 012", "%Y %j").tm_yday == 12


def test_struct_time_repr_with_symbolic_field(space):
    year = proxy_for_type(int, "year")
    with ResumedTracing():
        space.add(year == 2000)
        symbolic = time.struct_time((year, 1, 2, 3, 4, 5, 6, 2, -1))
        assert repr(symbolic) == repr(time.struct_time((2000, 1, 2, 3, 4, 5, 6, 2, -1)))
