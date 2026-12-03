import time

import pytest

from crosshair.core import proxy_for_type, standalone_statespace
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


def test_monotonic_ns():
    def f():
        """post: _ >= 0"""
        start = time.monotonic_ns()
        return time.monotonic_ns() - start

    check_states(f, CANNOT_CONFIRM)


def test_sleep():
    def f():
        """post: _ >= 60.0"""
        start = time.monotonic()
        time.sleep(60.01)
        return time.monotonic() - start

    check_states(f, CANNOT_CONFIRM)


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
