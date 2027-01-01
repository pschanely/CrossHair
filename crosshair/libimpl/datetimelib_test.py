import calendar
import datetime

import pytest

from crosshair.copyext import CopyMode, copy_failures, deepcopyext
from crosshair.core import deep_realize, proxy_for_type
from crosshair.libimpl.builtinslib import RealBasedSymbolicFloat, make_bounded_int
from crosshair.libimpl.datetimelib import _is_leap_int
from crosshair.statespace import CONFIRMED, EXEC_ERR, POST_FAIL, StateSpace
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing


def test_timedelta_symbolic_months_fail(space) -> None:
    num_months = proxy_for_type(int, "num_months")
    with ResumedTracing():
        space.add(0 <= num_months)
        space.add(num_months <= 100)
        dt = datetime.date(2000, 1, 1) + datetime.timedelta(days=30 * num_months)
        assert space.is_possible(dt.year == 2003)


@pytest.mark.demo
def test_date___init___method() -> None:
    def f(dt: datetime.date) -> datetime.date:
        """
        Is February 29th ever part of a valid date?
        (it is on leap years)

        post: (dt.month, dt.day) != (2, 29)
        """
        return dt

    check_states(f, POST_FAIL)


def test_time_fail(space) -> None:
    dt = proxy_for_type(datetime.time, "dt")
    with ResumedTracing():
        assert space.is_possible(dt.hour == 14)


def test_datetime_fail(space) -> None:
    dtime = proxy_for_type(datetime.datetime, "dtime")
    with ResumedTracing():
        assert space.is_possible(dtime.second == 22)


def test_timedelta_fail(space) -> None:
    d = proxy_for_type(datetime.timedelta, "d")
    with ResumedTracing():
        assert space.is_possible(d.seconds == 9)


def test_date_plus_delta_fail() -> None:
    def f(delta: datetime.timedelta) -> datetime.date:
        """
        post: _.year != 2033
        raises: OverflowError
        """
        return datetime.date(2000, 1, 1) + delta

    check_states(f, POST_FAIL)


def test_date_plus_delta_overflow_err() -> None:
    def f(delta: datetime.timedelta) -> datetime.date:
        """
        post: True
        """
        return datetime.date(2000, 1, 1) + delta

    check_states(f, EXEC_ERR)


@pytest.mark.demo("yellow")
def test_timedelta___add___method() -> None:
    def f(delta: datetime.timedelta) -> datetime.date:
        """
        Can we increment 2000-01-01 by some time delta to reach 2001?

        NOTE: Although this counterexample is found relatively quickly,
        most date arithmetic solutions will require at least a minute
        of processing time.

        post: _.year != 2001
        raises: OverflowError
        """
        return datetime.date(2000, 1, 1) + delta

    check_states(f, POST_FAIL)


def _assert_both_reachable(space, value, needle) -> None:
    # The point of keeping comparisons symbolic is that the search can still
    # reach *both* sides; realizing an operand would pin it and make one side
    # unreachable (so e.g. a `!= needle` postcondition could never be
    # falsified).  We check reachability via independent satisfiability
    # queries -- no reliance on the result's internal type.
    with ResumedTracing():
        assert space.is_possible(value == needle)  # can equal the needle
        assert space.is_possible(value != needle)  # ...and can differ
        assert space.is_possible(value < needle)  # can be below
        assert space.is_possible(value >= needle)  # ...and at-or-above


def test_date_comparisons_reach_both_sides(space: StateSpace) -> None:
    d = proxy_for_type(datetime.date, "d")
    _assert_both_reachable(space, d, datetime.date(2030, 2, 14))


def test_datetime_comparisons_reach_both_sides(space: StateSpace) -> None:
    d = proxy_for_type(datetime.datetime, "d")
    _assert_both_reachable(space, d, datetime.datetime(2030, 2, 14, 9, 30, 0))


def test_timedelta_comparisons_reach_both_sides(space: StateSpace) -> None:
    d = proxy_for_type(datetime.timedelta, "d")
    _assert_both_reachable(space, d, datetime.timedelta(days=5, seconds=42))


@pytest.mark.parametrize(
    "year",
    [1, 4, 100, 400, 1900, 1996, 2000, 2001, 2004, 2023, 2100, 2400, 9999],
)
def test_is_leap_int_matches_calendar(year: int) -> None:
    # Concrete inputs must produce the same answer as the stdlib (as a 0/1 int).
    assert _is_leap_int(year) == int(calendar.isleap(year))


def test_is_leap_int_stays_symbolic(space: StateSpace) -> None:
    # The whole point of the arithmetic form: it must NOT fork/realize the
    # year.  After the call, both a known leap year and a known common year
    # remain reachable, and the result can be both 1 and 0.  The old
    # ``_is_leap`` (which uses ``and``/``or``) would pin the year here.
    year = make_bounded_int("year", 1, 9999)
    with ResumedTracing():
        result = _is_leap_int(year)
        assert space.is_possible((year == 2000).var)  # leap still reachable
        assert space.is_possible((year == 2001).var)  # common still reachable
        assert space.is_possible((result == 1).var)  # result can be leap
        assert space.is_possible((result == 0).var)  # ...and common


def test_symbolic_date_year_stays_symbolic(space: StateSpace) -> None:
    # Reading a calendar field off an ordinal-backed date must stay symbolic and
    # non-forking.  The bridge decomposition (#428) introduces a clean symbolic
    # `year` linked to the ordinal, so the year is not pinned -- both a leap and a
    # common year remain reachable after the field access.
    d = proxy_for_type(datetime.date, "d")
    with ResumedTracing():
        year = d.year
        assert space.is_possible(year == 2000)  # leap reachable
        assert space.is_possible(year == 2001)  # common reachable


def test_symbolic_date_feb29_only_on_leap_years(space: StateSpace) -> None:
    # Feb 29 is reachable exactly on leap years.  The bridge decomposition adds
    # the day-validity constraint over the clean symbolic fields, so Feb 29 is
    # satisfiable only when the year is a leap year -- verified here directly
    # through the fields (which are non-forking under the bridge).
    d = proxy_for_type(datetime.date, "d")
    with ResumedTracing():
        feb29 = (d.month == 2) & (d.day == 29)
        assert space.is_possible((d.year == 2000) & feb29)  # leap: ok
        assert space.is_possible((d.year == 2400) & feb29)  # leap (400yr): ok
        assert not space.is_possible((d.year == 2001) & feb29)  # common: no
        assert not space.is_possible((d.year == 1900) & feb29)  # century non-leap


def test_leap_year() -> None:
    def f(start: datetime.date) -> datetime.date:
        """
        Adding 365 days does not always land on the next year (leap years
        have 366), so this postcondition is falsifiable.

        pre: start.month == 1 and start.day == 1
        post: _.year == start.year + 1
        raises: OverflowError
        """
        return start + datetime.timedelta(days=365)

    # Pin month/day to Jan 1 so the search only has to find a leap year, rather
    # than exploring all month/day combinations. Without this the counterexample
    # is found but timing-sensitively (~12-22s; the per-path Z3 timeout is
    # wall-clock), which flaked across CI runners. The symbolic year still
    # exercises the date + timedelta arithmetic that crosses the calendar.
    check_states(f, POST_FAIL)


def test_date_does_not_mix_with_datetime(space):
    d = proxy_for_type(datetime.date, "d")
    dt = datetime.datetime(2000, 1, 1)
    with ResumedTracing():
        assert not (d == dt)
        with pytest.raises(TypeError):
            d < dt
        with pytest.raises(TypeError):
            d - dt


def test_concrete_minus_traced(space):
    real_datetime = datetime.datetime(1999, 1, 1)
    real_date = datetime.date(1999, 1, 1)
    year = datetime.timedelta(days=-365)
    with ResumedTracing():
        assert real_datetime - datetime.datetime(2000, 1, 1) == year
        assert real_date - datetime.date(2000, 1, 1) == year
        with pytest.raises(TypeError):
            real_datetime - datetime.date(2000, 1, 1)
        with pytest.raises(TypeError):
            real_date - datetime.datetime(2000, 1, 1)


@pytest.mark.parametrize(
    "tz", [datetime.timezone.utc, datetime.timezone(datetime.timedelta(hours=-5))]
)
def test_astimezone_with_real_timezone(space, tz):
    with ResumedTracing():
        d = datetime.datetime(2000, 1, 1, tzinfo=datetime.timezone.utc)
        assert d.astimezone(tz) == d
        assert d.astimezone(tz).utcoffset() == tz.utcoffset(None)


@pytest.mark.parametrize(
    "tz", [datetime.timezone.utc, datetime.timezone(datetime.timedelta(hours=1))]
)
def test_utcoffset_keeps_aware_datetime_symbolic(space, tz):
    d = proxy_for_type(datetime.datetime, "d")
    with ResumedTracing():
        d = d.replace(tzinfo=tz)
        d.utcoffset()
        assert space.is_possible(d.year == 2000)
        assert space.is_possible(d.year != 2000)


def test_deepcopy_timezone(space):
    tz = proxy_for_type(datetime.timezone, "tz")
    memo = {}
    tz_copy = deepcopyext(tz, CopyMode.BEST_EFFORT, memo)
    assert copy_failures(memo) == []
    with ResumedTracing():
        assert tz_copy == tz


@pytest.mark.parametrize(
    "kwargs",
    [
        {"days": 1.5},
        {"days": -0.1},
        {"seconds": 2.0},
        {"seconds": 0.0000005},
        {"weeks": 0.3, "days": -2},
        {"minutes": 0.1, "hours": 0.7},
        {"milliseconds": -0.0015},
        {"seconds": -0.178, "microseconds": -1.5},
        {"microseconds": 0.5},
        {"microseconds": 1.5},
        {"microseconds": -2.5},
        {"milliseconds": 0.001, "microseconds": 0.5},
        {"seconds": 1, "microseconds": 0.49999999999999994},
        {"days": 999999999, "microseconds": 86399999999.4},
        {"days": 999999999, "microseconds": 86399999999.5},
        {"days": 10**9},
        {"days": -1e9},
        {"seconds": float("inf")},
        {"hours": float("-inf")},
        {"seconds": float("nan")},
        {"minutes": float("inf"), "hours": float("-inf")},
    ],
)
def test_timedelta_new_matches_cpython(space, kwargs):
    def fields():
        try:
            delta = datetime.timedelta(**kwargs)
        except (OverflowError, ValueError) as exc:
            return type(exc), str(exc)
        return [(type(f), f) for f in (delta.days, delta.seconds, delta.microseconds)]

    expected = fields()
    with ResumedTracing():
        actual = fields()
    assert actual == expected


def test_datetime_plus_fractional_timedelta_has_int_fields(space):
    with ResumedTracing():
        dt = datetime.datetime(2020, 1, 1) + datetime.timedelta(hours=0.5)
        assert type(dt.minute) is int
    assert deep_realize(dt) == datetime.datetime(2020, 1, 1, 0, 30)


@pytest.mark.parametrize(
    "minuend",
    [
        datetime.date(2020, 1, 1),
        datetime.datetime(2020, 1, 1, 5, 6, 7, 8),
        datetime.datetime(2020, 1, 1, 5, tzinfo=datetime.timezone.utc),
        datetime.datetime(
            2020, 1, 1, tzinfo=datetime.timezone(datetime.timedelta(hours=-5))
        ),
    ],
)
def test_real_date_minus_timedelta(space, minuend):
    real_delta = datetime.timedelta(days=1, seconds=7200, microseconds=9)
    delta = proxy_for_type(datetime.timedelta, "delta")
    with ResumedTracing():
        space.add(abs(delta.days) < 10)
        space.add(delta.seconds == real_delta.seconds)
        space.add(delta.microseconds == real_delta.microseconds)
        difference = minuend - delta
        assert space.is_possible(delta.days == 5)
        space.add(delta.days == real_delta.days)
    difference = deep_realize(difference)
    assert type(difference) is type(minuend)
    assert difference == minuend - real_delta
    assert getattr(difference, "tzinfo", None) == getattr(minuend, "tzinfo", None)


def test_real_date_minus_timedelta_overflow(space):
    with ResumedTracing():
        delta = datetime.timedelta(days=1)
        for minuend in (datetime.date.min, datetime.datetime.min):
            with pytest.raises(OverflowError):
                minuend - delta


@pytest.mark.parametrize(
    "subtrahend",
    [datetime.date(2020, 1, 1), datetime.datetime(2020, 1, 1, 5), 1, None],
)
def test_timedelta_minus_unsupported(space, subtrahend):
    delta = proxy_for_type(datetime.timedelta, "delta")
    with ResumedTracing():
        with pytest.raises(TypeError):
            delta - subtrahend


@pytest.mark.parametrize("typ", [datetime.date, datetime.datetime])
def test_timedelta_minus_symbolic_date(space, typ):
    delta = proxy_for_type(datetime.timedelta, "delta")
    subtrahend = proxy_for_type(typ, "subtrahend")
    with ResumedTracing():
        with pytest.raises(TypeError):
            delta - subtrahend
        with pytest.raises(TypeError):
            1 - delta


_ONE_DAY = datetime.timedelta(days=1)


def test_real_timedelta_with_symbolic_numbers(space):
    n = proxy_for_type(int, "n")
    b = proxy_for_type(bool, "b")
    f = RealBasedSymbolicFloat("f")
    with ResumedTracing():
        space.add(2 <= n)
        space.add(n <= 10)
        assert space.is_possible(n * _ONE_DAY == datetime.timedelta(days=3))
        assert space.is_possible(_ONE_DAY * n == datetime.timedelta(days=4))
        assert space.is_possible(_ONE_DAY // n == datetime.timedelta(hours=12))
        assert space.is_possible(b * _ONE_DAY == _ONE_DAY)
        assert space.is_possible(b * _ONE_DAY == datetime.timedelta(0))
        space.add(f == 1.5)
        assert f * _ONE_DAY == datetime.timedelta(days=1, hours=12)
        assert _ONE_DAY * f == datetime.timedelta(days=1, hours=12)
        assert _ONE_DAY / f == datetime.timedelta(hours=16)
        with pytest.raises(TypeError):
            _ = _ONE_DAY // f


def test_real_timedelta_mul_and_div_counterexamples():
    def f_mul(x: int) -> datetime.timedelta:
        """
        pre: 0 <= x <= 10
        post: _ != _ONE_DAY * 3
        """
        return x * _ONE_DAY

    def f_div(x: int) -> datetime.timedelta:
        """
        pre: 1 <= x <= 10
        post: _ != datetime.timedelta(hours=6)
        """
        return _ONE_DAY / x

    check_states(f_mul, POST_FAIL)
    check_states(f_div, POST_FAIL)
