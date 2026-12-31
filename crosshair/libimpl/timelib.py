import _strptime  # type: ignore
import sys
import time as real_time
from inspect import Signature
from math import isfinite, isnan
from operator import index
from typing import Any, Literal, SupportsFloat, get_args

from crosshair.core import realize, register_patch
from crosshair.register_contract import register_contract
from crosshair.statespace import context_statespace
from crosshair.tracers import NoTracing

_Clock = Literal["monotonic", "perf_counter", "process_time", "thread_time"]


class EarliestPossibleTime:
    monotonic: float = 0.0
    perf_counter: float = 0.0
    process_time: float = 0.0
    thread_time: float = 0.0

    def __init__(self, *a):
        pass


# Imprecision at high values becomes a sort of artificial problem
_UNREALISTICALLY_LARGE_TIME_FLOAT = float(60 * 60 * 24 * 365 * 100_000)
_UNREALISTICALLY_LARGE_TIME_NS = 60 * 60 * 24 * 365 * 100_000 * 1_000_000_000


def _gte_last(kind: _Clock, value: Any) -> bool:
    with NoTracing():
        earliest_times = context_statespace().extra(EarliestPossibleTime)
        threshold = getattr(earliest_times, kind)
        setattr(earliest_times, kind, value)
    return all([threshold <= value, value < _UNREALISTICALLY_LARGE_TIME_FLOAT])


def _gte_last_ns(kind: _Clock, value: int) -> bool:
    if not (0 <= value < _UNREALISTICALLY_LARGE_TIME_NS):
        return False
    return _gte_last(kind, value / 1_000_000_000)


def _sleep(value: float, /) -> None:
    if not isinstance(value, (int, float)):
        if sys.version_info >= (3, 15) and isinstance(value, SupportsFloat):
            value = float(value)
        else:
            value = index(value)
    if not isfinite(value):
        if isnan(value):
            raise ValueError("Invalid value NaN (not a number)")
        raise OverflowError("timestamp out of range for C PyTime_t")
    if value < 0:
        raise ValueError("sleep length must be non-negative")
    with NoTracing():
        earliest_times = context_statespace().extra(EarliestPossibleTime)
    earliest_times.monotonic += value
    earliest_times.perf_counter += value
    return None


def _strptime_with_realized_format(
    data_string: str, format: str = "%a %b %d %H:%M:%S %Y"
) -> Any:
    # _strptime caches compiled regexes by format; a symbolic key would leak
    # into later (possibly non-symbolic) executions.
    return _strptime._strptime(data_string, realize(format))


_STRUCT_TIME_FIELDS = (
    "tm_year",
    "tm_mon",
    "tm_mday",
    "tm_hour",
    "tm_min",
    "tm_sec",
    "tm_wday",
    "tm_yday",
    "tm_isdst",
)


def _struct_time_repr(self: real_time.struct_time) -> str:
    if not isinstance(self, real_time.struct_time):
        raise TypeError
    fields = ", ".join(
        name + "=" + repr(value) for name, value in zip(_STRUCT_TIME_FIELDS, self)
    )
    return "time.struct_time(" + fields + ")"


def _register_clock(clock: _Clock) -> None:
    register_contract(
        getattr(real_time, clock),
        post=lambda __return__: _gte_last(clock, __return__) and isfinite(__return__),
        sig=Signature(parameters=[], return_annotation=float),
    )
    register_contract(
        getattr(real_time, clock + "_ns"),
        post=lambda __return__: _gte_last_ns(clock, __return__),
        sig=Signature(parameters=[], return_annotation=int),
    )


def make_registrations():
    register_contract(
        real_time.time,
        post=lambda __return__: all(
            [0.0 < __return__, __return__ < _UNREALISTICALLY_LARGE_TIME_FLOAT]
        ),
        sig=Signature(parameters=[], return_annotation=float),
    )
    register_contract(
        real_time.time_ns,
        post=lambda __return__: all(
            [0 < __return__, __return__ < _UNREALISTICALLY_LARGE_TIME_NS]
        ),
        sig=Signature(parameters=[], return_annotation=int),
    )
    for clock in get_args(_Clock):
        if hasattr(real_time, clock):
            _register_clock(clock)
    register_patch(real_time.sleep, _sleep)
    register_patch(_strptime._strptime, _strptime_with_realized_format)
    register_patch(real_time.struct_time.__repr__, _struct_time_repr)
