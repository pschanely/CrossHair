import _strptime  # type: ignore
import time as real_time
from inspect import Signature
from math import isfinite
from typing import Any, Literal

from crosshair.core import realize, register_patch
from crosshair.register_contract import register_contract
from crosshair.statespace import context_statespace
from crosshair.tracers import NoTracing


class EarliestPossibleTime:
    monotonic: float = 0.0
    process_time: float = 0.0

    def __init__(self, *a):
        pass


# Imprecision at high values becomes a sort of artificial problem
_UNREALISTICALLY_LARGE_TIME_FLOAT = float(60 * 60 * 24 * 365 * 100_000)
_UNREALISTICALLY_LARGE_TIME_NS = 60 * 60 * 24 * 365 * 100_000 * 1_000_000_000


def _gte_last(kind: Literal["monotonic", "process_time"], value: Any) -> bool:
    with NoTracing():
        earliest_times = context_statespace().extra(EarliestPossibleTime)
        threshold = getattr(earliest_times, kind)
        setattr(earliest_times, kind, value)
    return all([threshold <= value, value < _UNREALISTICALLY_LARGE_TIME_FLOAT])


def _gte_last_ns(kind: Literal["monotonic", "process_time"], value: int) -> bool:
    if not (0 <= value < _UNREALISTICALLY_LARGE_TIME_NS):
        return False
    return _gte_last(kind, value / 1_000_000_000)


def _sleep(value: float) -> None:
    with NoTracing():
        earliest_times = context_statespace().extra(EarliestPossibleTime)
    earliest_times.monotonic += value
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


def make_registrations():
    register_contract(
        real_time.time,
        post=lambda __return__: __return__ > 0.0 and isfinite(__return__),
        sig=Signature(parameters=[], return_annotation=float),
    )
    register_contract(
        real_time.time_ns,
        post=lambda __return__: __return__ > 0,
        sig=Signature(parameters=[], return_annotation=int),
    )
    register_contract(
        real_time.monotonic,
        post=lambda __return__: (
            _gte_last("monotonic", __return__) and isfinite(__return__)
        ),
        sig=Signature(parameters=[], return_annotation=float),
    )
    register_contract(
        real_time.monotonic_ns,
        post=lambda __return__: _gte_last_ns("monotonic", __return__),
        sig=Signature(parameters=[], return_annotation=int),
    )
    register_contract(
        real_time.process_time,
        post=lambda __return__: (
            _gte_last("process_time", __return__) and isfinite(__return__)
        ),
        sig=Signature(parameters=[], return_annotation=float),
    )
    register_contract(
        real_time.process_time_ns,
        post=lambda __return__: _gte_last_ns("process_time", __return__),
        sig=Signature(parameters=[], return_annotation=int),
    )
    register_patch(real_time.sleep, _sleep)
    register_patch(_strptime._strptime, _strptime_with_realized_format)
    register_patch(real_time.struct_time.__repr__, _struct_time_repr)
