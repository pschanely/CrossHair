from fractions import Fraction

from crosshair.core import SymbolicFactory, register_type
from crosshair.statespace import force_true
from crosshair.tracers import ResumedTracing


def _make_fraction(factory: SymbolicFactory) -> Fraction:
    n = factory(int, "_numerator", allow_subtypes=False)
    d = factory(int, "_denominator", allow_subtypes=False)
    x = factory(int, "_bezout_x", allow_subtypes=False)
    y = factory(int, "_bezout_y", allow_subtypes=False)
    with ResumedTracing():
        force_true(d > 0)
        force_true(x >= 0)
        force_true(x < d)
        force_true(n * x + d * y == 1)
        f = object.__new__(Fraction)
        f._numerator = n  # type: ignore[attr-defined]
        f._denominator = d  # type: ignore[attr-defined]
        return f


def make_registrations() -> None:
    register_type(Fraction, _make_fraction)
