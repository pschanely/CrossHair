import math
import sys
from numbers import Real
from typing import Callable

from crosshair import NoTracing, register_patch, smt
from crosshair.core import deep_realize, with_realized_args
from crosshair.libimpl.builtinslib import (
    PreciseIeeeSymbolicFloat,
    RealBasedSymbolicFloat,
    SymbolicBool,
    SymbolicFloat,
    SymbolicIntable,
    SymbolicValue,
    smt_xor,
)
from crosshair.tracers import ResumedTracing
from crosshair.util import name_of_type


def _is_positive(x):
    if isinstance(x, SymbolicValue):
        if isinstance(x, PreciseIeeeSymbolicFloat):
            return SymbolicBool(smt.not_(smt.fp_is_negative(x.var)))
        elif isinstance(x, RealBasedSymbolicFloat):
            return SymbolicBool(smt.ge(x.var, smt.real_val(0)))
        else:
            with ResumedTracing():
                return x >= 0
    else:
        return math.copysign(1, x) == 1


def _copysign(x, y):
    if not isinstance(x, Real):
        raise TypeError(f"must be real number, not {name_of_type(type(x))}")
    if not isinstance(y, Real):
        raise TypeError(f"must be real number, not {name_of_type(type(y))}")
    with NoTracing():
        x_is_positive = _is_positive(x)
        y_is_positive = _is_positive(y)
        # then invert as needed:
    invert = smt_xor(x_is_positive, y_is_positive)
    with NoTracing():
        if isinstance(invert, SymbolicBool) and isinstance(
            x, (PreciseIeeeSymbolicFloat, RealBasedSymbolicFloat)
        ):
            with ResumedTracing():
                negated = -x
            return type(x)(smt.ite(invert.var, negated.var, x.var))
        with ResumedTracing():
            return -x if invert else x


def _sumprod(p, q):
    return math.sumprod(map(deep_realize, p), map(deep_realize, q))


def _dunder_dispatching_patch(fn: Callable, dunder: str) -> Callable:
    """
    Make a patch for ``fn`` that calls ``dunder`` on symbolic numbers.

    Other arguments are deeply realized and passed to ``fn``.
    """

    def patch(x):
        with NoTracing():
            if not isinstance(x, (SymbolicIntable, SymbolicFloat)):
                return fn(deep_realize(x))
        return getattr(x, dunder)()

    return patch


def _gcd(a=0, b=0):
    while b:
        a, b = b, a % b
    return abs(a)


def _isfinite(x):
    with NoTracing():
        if isinstance(x, (SymbolicIntable, RealBasedSymbolicFloat)):
            return True
        elif isinstance(x, PreciseIeeeSymbolicFloat):
            return SymbolicBool(
                smt.not_(smt.or_(smt.fp_is_nan(x.var), smt.fp_is_infinite(x.var)))
            )
        else:
            return math.isfinite(x)


def _isnan(x):
    with NoTracing():
        if isinstance(x, (SymbolicIntable, RealBasedSymbolicFloat)):
            return False
        elif isinstance(x, PreciseIeeeSymbolicFloat):
            return SymbolicBool(smt.fp_is_nan(x.var))
        else:
            return math.isnan(x)


def _isinf(x):
    with NoTracing():
        if isinstance(x, (SymbolicIntable, RealBasedSymbolicFloat)):
            return False
        elif isinstance(x, PreciseIeeeSymbolicFloat):
            return SymbolicBool(smt.fp_is_infinite(x.var))
        else:
            return math.isinf(x)


_FUNCTIONS_WITH_REALIZATION = [
    # TODO: we could attempt to implement some of these in the SMT solver
    "acos",
    "acosh",
    "asin",
    "asinh",
    "atan",
    "atan2",
    "atanh",
    "comb",
    "cos",
    "cosh",
    "degrees",
    "dist",
    "erf",
    "erfc",
    "exp",
    "expm1",
    "fabs",
    "factorial",
    "fmod",
    "frexp",
    "fsum",
    "gamma",
    "hypot",
    "isclose",
    "isqrt",
    "ldexp",
    "lgamma",
    "log",
    "log10",
    "log1p",
    "log2",
    "modf",
    "perm",
    "pow",
    "prod",
    "radians",
    "remainder",
    "sin",
    "sinh",
    "sqrt",
    "tan",
    "tanh",
    "lcm",
    "nextafter",
    "ulp",
]

if sys.version_info >= (3, 11):
    _FUNCTIONS_WITH_REALIZATION.extend(
        [
            "cbrt",
            "exp2",
        ]
    )


def make_registrations():
    register_patch(math.copysign, _copysign)
    register_patch(math.gcd, _gcd)
    register_patch(math.floor, _dunder_dispatching_patch(math.floor, "__floor__"))
    register_patch(math.ceil, _dunder_dispatching_patch(math.ceil, "__ceil__"))
    register_patch(math.trunc, _dunder_dispatching_patch(math.trunc, "__trunc__"))
    register_patch(math.isfinite, _isfinite)
    register_patch(math.isnan, _isnan)
    register_patch(math.isinf, _isinf)
    if sys.version_info >= (3, 12):
        register_patch(math.sumprod, _sumprod)
    for fn_name in _FUNCTIONS_WITH_REALIZATION:
        fn = getattr(math, fn_name)
        register_patch(
            fn, with_realized_args(fn, deep=True)
        )  # deep realization needed for Fraction instances
