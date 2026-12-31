import math
import sys
from typing import Any, Callable

from crosshair import NoTracing, register_patch, smt
from crosshair.core import deep_realize, with_realized_args
from crosshair.libimpl.builtinslib import (
    _MISSING,
    PreciseIeeeSymbolicFloat,
    RealBasedSymbolicFloat,
    SymbolicBool,
    SymbolicFloat,
    SymbolicIntable,
    invoke_dunder,
    lookup_dunder,
    smt_xor,
    typeable_value,
)
from crosshair.libimpl.builtinslib.sequences import as_index
from crosshair.tracers import ResumedTracing
from crosshair.util import (
    assert_tracing,
    fully_qualified_name,
    name_of_type,
    python_type,
)


def _non_float_error(obj: object, result: object) -> TypeError:
    result_type = python_type(result)
    if sys.version_info >= (3, 15):
        return TypeError(
            f"{fully_qualified_name(type(obj))}.__float__() must return a float, "
            f"not {fully_qualified_name(result_type)}"
        )
    return TypeError(
        f"{name_of_type(type(obj))}.__float__ returned non-float "
        f"(type {name_of_type(result_type)})"
    )


@assert_tracing(True)
def _as_float(x: Any) -> float:
    """Convert to float as C functions do: strings and other non-numbers are errors."""
    with NoTracing():
        x = typeable_value(x)
        if isinstance(x, SymbolicFloat):
            return x  # type: ignore
        if isinstance(x, float):
            return float.__float__(x)
        has_float = lookup_dunder(type(x), "__float__") is not _MISSING
        if not has_float and lookup_dunder(type(x), "__index__") is _MISSING:
            raise TypeError(f"must be real number, not {name_of_type(python_type(x))}")
    if not has_float:
        return as_index(x).__float__()
    converted = invoke_dunder(x, "__float__")
    with NoTracing():
        if isinstance(converted, SymbolicFloat):
            return converted  # type: ignore
        if isinstance(converted, float):
            return float.__float__(converted)
        raise _non_float_error(x, converted)


def _is_positive(x):
    if isinstance(x, PreciseIeeeSymbolicFloat):
        return SymbolicBool(smt.not_(smt.fp_is_negative(x.var)))
    elif isinstance(x, RealBasedSymbolicFloat):
        return SymbolicBool(smt.ge(x.var, smt.real_val(0)))
    else:
        return math.copysign(1, x) == 1


def _copysign(x, y):
    x = _as_float(x)
    y = _as_float(y)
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
            is_symbolic = isinstance(x, (SymbolicIntable, SymbolicFloat))
            if not is_symbolic:
                x = deep_realize(x)
        return getattr(x, dunder)() if is_symbolic else fn(x)

    return patch


def _gcd(*integers: Any) -> int:
    if not integers:
        return 0
    a, *others = map(as_index, integers)
    for b in others:
        while b:
            a, b = b, a % b
    return abs(a)


def _isfinite(x):
    with NoTracing():
        if isinstance(x, SymbolicIntable):
            return True
    x = _as_float(x)
    with NoTracing():
        if isinstance(x, RealBasedSymbolicFloat):
            return True
        elif isinstance(x, PreciseIeeeSymbolicFloat):
            return SymbolicBool(
                smt.not_(smt.or_(smt.fp_is_nan(x.var), smt.fp_is_infinite(x.var)))
            )
        return math.isfinite(x)


def _isnan(x):
    with NoTracing():
        if isinstance(x, SymbolicIntable):
            return False
    x = _as_float(x)
    with NoTracing():
        if isinstance(x, RealBasedSymbolicFloat):
            return False
        elif isinstance(x, PreciseIeeeSymbolicFloat):
            return SymbolicBool(smt.fp_is_nan(x.var))
        return math.isnan(x)


def _isinf(x):
    with NoTracing():
        if isinstance(x, SymbolicIntable):
            return False
    x = _as_float(x)
    with NoTracing():
        if isinstance(x, RealBasedSymbolicFloat):
            return False
        elif isinstance(x, PreciseIeeeSymbolicFloat):
            return SymbolicBool(smt.fp_is_infinite(x.var))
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
