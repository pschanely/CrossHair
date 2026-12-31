import functools
import unicodedata
from typing import Any, Callable

from crosshair import smt
from crosshair.core import realize, register_patch, with_realized_args
from crosshair.libimpl.builtinslib import SymbolicInt, typeable_value
from crosshair.libimpl.builtinslib.strings import AnySymbolicStr
from crosshair.statespace import context_statespace
from crosshair.tracers import NoTracing
from crosshair.unicode_categories import (
    smt_decimal_value,
    smt_digit_value,
    smt_is_decimal,
    smt_is_digit,
    smt_is_numeric,
    smt_numeric_denominator,
    smt_numeric_numerator,
)

_UCD_METHOD_NAMES = (
    "lookup",
    "name",
    "decimal",
    "digit",
    "numeric",
    "category",
    "bidirectional",
    "combining",
    "east_asian_width",
    "mirrored",
    "decomposition",
    "normalize",
    "is_normalized",
)


def _int_value_extractor(
    value_fn: Callable[[smt.ExprRef], smt.ExprRef],
) -> Callable[[smt.ExprRef], SymbolicInt]:
    def extract(smt_codepoint: smt.ExprRef) -> SymbolicInt:
        with NoTracing():
            return SymbolicInt(value_fn(smt_codepoint))

    return extract


def _numeric_value(smt_codepoint: smt.ExprRef) -> float:
    with NoTracing():
        numerator = SymbolicInt(smt_numeric_numerator(smt_codepoint))
        denominator = SymbolicInt(smt_numeric_denominator(smt_codepoint))
    return numerator / float(denominator)


def _make_numeric_patch(
    fn: Callable[..., Any],
    is_match: Callable[[smt.ExprRef], smt.ExprRef],
    get_value: Callable[[smt.ExprRef], Any],
    error_message: str,
) -> Callable[..., Any]:
    def patch(*args: Any, **kwargs: Any) -> Any:
        if kwargs or len(args) not in (1, 2):
            with NoTracing():
                return fn(*args, **kwargs)
        with NoTracing():
            ch = typeable_value(args[0])
            if not isinstance(ch, AnySymbolicStr):
                return fn(realize(ch), *args[1:])
        if len(ch) != 1:
            with NoTracing():
                return fn(realize(ch), *args[1:])
        codepoint = ord(ch)  # type: ignore[arg-type]
        with NoTracing():
            space = context_statespace()
            smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
            if not space.smt_fork(is_match(smt_codepoint)):
                if len(args) == 2:
                    return args[1]
                raise ValueError(error_message)
        return get_value(smt_codepoint)

    functools.update_wrapper(patch, fn)
    return patch


_decimal = _make_numeric_patch(
    unicodedata.decimal,
    smt_is_decimal,
    _int_value_extractor(smt_decimal_value),
    "not a decimal",
)
_digit = _make_numeric_patch(
    unicodedata.digit,
    smt_is_digit,
    _int_value_extractor(smt_digit_value),
    "not a digit",
)
_numeric = _make_numeric_patch(
    unicodedata.numeric,
    smt_is_numeric,
    _numeric_value,
    "not a numeric character",
)


def make_registrations():
    register_patch(unicodedata.lookup, with_realized_args(unicodedata.lookup))
    register_patch(unicodedata.name, with_realized_args(unicodedata.name))
    register_patch(unicodedata.decimal, _decimal)
    register_patch(unicodedata.digit, _digit)
    register_patch(unicodedata.numeric, _numeric)
    # TOOD: implement this using get_unicode_categories() - should be easy:
    register_patch(unicodedata.category, with_realized_args(unicodedata.category))
    register_patch(
        unicodedata.bidirectional, with_realized_args(unicodedata.bidirectional)
    )
    register_patch(unicodedata.combining, with_realized_args(unicodedata.combining))
    register_patch(
        unicodedata.east_asian_width, with_realized_args(unicodedata.east_asian_width)
    )
    register_patch(unicodedata.mirrored, with_realized_args(unicodedata.mirrored))
    register_patch(
        unicodedata.decomposition, with_realized_args(unicodedata.decomposition)
    )
    register_patch(unicodedata.normalize, with_realized_args(unicodedata.normalize))
    register_patch(
        unicodedata.is_normalized, with_realized_args(unicodedata.is_normalized)
    )
    for method_name in _UCD_METHOD_NAMES:
        method = getattr(unicodedata.UCD, method_name)
        register_patch(method, with_realized_args(method))
