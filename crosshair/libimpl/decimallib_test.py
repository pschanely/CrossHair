import operator
from decimal import (
    BasicContext,
    Decimal,
    DivisionByZero,
    ExtendedContext,
    FloatOperation,
    Inexact,
    InvalidOperation,
    localcontext,
)

import pytest

from crosshair.core import (
    deep_realize,
    pin_to,
    proxy_for_type,
    realize,
    standalone_statespace,
)
from crosshair.libimpl.builtinslib import (
    PreciseIeeeSymbolicFloat,
    RealBasedSymbolicFloat,
)
from crosshair.libimpl.decimallib import C_DECIMAL_IS_ACTIVE
from crosshair.libimpl.decimallib import Decimal as PyDecimal
from crosshair.statespace import CONFIRMED, EXEC_ERR, POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import debug

pytestmark = pytest.mark.skipif(
    not C_DECIMAL_IS_ACTIVE,
    reason="decimal is unmodeled unless the C _decimal extension is active",
)


def test_mixed_decimal_addition() -> None:
    d1 = Decimal("1.05")
    with standalone_statespace:
        d2 = proxy_for_type(Decimal, "d2")
        debug("type(d2)", type(d2))
        d1 + d2


@pytest.mark.parametrize(
    "divide",
    [
        operator.truediv,
        BasicContext.divide,
        lambda d, f: d.remainder_near(f, context=BasicContext),
    ],
    ids=["truediv", "context_divide", "remainder_near"],
)
def test_division_by_float_is_a_type_error(space, divide):
    d = proxy_for_type(Decimal, "d")
    f = proxy_for_type(float, "f")
    with ResumedTracing():
        with pytest.raises(TypeError):
            divide(d, f)


def test_external_decimal_context() -> None:
    with localcontext(ExtendedContext):
        Decimal("43.4") / 0  # does not raise
    with pytest.raises(DivisionByZero):
        Decimal("43.4") / 0
    with pytest.raises(InvalidOperation):
        Decimal("0") / 0
    with pytest.raises(DivisionByZero):
        PyDecimal("43.4") / 0
    with standalone_statespace as space:
        with NoTracing():
            d1 = proxy_for_type(Decimal, "d1")
        if d1 == 0:
            d1 += 1
        with pytest.raises(DivisionByZero):
            d1 / 0
        with pytest.raises(InvalidOperation):
            (d1 - d1) / 0


def test_context_method_on_symbolic():
    with standalone_statespace:
        ExtendedContext.exp(proxy_for_type(Decimal, "d"))
        ExtendedContext.divide_int(Decimal(12), proxy_for_type(Decimal, "d"))
        ExtendedContext.divide_int(Decimal(12), Decimal(2))


@pytest.mark.parametrize("arg", ["-sNaN", "1.5", 7, 2.5, (1, (3, 1, 4), -2)])
def test_decimal_from_concrete_args_is_real(arg):
    with standalone_statespace:
        d = Decimal(arg)
    assert type(d) is Decimal


def test_decimal_from_tuple_with_symbolic_digit_is_modeled(space):
    digit = proxy_for_type(int, "digit")
    with ResumedTracing():
        space.add(0 <= digit)
        space.add(digit <= 9)
        d = Decimal((0, (digit,), 0))
    assert type(d) is PyDecimal


def test_context_method_on_tuple_with_symbolic_digit_is_modeled(space):
    digit = proxy_for_type(int, "digit")
    with ResumedTracing():
        space.add(0 <= digit)
        space.add(digit <= 9)
        d = ExtendedContext.create_decimal((0, [digit], 0))
    assert type(d) is PyDecimal


def test_symbolic_decimal_is_not_pinned_to_zero():
    # Regression: symbolic Decimals once collapsed to Decimal(0) (see changelog).
    def f(a: Decimal) -> Decimal:
        """post: _ == Decimal(0)"""  # FALSE -- most Decimals are nonzero
        return a

    check_states(f, POST_FAIL)


def test_symbolic_decimal_can_be_positive_infinity():
    def f(a: Decimal) -> Decimal:
        """post: _ != Decimal("Infinity")"""
        return a

    check_states(f, POST_FAIL)


def test_symbolic_decimal_can_be_negative_infinity():
    def f(a: Decimal) -> Decimal:
        """post: _ != Decimal("-Infinity")"""
        return a

    check_states(f, POST_FAIL)


def test_symbolic_decimal_coefficient_stays_symbolic(space):
    d = proxy_for_type(Decimal, "d")
    with ResumedTracing():
        coefficient = d._int
        assert space.is_possible(coefficient == "0")
        assert space.is_possible(coefficient == "7")
        assert space.is_possible(coefficient == "12345")
        assert not space.is_possible(coefficient == "")
        assert not space.is_possible(coefficient == "012")


@pytest.mark.parametrize("value", ["0", "-2", "1.5", "123.45", "-0.000", "1E+5"])
def test_symbolic_decimal_pins_in_one_pass(value):
    with standalone_statespace:
        d = proxy_for_type(Decimal, "d")
        pin_to(d, Decimal(value))
        with NoTracing():
            assert repr(d.__ch_realize__()) == repr(Decimal(value))


@pytest.mark.parametrize("method", ["sqrt", "exp", "ln", "log10"])
def test_rounding_methods_raise_flags_on_the_active_context(method):
    with standalone_statespace:
        d = proxy_for_type(Decimal, "d")
        pin_to(d, Decimal("2"))
        with localcontext() as ctx:
            ctx.clear_flags()
            result = getattr(d, method)()
            with NoTracing():
                result = deep_realize(result)
            assert ctx.flags[Inexact]
    assert repr(result) == repr(getattr(Decimal("2"), method)())


@pytest.mark.parametrize("method", ["next_plus", "next_minus"])
def test_next_methods_under_the_active_context(method):
    with standalone_statespace:
        d = proxy_for_type(Decimal, "d")
        pin_to(d, Decimal("0.5"))
        result = getattr(d, method)()
        with NoTracing():
            result = deep_realize(result)
    assert repr(result) == repr(getattr(Decimal("0.5"), method)())


@pytest.mark.parametrize(
    "spec", ["010", "000", ".03f", ".00f", ".3_f", ".,f", ",.4,f", ".f"]
)
@pytest.mark.parametrize("value", ["1.234567", "-0.5", "Infinity"])
def test_format_matches_real_decimal(value, spec):
    try:
        expected = format(Decimal(value), spec)
    except ValueError:
        expected = ValueError
    with standalone_statespace:
        try:
            actual = format(PyDecimal(value), spec)
        except ValueError:
            actual = ValueError
    assert actual == expected


def test_precision():
    d1, d2 = Decimal("3.4445"), Decimal("1.0023")
    expected = Decimal("4.45")
    assert d1 + d2 != expected
    with standalone_statespace:
        with localcontext() as ctx:
            ctx.prec = 3
            assert d1 + d2 == expected
        with localcontext() as ctx:
            ctx.prec = 1
            assert +expected == Decimal("4")


def test_symbolic_int_and_concrete_decimal_arithmetic():
    def f_left(x: int) -> Decimal:
        """
        pre: -10 <= x <= 10
        post: _ != Decimal("3.0")
        """
        return x * Decimal("1.5")

    def f_right(x: int) -> Decimal:
        """
        pre: -10 <= x <= 10
        post: _ != Decimal("3.5")
        """
        return Decimal("1.5") + x

    check_states(f_left, POST_FAIL)
    check_states(f_right, POST_FAIL)


def test_symbolic_int_and_concrete_decimal_comparisons(space):
    x = proxy_for_type(int, "x")
    b = proxy_for_type(bool, "b")
    with ResumedTracing():
        assert space.is_possible(x == Decimal("42"))
        assert space.is_possible(Decimal("42") == x)
        assert (x == Decimal("2.5")) is False
        assert (Decimal("2.5") == x) is False
        assert (x != Decimal("2.5")) is True
        assert space.is_possible((x < Decimal("2.5")) & (x == 2))
        assert not space.is_possible((x < Decimal("2.5")) & (x == 3))
        assert space.is_possible((Decimal("2.5") < x) & (x == 3))
        assert not space.is_possible((Decimal("2.5") < x) & (x == 2))
        assert space.is_possible((Decimal("2.5") > x) & (x == 2))
        assert space.is_possible((x < Decimal("-2.5")) & (x == -3))
        assert not space.is_possible((x < Decimal("-2.5")) & (x == -2))
        assert space.is_possible((x < Decimal("1e-1000000")) & (x == 0))
        assert not space.is_possible((x < Decimal("1e-1000000")) & (x == 1))
        assert (x < Decimal("Infinity")) is True
        assert (x > Decimal("-Infinity")) is True
        assert (x == Decimal("NaN")) is False
        assert (x != Decimal("NaN")) is True
        assert space.is_possible(b == Decimal("1"))
        assert space.is_possible(b == Decimal("0"))
        assert realize(b + Decimal("1.5")) in (Decimal("1.5"), Decimal("2.5"))


@pytest.mark.parametrize(
    "float_cls", [RealBasedSymbolicFloat, PreciseIeeeSymbolicFloat]
)
def test_symbolic_float_and_concrete_decimal_comparisons(space, float_cls):
    with NoTracing():
        price = float_cls("price")
    with ResumedTracing():
        assert space.is_possible(price == Decimal("2.5"))
        assert space.is_possible(Decimal("2.5") == price)
        assert (price == Decimal("0.1")) is False
        assert (price != Decimal("0.1")) is True
        assert space.is_possible((price < Decimal("0.1")) & (price == 0.0))
        assert not space.is_possible((price < Decimal("0.1")) & (price == 0.1))
        assert space.is_possible((Decimal("0.1") < price) & (price == 0.1))
        assert (price == Decimal("NaN")) is False
        assert (price != Decimal("NaN")) is True
        with pytest.raises(InvalidOperation):
            _ = price < Decimal("NaN")
        with pytest.raises(InvalidOperation):
            _ = price == Decimal("sNaN")
        with localcontext() as ctx:
            ctx.traps[FloatOperation] = True
            assert space.is_possible(price == Decimal("2.5"))
            with pytest.raises(FloatOperation):
                _ = price < Decimal("2.5")


def test_symbolic_float_equals_decimal_counterexample():
    def f(price: float) -> bool:
        """post: _"""
        return price != Decimal("2.5")

    check_states(f, POST_FAIL)


def test_symbolic_float_decimal_arithmetic_raises_type_error():
    def f(price: float):
        """post: True"""
        return price + Decimal("1.5")  # type: ignore[operator]

    def g(price: float):
        """post: True"""
        return Decimal("1.5") * price  # type: ignore[operator]

    check_states(f, EXEC_ERR)
    check_states(g, EXEC_ERR)


def test_symbolic_float_never_equals_non_dyadic_decimal():
    def f(price: float) -> bool:
        """post: _"""
        return price != Decimal("0.1")

    check_states(f, CONFIRMED)
