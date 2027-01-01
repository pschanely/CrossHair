# -*- coding: utf-8 -*-

import ast
import collections.abc
import copy
import dataclasses
import enum
import functools
import inspect
import io
import math
import operator
import sys
import types
from array import array
from decimal import Decimal
from fractions import Fraction
from numbers import Integral
from typing import (
    Callable,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    List,
    Literal,
    Optional,
    Protocol,
    Set,
    SupportsAbs,
    SupportsBytes,
    SupportsFloat,
    SupportsInt,
    SupportsRound,
    Tuple,
    Type,
    TypeVar,
    Union,
    runtime_checkable,
)
from unittest.mock import Mock, patch

import pytest
import typing_extensions

from crosshair import smt
from crosshair.behavior_compare import compare_returns, summarize_execution
from crosshair.core import (
    deep_realize,
    pin_to,
    proxy_for_type,
    realize,
    smt_for_python_eq,
    smt_for_unification,
    standalone_statespace,
)
from crosshair.dynamic_typing import origin_of
from crosshair.libimpl.builtinslib import (
    _INT_TO_FLOAT_OVERFLOW_BOUNDARY,
    ModelingDirector,
    PreciseIeeeSymbolicFloat,
    RealBasedSymbolicFloat,
    SymbolicBool,
    SymbolicBoundedInt,
    SymbolicInt,
    crosshair_types_for_python_type,
    smt_not,
)
from crosshair.libimpl.builtinslib.byteslike import SymbolicByteArray, SymbolicBytes
from crosshair.libimpl.builtinslib.objects import SymbolicType
from crosshair.libimpl.builtinslib.strings import LazyIntSymbolicStr
from crosshair.options import AnalysisOptionSet
from crosshair.statespace import (
    CANNOT_CONFIRM,
    CONFIRMED,
    EXEC_ERR,
    POST_FAIL,
    MessageType,
    StateSpace,
)
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import (
    CrossHairInternal,
    CrosshairUnsupported,
    CrossHairValue,
    IgnoreAttempt,
)


class Color(enum.Enum):
    RED = 0
    BLUE = 1
    GREEN = 2


INF = float("inf")
NAN = float("nan")


def test_names_imported_by_hypothesis_crosshair():
    from crosshair.libimpl.builtinslib import (  # noqa: F401
        LazyIntSymbolicStr,
        SymbolicBoundedIntTuple,
    )


def test_crosshair_types_for_python_type() -> None:
    assert SymbolicInt in [t for t, _ in crosshair_types_for_python_type(int)]
    assert crosshair_types_for_python_type(Color) == ()


@pytest.mark.parametrize("fn,decider", [(all, False), (any, True)])
def test_all_and_any_stop_at_deciding_item(space, fn, decider):
    x = proxy_for_type(bool, "x")
    with ResumedTracing():
        space.add(x == decider)
        items = iter([x, not decider, not decider])
        assert fn(items) == decider
        assert len(list(items)) == 2


def test_all_guards_later_conditions():
    def f(xs: List[int]) -> bool:
        """post: True"""

        def conditions():
            yield len(xs) > 0
            yield xs[0] > 0

        return all(conditions())

    check_states(f, CONFIRMED)


@pytest.mark.parametrize("fn", [all, any])
@pytest.mark.parametrize("container", [list, tuple])
def test_all_and_any_do_not_fork_on_sequences(space, fn, container):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        result = fn(container([x > 0, x > 10]))
    assert isinstance(result, SymbolicBool)
    assert space.is_possible(result)
    with ResumedTracing():
        assert space.is_possible(not result)


def test_isinstance():
    with standalone_statespace:
        with NoTracing():
            f = RealBasedSymbolicFloat("f")
        assert isinstance(f, float)
        assert not isinstance(f, int)


def test_isinstance_uses_custom_instance_checks(space):
    class Meta(type):
        def __instancecheck__(cls, instance):
            return instance == 42

    class Answer(metaclass=Meta):
        pass

    @runtime_checkable
    class HasName(Protocol):
        name: str

    class Named:
        def __init__(self):
            self.name = "x"

    with ResumedTracing():
        assert isinstance(Mock(spec=Color), Color)
        assert isinstance(42, Answer)
        assert not isinstance(41, Answer)
        assert isinstance(42, (str, Answer))
        assert isinstance(Named(), HasName)
        assert not isinstance(object(), HasName)


def test_smtfloat_like_a_float():
    with standalone_statespace:
        with NoTracing():
            f1 = RealBasedSymbolicFloat("f")
        f2 = type(f1)(12)
        with NoTracing():
            assert isinstance(f2, float)
            assert f2 == 12.0


def test_bool_simple_conditional_fail() -> None:
    def f(a: bool, b: bool) -> bool:
        """post: _ == a"""
        return True if a else b

    check_states(f, POST_FAIL)


def test_bool_simple_conditional_ok() -> None:
    def f(a: bool, b: bool) -> bool:
        """post: _ == a or b"""
        return True if a else b

    check_states(f, CONFIRMED)


def test_bool_ors_fail() -> None:
    def f(a: bool, b: bool, c: bool, d: bool) -> bool:
        """post: _ == (a ^ b) or (c ^ d)"""
        return a or b or c or d

    check_states(f, POST_FAIL)


def test_bool_ors() -> None:
    def f(a: bool, b: bool, c: bool, d: bool) -> bool:
        """
        pre: (not a) and (not d)
        post: _ == (a ^ b) or (c ^ d)
        """
        return a or b or c or d

    check_states(f, CONFIRMED)


def test_bool_as_numbers(space: StateSpace) -> None:
    a = proxy_for_type(bool, "a")
    b = proxy_for_type(bool, "b")
    with ResumedTracing():
        result = (a * b) + True
        assert space.is_possible(result == 1)
        assert space.is_possible(result == 2)
        assert not space.is_possible(result == 0)
        assert not space.is_possible(result == 3)


@pytest.mark.parametrize("seq", [b"ab", "ab", [1], (1,)])
def test_bool_repeats_concrete_sequence(space, seq) -> None:
    b = proxy_for_type(bool, "b")
    with ResumedTracing():
        repeated = seq * b
        assert repeated == (seq if b else seq[:0])


def test_int___floordiv___ok() -> None:
    for n_val in (5, -5):
        for d_val in (5, 3, -3, -5):
            with standalone_statespace as space:
                n = proxy_for_type(int, "n")
                d = proxy_for_type(int, "d")
                with ResumedTracing():
                    space.add(n == n_val)
                    space.add(d == d_val)
                    q1 = n // d
                    q2 = int(n) // int(d)
                assert realize(q1 == q2)


def test_number_simple_compare_ok(space: StateSpace) -> None:
    i_list = proxy_for_type(List[int], "i_list")
    with ResumedTracing():
        space.add(len(i_list) > 10)
        cond = 9 < len(i_list[1:])
    assert isinstance(cond, CrossHairValue)
    assert realize(cond) is True


def test_number_promotion_compare_ok(space: StateSpace) -> None:
    i = proxy_for_type(int, "i")
    f = proxy_for_type(float, "f")
    with ResumedTracing():
        space.add(i == 7)
        space.add(f == 7.0)
        cond = i == f and f >= i and i >= f
    assert isinstance(cond, CrossHairValue)
    assert realize(cond) is True


def test_numeric_promotions(space) -> None:
    b = proxy_for_type(bool, "b")
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        assert space.is_possible(
            (b + 100 == 101) & (b + 3.5 == 4.5) & (i + 3.5 == 13.5)
        )


def test_float_as_bool() -> None:
    def f(x: float, y: float):
        """
        pre: math.isfinite(x) and math.isfinite(y)
        post: _ == x or _ == y
        """
        return x or y

    check_states(f, CONFIRMED)


def test_int_beyond_digit_limit(space, small_int_str_digit_limit):
    value = 10**700 + 123
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        assert space.is_possible(x < value)
        space.add(x == value)
        assert realize(x) == value


def test_int_reverse_operators() -> None:
    def f(i: int) -> float:
        """
        pre: i != 0
        post: _ != 1
        """
        return (1 + i) + (1 - i) + (1 / i)

    check_states(f, POST_FAIL)


def test_int_constant_bounds_tracking(space: StateSpace) -> None:
    x = proxy_for_type(int, "x")
    with patch(
        "crosshair.statespace.StateSpace.choose_possible", return_value=False
    ) as mock_solver:
        with ResumedTracing():
            assert mock_solver.call_count == 0
            if x < 5:
                assert False, "Should be unreachable"
            assert mock_solver.call_count == 1
            if x < 4:
                assert False, "Should be unreachable"
            assert mock_solver.call_count == 1
            if x > 20:
                assert False, "Should be unreachable"
            assert mock_solver.call_count == 2
            neg_x = -x
            if neg_x < -30:
                assert False, "Should be unreachable"
            assert mock_solver.call_count == 2
            abs_neg_x = abs(neg_x)
    with ResumedTracing():
        assert space.is_possible(neg_x == -5)
        assert not space.is_possible(neg_x == -4)
        assert space.is_possible(abs_neg_x == 5)
        assert not space.is_possible(abs_neg_x == 21)
        assert not space.is_possible(abs_neg_x != x)


@pytest.mark.demo
def test_int___add___method():
    def f(a: int, b: int) -> int:
        """
        Can the sum of two consecutive integers be 37?

        pre: a + 1 == b
        post: _ != 37
        """
        return a + b

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_int___mod___method():
    def f(a: int) -> int:
        """
        Can the last digit of a given large number be 3?

        pre: a > 1234
        post: _ != 3
        """
        return a % 10

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_int___mul___method():
    def f(a: int, b: int) -> int:
        """
        Can we multiply two integers and return 42?

        NOTE: Although this example works, nonlinear integer arithmetic can not
        always be effectively reasoned about.

        pre: a > b > 1
        post: _ != 42
        """
        return a * b

    check_states(f, POST_FAIL)


@pytest.mark.demo("yellow")
def test_int___pow___method():
    def f(a: int) -> int:
        """
        Can the given integer, cubed, equal 343?

        NOTE: Although this example works, nonlinear integer arithmetic can not
        always be effectively reasoned about. This is particularly true when
        the exponent is symbolic.


        post: _ != 343
        """
        return a**3

    check_states(f, POST_FAIL)


def test_int___pow___nonpositive_exponent():
    # symbolic int ** int used smt.to_int, which truncated a negative-exponent
    # (float) result to 0 and mis-solved 0**0 as 0.
    with standalone_statespace as space:
        with NoTracing():
            base = SymbolicInt("base")
            exp = SymbolicInt("exp")
        space.add(base == 3)
        space.add(exp == -2)
        assert deep_realize(base**exp) == 3**-2  # a float, not 0
        assert deep_realize(base**-2) == 3**-2  # concrete exponent
    with standalone_statespace as space:
        with NoTracing():
            base = SymbolicInt("base")
            exp = SymbolicInt("exp")
        space.add(base == 0)
        space.add(exp == 0)
        assert deep_realize(base**exp) == 1  # 0**0 == 1, not 0


def test_int___pow___zero_exponent_keeps_base_symbolic():
    with standalone_statespace as space:
        with NoTracing():
            base = SymbolicInt("base")
        result = base**0
        with NoTracing():
            assert result == 1
        # x ** 0 is 1 for every x, so the base need not be realized.
        assert space.is_possible(base == 5)
        assert space.is_possible(base == 7)


def test_int___pow___large_exponent_realizes():
    # z3 leaves ToInt(x**y) unevaluated above its max_degree cap; realization
    # refolds it rather than returning None.
    with standalone_statespace as space:
        with NoTracing():
            base = SymbolicInt("base")
            exp = SymbolicInt("exp")
        space.add(base == 392)
        space.add(exp == 215)
        assert deep_realize(base**exp) == 392**215


def test_int___pow___astronomical_exponent_is_unsupported():
    with standalone_statespace as space:
        with NoTracing():
            base = SymbolicInt("base")
            exp = SymbolicInt("exp")
        space.add(base == 2)
        space.add(exp == 5_000_000)
        with pytest.raises(CrosshairUnsupported):
            deep_realize(base**exp)


def test_int_eq_ieee_negative_zero():
    # Regression for the unsound `sampled_from([0, 0.0])` uniqueness bug: when an
    # int is compared against a PreciseIeeeSymbolicFloat, the comparison must use
    # IEEE equality. z3's structural fp equality treats +0.0 and -0.0 as distinct,
    # which made CrossHair believe 0 and -0.0 were unequal.
    with standalone_statespace as space:
        with NoTracing():
            space.extra(ModelingDirector).global_representations[float] = (
                PreciseIeeeSymbolicFloat
            )
            zero_int = SymbolicInt("zero_int")
            neg_zero = PreciseIeeeSymbolicFloat(
                smt.fp_val(-0.0, PreciseIeeeSymbolicFloat._ch_smt_sort())
            )
        with ResumedTracing():
            space.add(zero_int == 0)
            assert zero_int == neg_zero
            assert not (zero_int != neg_zero)
            # ... and the reflected operand order:
            assert neg_zero == zero_int
            assert not (neg_zero != zero_int)


@pytest.mark.parametrize(
    "value, overflows",
    [
        (_INT_TO_FLOAT_OVERFLOW_BOUNDARY - 1, False),
        (_INT_TO_FLOAT_OVERFLOW_BOUNDARY, True),
        (-_INT_TO_FLOAT_OVERFLOW_BOUNDARY + 1, False),
        (-_INT_TO_FLOAT_OVERFLOW_BOUNDARY, True),
    ],
)
def test_ieee_int_to_float_overflow_boundary(space, value, overflows):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    x = SymbolicInt("x")
    with ResumedTracing():
        space.add(x == value)
        if overflows:
            with pytest.raises(OverflowError, match="int too large to convert"):
                x + 0.0
        else:
            assert realize(x + 0.0) == float(value)


@pytest.mark.parametrize(
    "int_value",
    [-(1 << 1100), -(2**53 + 1), 0, 2**53 + 1, 1 << 1100],
)
@pytest.mark.parametrize(
    "float_value",
    [-math.inf, -sys.float_info.max, -0.0, 0.0, sys.float_info.max, math.inf, math.nan],
    ids=repr,
)
@pytest.mark.parametrize(
    "op", [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge]
)
def test_ieee_int_float_comparisons_are_exact(space, int_value, float_value, op):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    symbolic_int = SymbolicInt("symbolic_int")
    symbolic_float = PreciseIeeeSymbolicFloat(
        smt.fp_val(float_value, PreciseIeeeSymbolicFloat._ch_smt_sort())
    )
    with ResumedTracing():
        space.add(symbolic_int == int_value)
        assert bool(op(symbolic_int, symbolic_float)) is op(int_value, float_value)
        assert bool(op(symbolic_int, float_value)) is op(int_value, float_value)
        assert bool(op(symbolic_float, symbolic_int)) is op(float_value, int_value)
        assert bool(op(int_value, symbolic_float)) is op(int_value, float_value)
        assert bool(op(symbolic_float, int_value)) is op(float_value, int_value)


def test_ieee_huge_int_pow_raises_overflow(space):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    exponent = SymbolicInt("exponent")
    with ResumedTracing():
        space.add(exponent == 1 << 1100)
    with (
        ResumedTracing(),
        pytest.raises(OverflowError, match="int too large to convert"),
    ):
        operator.pow(-0.0, exponent)


@pytest.mark.parametrize(
    "numerator, denominator",
    [
        (1 << 1100, 3),
        (_INT_TO_FLOAT_OVERFLOW_BOUNDARY * 3, 3),
        (_INT_TO_FLOAT_OVERFLOW_BOUNDARY * 3 - 1, 3),
        (_INT_TO_FLOAT_OVERFLOW_BOUNDARY * 3, -3),
        (-_INT_TO_FLOAT_OVERFLOW_BOUNDARY * 3 + 1, -3),
        (3, 1 << 1100),
        (-3, 1 << 1100),
        (1 << 1100, 0),
        (0, -3),
        (True, 1 << 1100),
        (-(1 << 1100), True),
        (True, True),
    ],
)
def test_ieee_int_truediv_converts_result(space, numerator, denominator):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    symbolic_numerator = _pin_symbolic_to(space, "numerator", numerator)
    symbolic_denominator = _pin_symbolic_to(space, "denominator", denominator)
    with ResumedTracing():
        actual = _outcome(
            lambda: deep_realize(symbolic_numerator / symbolic_denominator)
        )
    assert actual == _outcome(lambda: numerator / denominator)


def test_ieee_smt_comparisons():
    def is_true(expr):
        return not smt.Solver().is_sat(smt.not_(expr))

    def is_false(expr):
        return not smt.Solver().is_sat(expr)

    smt_ops = PreciseIeeeSymbolicFloat._smt_binops
    sort = PreciseIeeeSymbolicFloat._ch_smt_sort()
    pos_zero = smt.fp_val(0.0, sort)
    neg_zero = smt.fp_val(-0.0, sort)
    nan = smt.fp_nan(sort)
    one = smt.fp_val(1.0, sort)
    assert is_true(smt_ops[operator.eq](pos_zero, neg_zero))
    assert is_false(smt_ops[operator.ne](pos_zero, neg_zero))
    assert is_false(smt_ops[operator.eq](nan, nan))
    assert is_true(smt_ops[operator.ne](nan, nan))
    assert is_true(smt_ops[operator.le](pos_zero, neg_zero))
    assert is_true(smt_ops[operator.ge](pos_zero, neg_zero))
    assert is_false(smt_ops[operator.lt](pos_zero, neg_zero))
    assert is_false(smt_ops[operator.gt](pos_zero, neg_zero))
    for op in (operator.le, operator.ge, operator.lt, operator.gt):
        assert is_false(smt_ops[op](nan, nan))
        assert is_false(smt_ops[op](nan, one))


def test_ieee_abs_is_never_negative(space):
    with NoTracing():
        x = PreciseIeeeSymbolicFloat("x")
    with ResumedTracing():
        magnitude = abs(x)
    assert not space.is_possible(smt.fp_is_negative(magnitude.var))


@pytest.mark.parametrize(
    "low,high,abs_low,abs_high",
    [(None, 5, 0, None), (-7, 3, 0, 7), (-9, -2, 2, 9), (1, None, 1, None)],
)
def test_bounded_int_abs_bounds(space, low, high, abs_low, abs_high):
    with NoTracing():
        x = SymbolicBoundedInt("x", int, low, high)
    with ResumedTracing():
        magnitude = abs(x)
    assert magnitude._ch_minimum == abs_low
    assert magnitude._ch_maximum == abs_high


@pytest.mark.demo
def test_int___sub___method():
    def f(a: int) -> int:
        """
        Can we subtract from 42 and get something larger?

        post: _ <= 42
        """
        return 42 - a

    check_states(f, POST_FAIL)


def test_int___rsub__(space) -> None:
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        assert space.is_possible(1 - i == 42)


@pytest.mark.demo
def test_int___floordiv___method() -> None:
    def f(a: int, b: int) -> int:
        """
        Can the average of two integers equal either one?

        pre: a < b
        post: a < _ < b
        """
        return (a + b) // 2

    check_states(f, POST_FAIL)


def test_int___floordiv___bounds() -> None:
    def f(a: int, b: int) -> int:
        """
        pre: a < b
        post: a <= _ < b
        """
        return (a + b) // 2

    check_states(f, CONFIRMED)


def test_int_bitwise_fail() -> None:
    def f(a: int, b: int) -> int:
        """
        pre: 0 <= a <= 3
        pre: 0 <= b <= 3
        post: _ < 7
        """
        return (a << 1) ^ b

    check_states(f, POST_FAIL)


def test_int_bitwise_ok() -> None:
    def f(a: int, b: int) -> int:
        """
        pre: 0 <= a <= 3
        pre: 0 <= b <= 3
        post: _ <= 7
        """
        return (a << 1) ^ b

    check_states(f, CONFIRMED)


@pytest.mark.demo
def test_int___truediv___method() -> None:
    def f(a: int, b: int) -> float:
        """
        Can we find an integer that is half as large as another?

        pre: b != 0
        post: _ != 0.5
        """
        return a / b

    check_states(f, POST_FAIL)


def test_trunc_fail() -> None:
    def f(n: float) -> int:
        """
        pre: math.isfinite(n)
        pre: n > 100
        post: _ < n
        """
        return math.trunc(n)

    check_states(f, POST_FAIL)


def test_round_fail() -> None:
    def f(n1: int, n2: int) -> Tuple[int, int]:
        """
        pre: n1 < n2
        post: _[0] < _[1] # because we round towards even
        """
        return (round(n1 + 0.5), round(n2 + 0.5))

    check_states(f, POST_FAIL)


def test_round_unknown() -> None:
    def f(num: float, ndigits: Optional[int]) -> float:
        """
        pre: math.isfinite(num)
        post: isinstance(_, int) == (ndigits is None)
        """
        return round(num, ndigits)

    check_states(f, CANNOT_CONFIRM)


def test_mismatched_types(space) -> None:
    x = proxy_for_type(float, "x")
    with ResumedTracing(), pytest.raises(TypeError, match="unsupported operand type"):
        x + []  # type: ignore


def test_bool_bitwise_negation(space: StateSpace) -> None:
    symbool = proxy_for_type(bool, "symbool")
    with ResumedTracing():
        neg_symbool = ~symbool
        assert space.is_possible(neg_symbool == -2)  # if symbool is True
        assert space.is_possible(neg_symbool == -1)  # if symbool is False

        assert space.is_possible(symbool)
        assert space.is_possible(symbool == False)  # noqa: E712

        space.add(symbool)
        assert not space.is_possible(neg_symbool == 1)


@pytest.mark.parametrize("op", (operator.and_, operator.or_, operator.xor))
def test_symbolic_bool_logic_stays_symbolic(space: StateSpace, op) -> None:
    # `&`, `|`, `^` between two symbolic bools must stay symbolic rather than
    # realizing (and thereby pinning) the operands.  Previously these promoted
    # the bools to ints and fell through to the integer-bitwise handlers, which
    # realize because z3's Int sort has no bitwise operators.
    a = proxy_for_type(bool, "a")
    b = proxy_for_type(bool, "b")
    with ResumedTracing():
        result = op(a, b)
        # Neither operand was pinned by the operation:
        assert space.is_possible(a)
        assert space.is_possible(smt_not(a))
        assert space.is_possible(b)
        assert space.is_possible(smt_not(b))
        # ...and the result can still go either way:
        assert space.is_possible(result)
        assert space.is_possible(smt_not(result))


@pytest.mark.parametrize("op", (operator.and_, operator.or_, operator.xor))
@pytest.mark.parametrize("bv", (False, True))
@pytest.mark.parametrize("av", (False, True))
def test_symbolic_bool_logic_truth_table(space: StateSpace, op, av, bv) -> None:
    a = proxy_for_type(bool, "a")
    b = proxy_for_type(bool, "b")
    with ResumedTracing():
        result = op(a, b)
        space.add(a if av else smt_not(a))
        space.add(b if bv else smt_not(b))
        assert bool(result) == op(av, bv)


def test_float_from_hex(space: StateSpace) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == "0x3.a7p10")
        v = float.fromhex(s)
    assert realize(v == 3740.0)


def test_int_from_byte_iterator(space) -> None:
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 2)
        number = int.from_bytes(iter(byts), byteorder="little")
        assert space.is_possible(number == 5)


def test_int_nonlinear() -> None:
    def make_bigger(x: int, e: int) -> float:
        """
        pre: e > 1
        post: __return__ !=  592704
        """
        # Expenentation is not SMT-solvable. (z3 gives unsat for this)
        # But CrossHair gracefully falls back to realized values, yielding
        # the counterexample of: 84 ** 3
        return x**e

    check_states(make_bigger, POST_FAIL)


@pytest.mark.demo
def test_int___str___method() -> None:
    def f(x: int) -> str:
        """
        Can any input make this function return the string "321"?

        post: _ != "321"
        """
        return str(x)

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_int___repr___method() -> None:
    def f(x: int) -> str:
        """
        Can any input make this function return the string "321"?

        post: _ != '321'
        """
        return repr(x)

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("b", (False, 1, -2.0, NAN, INF, -INF))
@pytest.mark.parametrize("op", (operator.lt, operator.eq, operator.add, operator.mul))
def test_bool_ops(b, op):
    with standalone_statespace as space:
        with NoTracing():
            a = SymbolicBool("a")
        space.add(a)
        symbolic_ret = summarize_execution(lambda: op(a, b))
        concrete_ret = summarize_execution(lambda: op(realize(a), b), detach_path=False)
        assert symbolic_ret == concrete_ret


@pytest.mark.parametrize("b", (False, 1, -2.0, NAN, INF, -INF))
@pytest.mark.parametrize(
    "op",
    (operator.lt, operator.eq, operator.add, operator.mul, operator.eq, operator.ne),
)
def test_float_ops(b, op):
    with standalone_statespace as space:
        with NoTracing():
            a = space.extra(ModelingDirector).choose(float)("a")
        space.add(a < 0)
        symbolic_ret = summarize_execution(lambda: op(a, b))
        concrete_ret = summarize_execution(lambda: op(realize(a), b), detach_path=False)
        assert symbolic_ret == concrete_ret


def test_int_from_str():
    def f(a: str) -> int:
        """
        post: _ != 7
        raises: ValueError
        """
        return int(a)

    check_states(f, POST_FAIL)


def test_int_from_signed_str_with_base(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == "-11")
        assert int(s, 2) == -3
        assert int(s) == -11


def test_int_from_str_with_bases(space):
    i = proxy_for_type(int, "i")
    s_11 = proxy_for_type(str, "s_11")
    s_a = proxy_for_type(str, "s_a")
    with ResumedTracing():
        space.add(len(s_11) == 2)
        space.add(s_11 == "11")
        space.add(len(s_a) == 1)
        space.add(s_a == "a")
        assert int(s_11, 4) == 5
        assert int(s_11, 16) == 17
        assert int(s_11, 36) == 37
        assert int(s_11, 0) == 11
        assert int(s_a, 16) == 10
        with pytest.raises(TypeError):
            assert int(s_a, base=2.5)
        with pytest.raises(TypeError):
            int(i, base="foo")


class _HasInt:
    def __init__(self, value):
        self.value = value

    def __int__(self):
        return self.value


class _HasIndex:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


class _IntWithOverride(int):
    def __new__(cls, value):
        self = super().__new__(cls, 0)
        self.value = value
        return self

    def __int__(self):
        return self.value


class _StrWithInt(str):
    def __new__(cls, value):
        self = super().__new__(cls, "0")
        self.value = value
        return self

    def __int__(self):
        return self.value


_INT_CONVERTIBLE_TYPES = [_HasInt, _HasIndex, _IntWithOverride, _StrWithInt]


@pytest.mark.parametrize("cls", _INT_CONVERTIBLE_TYPES)
def test_int_of_user_defined_class_stays_symbolic(space, cls):
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        converted = int(cls(i))
        assert space.is_possible(converted == 5)
        assert space.is_possible(converted == 6)
        assert not space.is_possible(converted != i)


@pytest.mark.parametrize("cls", _INT_CONVERTIBLE_TYPES)
def test_int_of_user_defined_class_with_symbolic_bool(space, cls):
    b = proxy_for_type(bool, "b")
    with ResumedTracing():
        converted = int(cls(b))
        assert space.is_possible(converted == 0)
        assert space.is_possible(converted == 1)
        assert type(converted) is int


@pytest.mark.parametrize("value", ["5", 5.0, None])
@pytest.mark.parametrize("cls", _INT_CONVERTIBLE_TYPES)
def test_int_of_user_defined_class_rejects_non_ints(space, cls, value):
    symbolic = proxy_for_type(type(value), "symbolic")
    with ResumedTracing():
        with pytest.raises(TypeError):
            int(cls(value))
        with pytest.raises(TypeError):
            int(cls(symbolic))


def test_int_of_user_defined_class_with_base(space):
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        with pytest.raises(TypeError):
            int(_HasInt(i), 10)


def test_int_calls_user_defined_method_once(space):
    class Counter:
        calls = 0

        def __int__(self):
            self.calls += 1
            return self.calls

    with ResumedTracing():
        counter = Counter()
        assert int(counter) == 1
        assert int(counter) == 2


def test_int_uses_method_from_the_type(space):
    with ResumedTracing():
        obj = _HasInt(1)
        obj.__int__ = lambda: 2
        assert int(obj) == 1


def test_int_of_user_defined_class_finds_counterexample():
    def f(cents: int) -> bool:
        """post: _"""
        return int(_HasInt(cents // 100)) != 1234

    check_states(f, POST_FAIL)


def test_easy_float_from_str():
    def f(a: str) -> float:
        """
        post: _ != 0.0
        raises: ValueError
        """
        return float(a)

    check_states(
        f,
        MessageType.POST_FAIL,
        AnalysisOptionSet(max_iterations=100),
    )


def test_float_from_three_digit_str():
    with standalone_statespace as space:
        with NoTracing():
            codepoints = [
                proxy_for_type(int, "xat0"),
                proxy_for_type(int, "xat1"),
                proxy_for_type(int, "xat2"),
            ]
            x = LazyIntSymbolicStr(codepoints)
        for point in codepoints:
            space.add(point >= ord("0"))
            space.add(point <= ord("9"))
        asfloat = float(x)
        assert space.is_possible(asfloat <= 999)
        assert not space.is_possible(asfloat > 999)
        assert space.is_possible(asfloat == 0)  # (because "000" is a valid float)
        assert not space.is_possible(asfloat == 500.5)


@pytest.mark.parametrize("literal", ["6.81", "0.12345678901234567", "-0.0", "5."])
def test_ieee_float_from_str(space, literal):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == literal)
        ret = realize(float(s))
    assert repr(ret) == repr(float(literal))


@pytest.mark.parametrize(
    "float_type", [RealBasedSymbolicFloat, PreciseIeeeSymbolicFloat]
)
def test_float_from_decimal_str_stays_symbolic(space, float_type):
    space.extra(ModelingDirector).global_representations[float] = float_type
    digit = proxy_for_type(int, "digit")
    s = LazyIntSymbolicStr([ord("6"), ord("."), ord("8"), digit])
    with ResumedTracing():
        space.add(digit >= ord("0"))
        space.add(digit <= ord("9"))
        ret = float(s)
        assert space.is_possible(ret == 6.81)
        assert space.is_possible(ret != 6.81)


def test_compile_realizes_symbolic_source():
    # compile() (hence ast.parse) rejected a symbolic source with a TypeError
    # instead of realizing it.
    with standalone_statespace as space:
        with NoTracing():
            codepoints = [proxy_for_type(int, f"c{i}") for i in range(3)]
            src = LazyIntSymbolicStr(codepoints)
        for point, char in zip(codepoints, "1+2"):
            space.add(point == ord(char))
        code = compile(src, "<test>", "eval")
        tree = ast.parse(src, "<test>", "eval")
        with NoTracing():
            assert eval(code) == 3
            assert ast.dump(tree) == ast.dump(ast.parse("1+2", "<test>", "eval"))


@pytest.mark.demo("yellow")
def test_float___pow___operator():
    def f(a: float) -> float:
        """
        Can the given float, cubed, equal 0.125?

        NOTE: Although this example works, nonlinear arithmetic is quite difficult
        to reason about in most cases.

        post: _ != 0.125
        """
        return a**3

    check_states(f, POST_FAIL)


def test_int_bitwise_find_negative_input(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x < 0)
        assert space.is_possible((x & 255) == 7)


@pytest.mark.parametrize("shift", [operator.lshift, operator.rshift])
@pytest.mark.parametrize("value", [0, 1, 12, -1, -12, -16])
@pytest.mark.parametrize("count", [0, 1, 4, 5, 20_000])
def test_int_shift_matches_concrete(space, shift, value, count):
    x = proxy_for_type(int, "x")
    n = proxy_for_type(int, "n")
    with ResumedTracing():
        space.add(x == value)
        space.add(n == count)
        expected = shift(value, count)
        assert shift(x, count) == expected
        assert shift(value, n) == expected
        assert shift(x, n) == expected


@pytest.mark.parametrize("shift", [operator.lshift, operator.rshift])
def test_int_shift_by_negative_count(space, shift):
    x = proxy_for_type(int, "x")
    n = proxy_for_type(int, "n")
    with ResumedTracing():
        space.add(n < 0)
        with pytest.raises(ValueError, match="^negative shift count$"):
            shift(x, n)


@pytest.mark.parametrize("negative", [False, True])
def test_int___rshift___by_huge_count(space, negative):
    x = proxy_for_type(int, "x")
    n = proxy_for_type(int, "n")
    with ResumedTracing():
        space.add((x < 0) == negative)
        space.add(n > 2**40)
        expected = -1 if negative else 0
        assert (-5 if negative else 5) >> n == expected
        assert x >> n == expected


def test_int___rshift___by_huge_count_keeps_value_symbolic(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        x >> 2**40
        assert space.is_possible(x == 3)
        assert space.is_possible(x == -3)


def test_int___rshift___of_wide_int(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x >= 1 << 20_000)
        assert space.is_possible(x >> 10_000 == 1 << 10_001)
        assert x >> 2**40 == 0


def test_int___rshift___by_large_count_finds_wide_input():
    def f(x: int) -> bool:
        """
        post: _
        """
        return x >> 20_000 != 3

    check_states(f, POST_FAIL)


def test_int___lshift___by_large_count_keeps_value_symbolic(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        assert space.is_possible(x << 20_000 > 0)
        assert space.is_possible(x << 20_000 < 0)


def test_int___lshift___by_huge_count(space):
    x = proxy_for_type(int, "x")
    y = proxy_for_type(int, "y")
    with ResumedTracing():
        space.add(x == 0)
        assert x << 2**70 == 0
        space.add(y > 0)
        with pytest.raises(OverflowError):
            y << 2**70


@pytest.mark.parametrize("val", [-256, 2**16] + list(range(-4, 9, 2)))
def test_int_bit_length(val):
    with standalone_statespace as space:
        x = proxy_for_type(int, "x")
        space.add(x == val)
        assert realize(x.bit_length()) == val.bit_length()


@pytest.mark.parametrize(
    "val", [-256, -(2**15), 2**9, 2**15 - 1] + list(range(-4, 9, 3))
)
def test_int_to_bytes(val):
    with standalone_statespace as space:
        x = proxy_for_type(int, "x")
        space.add(x == val)
        assert realize(x.to_bytes(2, "big", signed=True)) == val.to_bytes(
            2, "big", signed=True
        )


@pytest.mark.skipif(
    sys.version_info < (3, 11), reason="length/byteorder optional only in 3.11+"
)
def test_int_to_bytes_optional_args():
    with standalone_statespace as space:
        x = proxy_for_type(int, "x")
        space.add(x == 5)
        assert realize(x.to_bytes()) == (5).to_bytes()
        assert realize(x.to_bytes(length=2)) == (5).to_bytes(length=2)


@pytest.mark.parametrize(
    "float_type", [RealBasedSymbolicFloat, PreciseIeeeSymbolicFloat]
)
@pytest.mark.parametrize(
    "base,exp",
    [(9.0, 0.5), (-8.0, 1 / 3), (0.5, math.inf), (-2.0, math.inf), (2.0, -3.0)],
)
def test_float___pow___symbolic_base(space, float_type, base, exp):
    space.extra(ModelingDirector).global_representations[float] = float_type
    x = float_type("x")
    with ResumedTracing():
        space.add(x == base)
        result = x**exp
    assert realize(result) == base**exp


@pytest.mark.parametrize(
    "float_type", [RealBasedSymbolicFloat, PreciseIeeeSymbolicFloat]
)
@pytest.mark.parametrize("base,exp", [(9.0, 0.5), (-8.0, 1 / 3), (2.0, -3.0)])
def test_float___pow___symbolic_exponent(space, float_type, base, exp):
    space.extra(ModelingDirector).global_representations[float] = float_type
    y = float_type("y")
    with ResumedTracing():
        space.add(y == exp)
        result = base**y
    assert realize(result) == base**exp


@pytest.mark.parametrize(
    "float_type", [RealBasedSymbolicFloat, PreciseIeeeSymbolicFloat]
)
def test_int___pow___negative_base_fractional_exponent(space, float_type):
    space.extra(ModelingDirector).global_representations[float] = float_type
    b = SymbolicInt("b")
    e = float_type("e")
    with ResumedTracing():
        space.add(b == -1)
        space.add(e == -1.4375)
        result = b**e
    assert realize(result) == (-1) ** -1.4375


def test_float___pow___overflow(space):
    x = RealBasedSymbolicFloat("x")
    with ResumedTracing():
        space.add(x == 1e200)
        with pytest.raises(OverflowError):
            x**2.5


def test_float_realization_is_consistent_with_float_arithmetic(space):
    x = RealBasedSymbolicFloat("x")
    with ResumedTracing():
        space.add(0.66 < x)
        space.add(x < 0.67)
        assert compare_returns(lambda n, d: n % d, 1.0, x)


def test_float_realization_without_float_representation(space):
    x = RealBasedSymbolicFloat("x")
    with ResumedTracing():
        space.add(x * 3 == 1)
        assert realize(x) == 1 / 3


def test_real_based_float_is_within_float_range(space):
    max_float = int(sys.float_info.max)
    x = RealBasedSymbolicFloat("x")
    with ResumedTracing():
        assert space.is_possible(x == max_float)
        assert space.is_possible(x == -max_float)
        assert not space.is_possible(x > max_float)
        assert not space.is_possible(x < -max_float)


@pytest.mark.parametrize(
    "value, overflows",
    [
        (_INT_TO_FLOAT_OVERFLOW_BOUNDARY - 1, False),
        (_INT_TO_FLOAT_OVERFLOW_BOUNDARY, True),
        (-_INT_TO_FLOAT_OVERFLOW_BOUNDARY + 1, False),
        (-_INT_TO_FLOAT_OVERFLOW_BOUNDARY, True),
    ],
)
def test_real_based_int_to_float_overflow_boundary(space, value, overflows):
    space.extra(ModelingDirector).global_representations[float] = RealBasedSymbolicFloat
    x = SymbolicInt("x")
    with ResumedTracing():
        space.add(x == value)
        if overflows:
            with pytest.raises(OverflowError, match="int too large to convert"):
                float(x)
        else:
            assert realize(float(x)) == float(value)


@pytest.mark.parametrize(
    "numerator, denominator, overflows",
    [
        (1 << 1100, 3, True),
        (_INT_TO_FLOAT_OVERFLOW_BOUNDARY * 3, 3, True),
        (_INT_TO_FLOAT_OVERFLOW_BOUNDARY * 3 - 1, 3, False),
        (-_INT_TO_FLOAT_OVERFLOW_BOUNDARY * 3, 3, True),
        (3, 1 << 1100, False),
    ],
)
def test_real_based_int_truediv_overflow(space, numerator, denominator, overflows):
    space.extra(ModelingDirector).global_representations[float] = RealBasedSymbolicFloat
    symbolic_numerator = _pin_symbolic_to(space, "numerator", numerator)
    symbolic_denominator = _pin_symbolic_to(space, "denominator", denominator)
    with ResumedTracing():
        if overflows:
            with pytest.raises(
                OverflowError, match="integer division result too large"
            ):
                symbolic_numerator / symbolic_denominator
        else:
            quotient = symbolic_numerator / symbolic_denominator
            assert realize(quotient) == numerator / denominator


def test_float___pow___integral_exponent_stays_symbolic(space):
    space.extra(ModelingDirector).global_representations[float] = RealBasedSymbolicFloat
    x = RealBasedSymbolicFloat("x")
    with ResumedTracing():
        result = x**2.0
        assert space.is_possible(result == 9)
        assert space.is_possible(result == 16)


@pytest.mark.parametrize(
    "float_type", [RealBasedSymbolicFloat, PreciseIeeeSymbolicFloat]
)
def test_float___pow___zero_exponent_keeps_base_symbolic(space, float_type):
    space.extra(ModelingDirector).global_representations[float] = float_type
    x = float_type("x")
    with ResumedTracing():
        result = x**0.0
        assert space.is_possible(x == 5.0)
        assert space.is_possible(x == 7.0)
    assert result == 1.0


@pytest.mark.parametrize(
    "float_type", [RealBasedSymbolicFloat, PreciseIeeeSymbolicFloat]
)
def test_float_floordiv_and_divmod_return_float(space, float_type):
    space.extra(ModelingDirector).global_representations[float] = float_type
    x = float_type("x")
    with ResumedTracing():
        space.add(x > 5.0)
        space.add(x < 9.0)
        quotient = x // 2.0
        divmod_quotient = divmod(x, 2.0)[0]
        assert type(quotient) is float
        assert type(divmod_quotient) is float
    assert realize(quotient) == realize(x) // 2.0
    assert realize(divmod_quotient) == divmod(realize(x), 2.0)[0]


_EMULATED_TYPES = [
    int,
    bool,
    float,
    str,
    bytes,
    bytearray,
    List[int],
    Tuple[int, ...],
    dict,
    Dict[int, int],
    Set[int],
    FrozenSet[int],
    range,
]


@pytest.mark.parametrize("typ", _EMULATED_TYPES)
def test_proxy_reports_emulated_type_attributes(space, typ):
    x = proxy_for_type(typ, "x")
    proxy_class = type(x)
    with ResumedTracing():
        pytype = type(x)
        assert x.__doc__ == pytype.__doc__
        assert getattr(x, "__doc__") == pytype.__doc__
        assert inspect.getdoc(x) == inspect.getdoc(pytype)
        assert x.__class__ is pytype
        assert dir(x) == dir(pytype)
    assert x.__class__ is proxy_class
    assert not isinstance(x, pytype)


@pytest.mark.parametrize(
    "float_type", [RealBasedSymbolicFloat, PreciseIeeeSymbolicFloat]
)
@pytest.mark.parametrize(
    "dunder,expected", [("__floor__", 2), ("__ceil__", 3), ("__trunc__", 2)]
)
def test_float_rounding_dunders_return_int(space, float_type, dunder, expected):
    space.extra(ModelingDirector).global_representations[float] = float_type
    x = float_type("x")
    with ResumedTracing():
        space.add(x == 2.5)
        result = getattr(x, dunder)()
    assert isinstance(result, SymbolicInt), type(result)
    assert realize(result) == expected


@pytest.mark.parametrize("fn", [math.floor, math.ceil, math.trunc])
def test_bool_rounding_returns_int(space, fn):
    b = SymbolicBool("b")
    with ResumedTracing():
        space.add(b)
        result = fn(b)
        assert type(result) is int
    assert realize(result) == 1


@pytest.mark.parametrize(
    "fn",
    [
        operator.pos,
        operator.attrgetter("real"),
        operator.attrgetter("numerator"),
        operator.methodcaller("conjugate"),
    ],
)
def test_bool_identity_operations_return_int(space, fn):
    b = SymbolicBool("b")
    with ResumedTracing():
        result = fn(b)
        assert type(result) is int
        assert space.is_possible(result == 1)
        assert space.is_possible(result == 0)


@pytest.mark.parametrize(
    "float_type", [RealBasedSymbolicFloat, PreciseIeeeSymbolicFloat]
)
@pytest.mark.parametrize("fn", [math.floor, math.ceil, math.trunc])
def test_math_rounding_stays_symbolic(space, float_type, fn):
    space.extra(ModelingDirector).global_representations[float] = float_type
    x = float_type("x")
    with ResumedTracing():
        space.add(x > -100.0)
        space.add(x < 100.0)
        result = fn(x)
        assert space.is_possible(result == 3)
        assert space.is_possible(result != 3)


@pytest.mark.parametrize("fn", [math.floor, math.ceil, math.trunc])
@pytest.mark.parametrize(
    "val,exc_type", [(float("inf"), OverflowError), (float("nan"), ValueError)]
)
def test_math_rounding_nonfinite_errors(space, fn, val, exc_type):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    x = PreciseIeeeSymbolicFloat("x")
    space.add(smt.eq(x.var, PreciseIeeeSymbolicFloat._smt_promote_literal(val)))
    with pytest.raises(exc_type) as symbolic_exc:
        with ResumedTracing():
            fn(x)
    with pytest.raises(exc_type) as concrete_exc:
        fn(val)
    assert str(symbolic_exc.value) == str(concrete_exc.value)


def _pin_symbolic_to(space, name, val):
    if isinstance(val, bool):
        symbolic = SymbolicBool(name)
        space.add(smt.eq(symbolic.var, smt.bool_val(val)))
        return symbolic
    symbolic_type = SymbolicInt if isinstance(val, int) else PreciseIeeeSymbolicFloat
    symbolic = symbolic_type(name)
    # SMT `=` is structural on floats, so this pins the sign of zero and NaN.
    space.add(smt.eq(symbolic.var, symbolic_type._smt_promote_literal(val)))
    return symbolic


def _outcome(fn):
    try:
        return repr(fn())
    except Exception as exc:
        return type(exc)


@pytest.mark.parametrize("right", [2, 0, -1, True, False, 2.5, 0.0, -0.0])
@pytest.mark.parametrize("left", [1j, complex(-0.0, 2.0)])
@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.pow,
        operator.floordiv,
        operator.mod,
        operator.or_,
    ],
)
def test_complex_left_operand(space, op, left, right):
    symbolic_right = _pin_symbolic_to(space, "right", right)
    with ResumedTracing():
        actual = _outcome(lambda: realize(op(left, symbolic_right)))
    assert actual == _outcome(lambda: op(left, right))


@pytest.mark.parametrize("op", [operator.floordiv, operator.mod, operator.or_])
def test_complex_left_operand_invalid_op_keeps_right_symbolic(space, op):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        with pytest.raises(TypeError):
            op(1j, x)
        assert space.is_possible(x == 1)
        assert space.is_possible(x == 2)


_DIVISION_OPERANDS = [
    5.0,
    -6.0,
    0.1,
    0.0,
    -0.0,
    math.inf,
    -math.inf,
    math.nan,
    3,
    -3,
    0,
    1 << 1100,
]


@pytest.mark.parametrize(
    "op", [operator.truediv, operator.floordiv, operator.mod, divmod]
)
@pytest.mark.parametrize("symbolic_side", ["left", "right", "both"])
@pytest.mark.parametrize("a", _DIVISION_OPERANDS, ids=repr)
@pytest.mark.parametrize("b", _DIVISION_OPERANDS, ids=repr)
def test_ieee_float_division_ops_match_cpython(space, op, symbolic_side, a, b):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    args = []
    for side, val in (("left", a), ("right", b)):
        if symbolic_side in (side, "both"):
            args.append(_pin_symbolic_to(space, side, val))
        else:
            args.append(val)
    with ResumedTracing():
        actual = _outcome(lambda: deep_realize(op(*args)))
    assert actual == _outcome(lambda: op(a, b))


def test_int_format():
    with standalone_statespace as space:
        with NoTracing():
            x = SymbolicInt("x")
        space.add(x == 42)
        assert x.__format__("") == "42"
        assert x.__format__("f") == "42.000000"


def test_class_format():
    with standalone_statespace as space:
        with NoTracing():
            t = SymbolicType("t", Type[int])
            space.add(smt.eq(t.var, SymbolicType._coerce_to_smt_sort(int)))
        assert "a{}b".format(t) == "a<class 'int'>b"


def test_smt_for_python_eq(space):
    sym = LazyIntSymbolicStr("sym")
    with ResumedTracing():
        space.add(len(sym) == 2)
        space.add(ord(sym[0]) == ord("a"))
        space.add(ord(sym[1]) == ord("b"))
    assert space.is_possible(SymbolicBool(sym._smt_for_python_eq("ab")))
    assert not space.is_possible(SymbolicBool(smt.not_(sym._smt_for_python_eq("ab"))))


def test_pin_to_constrains_scalar(space):
    sym = proxy_for_type(int, "sym")
    with ResumedTracing():
        pin_to(sym, 5)
        is_five = sym == 5
        is_other = sym != 5
    assert space.is_possible(is_five.var)
    assert not space.is_possible(is_other.var)


@pytest.mark.demo
def test_sorted() -> None:
    def f(lst: List[int]) -> List[int]:
        """
        Can sorting by absolute value put 1 first?

        pre: len(lst) >= 2
        pre: lst[0] < -1
        post: _[0] != 1
        """
        return list(sorted(lst, key=abs))

    check_states(f, POST_FAIL)


def test_sorted_accepts_same_arguments_as_native(space):
    class OnlyGetItem:
        def __getitem__(self, index):
            return [3, 1, 2][index]

    with ResumedTracing():
        assert sorted(OnlyGetItem()) == [1, 2, 3]
        assert sorted(OnlyGetItem(), key=lambda x: -x, reverse=True) == [1, 2, 3]
        with pytest.raises(TypeError):
            sorted(3)  # type: ignore
        with pytest.raises(TypeError):
            sorted([1], abs)  # type: ignore
        with pytest.raises(TypeError):
            sorted(ls=[1])  # type: ignore


def test_len_looks_up_method_on_type(space):
    class StrColor(str, enum.Enum):
        RED = "red"
        BLUE = "blue"

    class InstanceLen:
        pass

    obj = InstanceLen()
    obj.__len__ = lambda: 3  # type: ignore
    with ResumedTracing():
        assert len(StrColor) == 2
        assert len(StrColor.RED) == 3
        with pytest.raises(TypeError, match="'InstanceLen' has no len"):
            len(obj)  # type: ignore


def test_len_of_symbolic_type(space):
    color_type = proxy_for_type(Type[Color], "color_type")
    with ResumedTracing():
        assert len(color_type) == len(Color)


def test_len_stays_symbolic(space):
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        length = len(ls)
        is_two = length == 2
        is_not_two = length != 2
    assert space.is_possible(is_two)
    assert space.is_possible(is_not_two)


def test_special_methods_bind_like_native(space):
    class NonDescriptorCallable:
        def __call__(self, format_spec):
            return f"called without self:{format_spec}"

    class CustomDunders:
        @staticmethod
        def __str__():
            return "static str"

        @classmethod
        def __repr__(cls):
            return f"{cls.__name__} repr"

        __format__ = NonDescriptorCallable()

    with ResumedTracing():
        assert str(CustomDunders()) == "static str"
        assert repr(CustomDunders()) == "CustomDunders repr"
    assert format(CustomDunders(), "x") == "called without self:x"
    with ResumedTracing():
        assert format(CustomDunders(), "x") == "called without self:x"


_CONTAINERS_AND_CONCRETE_VALUES = [
    (List[int], [1, 2, 3]),
    (Tuple[int, ...], (1, 2, 3)),
    (bytes, b"abc"),
    (bytearray, bytearray(b"abc")),
    (Dict[int, int], {1: 2, 3: 4}),
    (Set[int], {1, 2, 3}),
    (FrozenSet[int], frozenset({1, 2, 3})),
]


@pytest.mark.parametrize(
    "typ,concrete,symbolic_on_left",
    [(t, c, True) for t, c in _CONTAINERS_AND_CONCRETE_VALUES]
    + [(t, c, False) for t, c in _CONTAINERS_AND_CONCRETE_VALUES if t is not bytearray],
)
def test_container_equals_concrete_without_forking(
    space, typ, concrete, symbolic_on_left
):
    sym = proxy_for_type(typ, "sym")
    with ResumedTracing():
        nodes_before = len(space.choices_made)
        is_equal = (sym == concrete) if symbolic_on_left else (concrete == sym)
        assert len(space.choices_made) == nodes_before
        assert space.is_possible(is_equal)
        assert space.is_possible(smt_not(is_equal))


@pytest.mark.parametrize(
    "typ,concrete",
    [
        (List[int], [1.0, True]),
        (Dict[int, int], {1.0: True}),
        (Set[int], frozenset({1.0})),
        (FrozenSet[int], {1.0}),
    ],
)
def test_container_can_equal_numerically_equal_concrete(space, typ, concrete):
    sym = proxy_for_type(typ, "sym")
    with ResumedTracing():
        assert space.is_possible(sym == concrete)


@pytest.mark.parametrize(
    "typ,concrete",
    [
        (List[int], [1.5]),
        (List[int], (1,)),
        (Tuple[int, ...], [1]),
        (Dict[int, int], {1.5: 1}),
        (Dict[int, int], {1: 1.5}),
        (FrozenSet[int], {1.5}),
    ],
)
def test_container_never_equals_mismatched_concrete(space, typ, concrete):
    sym = proxy_for_type(typ, "sym")
    with ResumedTracing():
        assert not space.is_possible(sym == concrete)


@pytest.mark.parametrize(
    "typ,containing_one", [(Tuple[int, ...], (1,)), (FrozenSet[int], frozenset({1}))]
)
def test_int_container_never_contains_non_integral_float(space, typ, containing_one):
    sym = proxy_for_type(typ, "sym")
    with ResumedTracing():
        pin_to(sym, containing_one)
        assert 1.5 not in sym


@pytest.mark.parametrize("missing", [1.5, float("nan"), float("inf")])
@pytest.mark.parametrize(
    "typ,containing_one",
    [(List[int], [1]), (Tuple[int, ...], (1,)), (FrozenSet[int], frozenset({1}))],
)
def test_int_container_membership_with_float(space, typ, containing_one, missing):
    sym = proxy_for_type(typ, "sym")
    with ResumedTracing():
        pin_to(sym, containing_one)
        assert missing not in sym


@pytest.mark.parametrize(
    "typ,wrap",
    [
        (List[int], lambda f: [f]),
        (Tuple[int, ...], lambda f: (f,)),
        (Dict[int, int], lambda f: {1: f}),
    ],
)
def test_int_container_never_equals_non_integral_symbolic_float(typ, wrap):
    with standalone_statespace as space:
        with NoTracing():
            sym = proxy_for_type(typ, "sym")
            num = proxy_for_type(float, "num")
        space.add(num == 1.5)
        assert not space.is_possible(sym == wrap(num))


@pytest.mark.parametrize(
    "typ,concrete",
    [
        (Tuple[int, ...], [1]),
        (List[int], (1,)),
        (Dict[int, int], [(1, 2)]),
        (FrozenSet[int], [1]),
        (bytes, [1]),
    ],
)
def test_python_eq_rejects_other_container_types(space, typ, concrete):
    sym = proxy_for_type(typ, "sym")
    assert smt_for_python_eq(sym, concrete) is None


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_int_python_eq_with_unrepresentable_float(space, value):
    sym = proxy_for_type(int, "sym")
    assert smt_for_python_eq(sym, value) is None


def test_pin_to_distinguishes_int_from_equal_float(space):
    sym = proxy_for_type(List[int], "sym")
    with ResumedTracing():
        with pytest.raises(IgnoreAttempt):
            pin_to(sym, [1.0])


def _ieee_float_proxy(space):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    return proxy_for_type(float, "sym")


def test_ieee_float_python_eq_follows_ieee_equality(space):
    sym = _ieee_float_proxy(space)
    is_negative_zero = smt_for_python_eq(sym, -0.0)
    assert space.is_possible(smt.and_(is_negative_zero, smt.fp_is_positive(sym.var)))
    assert smt_for_python_eq(sym, float("nan")) is None


def test_ieee_float_unification_is_exact(space):
    sym = _ieee_float_proxy(space)
    is_negative_zero = smt_for_unification(sym, -0.0)
    assert space.is_possible(is_negative_zero)
    assert not space.is_possible(
        smt.and_(is_negative_zero, smt.fp_is_positive(sym.var))
    )
    is_nan = smt_for_unification(sym, float("nan"))
    assert space.is_possible(is_nan)
    assert not space.is_possible(smt.and_(is_nan, smt.not_(smt.fp_is_nan(sym.var))))


def test_container_equals_list_of_partly_symbolic_number(space):
    sym = proxy_for_type(List[int], "sym")
    num = proxy_for_type(Fraction, "num")
    with ResumedTracing():
        space.add(len(sym) == 1)
        sym == [num]


def test_ieee_float_list_equals_negative_zero():
    with standalone_statespace as space:
        with NoTracing():
            space.extra(ModelingDirector).global_representations[float] = (
                PreciseIeeeSymbolicFloat
            )
            sym = proxy_for_type(List[float], "sym")
        with ResumedTracing():
            space.add(len(sym) == 1)
            space.add(sym[0] == 0.0)
            assert sym == [-0.0]


@pytest.mark.parametrize(
    "first_item,second_item,expected",
    [
        (smt.fp_is_positive, smt.fp_is_negative, True),  # 0.0 vs -0.0
        (smt.fp_is_nan, smt.fp_is_nan, False),
    ],
)
def test_ieee_float_lists_compare_items_with_ieee_equality(
    first_item, second_item, expected
):
    with standalone_statespace as space:
        with NoTracing():
            space.extra(ModelingDirector).global_representations[float] = (
                PreciseIeeeSymbolicFloat
            )
            first = proxy_for_type(List[float], "first")
            second = proxy_for_type(List[float], "second")
        space.add(len(first) == 1)
        space.add(len(second) == 1)
        first_var, second_var = first[0], second[0]
        with NoTracing():
            for item, item_constraint in (
                (first_var, first_item),
                (second_var, second_item),
            ):
                space.add(smt.or_(smt.fp_is_nan(item.var), smt.fp_is_zero(item.var)))
                space.add(item_constraint(item.var))
        assert (first == second) == expected


@pytest.mark.parametrize(
    "typ",
    [List[int], Tuple[int, ...], Dict[int, int], Set[int], FrozenSet[int]],
)
def test_symbolic_containers_compare_without_forking(space, typ):
    first = proxy_for_type(typ, "first")
    second = proxy_for_type(typ, "second")
    with ResumedTracing():
        nodes_before = len(space.choices_made)
        is_equal = first == second
        assert len(space.choices_made) == nodes_before
        assert space.is_possible(is_equal)
        assert space.is_possible(smt_not(is_equal))


def test_csv_example() -> None:
    def f(lines: List[str]) -> List[str]:
        """
        pre: all(',' in line for line in lines)
        post: __return__ == [line.split(',')[0] for line in lines]
        """
        return [line[: line.index(",")] for line in lines]

    check_states(f, CANNOT_CONFIRM)


_SYMBOLIC_TEXT_TYPES = {
    str: LazyIntSymbolicStr,
    bytes: SymbolicBytes,
    bytearray: SymbolicByteArray,
}


def _symbolic_text(typ, text: str):
    raw = text if typ is str else typ(text.encode("latin-1"))
    return raw, _SYMBOLIC_TEXT_TYPES[typ]._ch_create_from_literal(raw)  # type: ignore


@pytest.mark.parametrize("template_type", [str, bytes, bytearray])
@pytest.mark.parametrize(
    "fmt", ["%d", "%i", "%x", "%o", "%c", "%e", "%E", "%f", "%g", "%5.2f", "%r", "%a"]
)
@pytest.mark.parametrize("val", [1872, 2.5, True])
def test_percent_format_symbolic_arg(space, template_type, fmt, val):
    template = template_type(fmt, "ascii") if template_type != str else fmt
    try:
        expected = template % val
    except (TypeError, OverflowError) as exc:
        expected = exc
    symbolic = _pin_symbolic_to(space, "val", val)
    with ResumedTracing():
        try:
            actual = template % symbolic
        except (TypeError, OverflowError) as exc:
            actual = exc
        if isinstance(expected, Exception):
            assert type(actual) is type(expected)
        else:
            assert type(actual) is template_type
            assert actual == expected


@pytest.mark.parametrize(
    "template,wrap,expected",
    [
        ("%s", lambda s: s, "ab"),
        ("%r", lambda s: ReprIs(s), "ab"),
        ("<%s|%r>%%", lambda s: (s, ReprIs(s)), "<ab|ab>%"),
        ("%5s|%-5s|%.1s|%4.1s|%.s", lambda s: (s,) * 5, "   ab|ab   |a|   a|"),
        ("%(k)s-%(k)5r", lambda s: {"k": ReprIs(s)}, "ab-   ab"),
        ("%d:%s", lambda s: (7, s), "7:ab"),
        ("%r", lambda s: ([ReprIs(s)],), "[ab]"),
    ],
)
def test_percent_format_stays_symbolic(space, template, wrap, expected):
    text = LazyIntSymbolicStr([SymbolicInt("a"), SymbolicInt("b")])
    with ResumedTracing():
        for ch in text._codepoints:
            space.add(ch >= ord("a"))
            space.add(ch <= ord("z"))
        actual = template % wrap(text)
        matches = actual == expected
        assert space.is_possible(matches)
        assert space.is_possible(smt_not(matches))
        space.add(text == "ab")
        assert not space.is_possible(smt_not(matches))


@pytest.mark.parametrize("template", ["%a", "%*s", "%.*r"])
def test_percent_format_realizes_symbolic_repr(space, template):
    _, text = _symbolic_text(str, "a\u00e9")
    args = (ReprIs(text),) if template == "%a" else (3, ReprIs(text))
    concrete_args = (*args[:-1], ReprIs("a\u00e9"))
    expected = template.__mod__(concrete_args)
    with ResumedTracing():
        actual = template % args
        assert type(actual) is str
        assert actual == expected


class ReprIs:
    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return self.text


class _Width(enum.IntEnum):
    SIX = 6


class _OddFloat(float):
    def __float__(self):
        return 99.0


class _OddInt(int):
    def __int__(self):
        return 99


class _OverridingTuple(tuple):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        return "overridden"


class _RaisingGetattr:
    def __getattr__(self, name):
        raise KeyError(name)


class _BadRepr:
    def __repr__(self):
        return 42


@pytest.mark.parametrize(
    "template,args",
    [
        ("%*d", (_Width.SIX, 5)),
        ("%-*s|", (_Width.SIX, "x")),
        ("%*s|", (-4, "x")),
        ("%.*f", (_Width.SIX, 1.5)),
        ("%*d", ("6", 5)),
        ("%*s", ("6", "x")),
        ("%f", _OddFloat(1.5)),
        ("%d", _OddInt(5)),
        ("%x", Decimal(1)),
        ("%d", ReprIs("x")),
        ("%f", ReprIs("x")),
        ("%05s|%+5r|% s", ("x", "y", "z")),
        ("%ls %hd %Li", ("x", 1, 2)),
        ("%c%c", ("x", 65)),
        ("%s", _Width.SIX),
        ("%r", (_Width.SIX,)),
        ("%s", {"a": 1}),
        ("%s", [1, "b"]),
        ("%s", ((1, 2),)),
        ("%a", "\u00e9\U0001f600'"),
        ("%.3a", "\u00e9"),
        ("%s", type("Raw", (), {"__str__": lambda s: _OddFloat(1)})()),
        ("%r", _BadRepr()),
        ("%s", (1, 2)),
        ("%s %s", (1,)),
        ("%s %s", 1),
        ("%s", ()),
        ("plain", ()),
        ("plain", {}),
        ("plain", 1),
        ("%%", ()),
        ("100%% of %s", "x"),
        ("%5%|", ()),
        ("%", ()),
        ("%s %", (1,)),
        ("%y", (1,)),
        ("%s %y", (1, 2)),
        ("%(a)s %(b)d %%", {"a": 1, "b": 2}),
        ("%(a)s", {}),
        ("%(a)s", 1),
        ("%(a)s", "a"),
        ("%(a)s", ({"a": 1},)),
        ("%(a(b)c)s", {"a(b)c": 1}),
        ("%(a", {"a": 1}),
        ("%(a)s %s", {"a": 1}),
        ("%(a)*d", {"a": 1}),
        ("%()s", {"": 1}),
        ("%99999999999999999999s", "x"),
        ("%s %d", (1, "x")),
        ("%(a)s %(b)d", {"a": 1, "b": "x"}),
        ("%s %c", (1, "xy")),
        ("%s %s", _OverridingTuple(("x", "y"))),
        ("%s", _OverridingTuple(("x", "y"))),
    ],
)
def test_percent_format_matches_native(space, template, args):
    def outcome():
        try:
            return template % args
        except Exception as exc:
            return type(exc), str(exc)

    expected = outcome()
    with ResumedTracing():
        actual = outcome()
        assert actual == expected


@pytest.mark.parametrize("text", ["", "ab", "abc"])
@pytest.mark.parametrize(
    "format_spec",
    [
        *("", "s", "5", ">5", "<5s", "^5", "^6", "*^5", "*^6", "^2", "^1"),
        *("05", "<05", "*>05", "00", "0", ".1", ".0", ">6.2", "^<4", "\n>4", "é>4"),
        *("=5", "+5", " 5", "#5", ",", "_", "z", "d", "5d", "5.", "x5", "ss", ">>>5"),
        *("99999999999999999999", ".99999999999999999999", "٥"),
    ],
)
def test_symbolic_str_format_matches_native(space, text, format_spec):
    def outcome(value):
        try:
            return format(value, format_spec)
        except ValueError as exc:
            return type(exc), str(exc)

    expected = outcome(text)
    _, symbolic = _symbolic_text(str, text)
    with ResumedTracing():
        actual = outcome(symbolic)
        assert actual == expected


@pytest.mark.parametrize(
    "form,expected",
    [
        (lambda s: "%5s" % s, "   ab"),
        (lambda s: "%5r" % ReprIs(s), "   ab"),
        (lambda s: f"{s:>5}", "   ab"),
        (lambda s: f"{s!s:>5}", "   ab"),
        (lambda s: f"{ReprIs(s)!r:>5}", "   ab"),
        (lambda s: "{:>5}".format(s), "   ab"),
        (lambda s: "{!s:>5}".format(s), "   ab"),
        (lambda s: "{k!r:>5}".format_map({"k": ReprIs(s)}), "   ab"),
        (lambda s: format(s, ">5"), "   ab"),
        (lambda s: "%-4.1s" % s, "a   "),
        (lambda s: f"{s:4.1}", "a   "),
        (lambda s: f"{s!s:4.1}", "a   "),
        (lambda s: "{:4.1}".format(s), "a   "),
        (lambda s: format(s, "4.1"), "a   "),
    ],
)
def test_text_layout_stays_symbolic_in_every_form(space, form, expected):
    text = LazyIntSymbolicStr([SymbolicInt("a"), SymbolicInt("b")])
    with ResumedTracing():
        matches = form(text) == expected
        assert space.is_possible(matches)
        assert space.is_possible(smt_not(matches))
        space.add(text == "ab")
        assert not space.is_possible(smt_not(matches))


def test_percent_format_rejects_huge_width_on_symbolic(space):
    template = "%99999999999999999999s"
    text = LazyIntSymbolicStr([SymbolicInt("ch")])
    with ResumedTracing():
        with pytest.raises(ValueError, match="width too big"):
            template % text


def test_percent_format_ignores_instance_getattr(space):
    template = "%s"
    with ResumedTracing():
        assert "_RaisingGetattr" in template % _RaisingGetattr()


def test_namedtuple_repr_stays_symbolic(space):
    Point = collections.namedtuple("Point", ["x", "y"])
    x = SymbolicInt("x")
    with ResumedTracing():
        space.add(x >= 0)
        space.add(x < 10)
        actual = repr(Point(x, "z"))
        assert space.is_possible(actual == "Point(x=3, y='z')")
        assert space.is_possible(actual != "Point(x=3, y='z')")


class _BadStr:
    def __str__(self):
        return 42


@pytest.mark.parametrize("convert", [str, repr, ascii])
@pytest.mark.parametrize(
    "value", [_BadRepr(), _BadStr(), collections.deque([_BadRepr()]), [_BadRepr()]]
)
def test_text_conversion_of_non_string_matches_native(space, convert, value):
    def outcome():
        try:
            return convert(value)
        except TypeError as exc:
            return str(exc)

    expected = outcome()
    with ResumedTracing():
        actual = outcome()
        assert actual == expected


_IntHolder = collections.namedtuple("_IntHolder", ["x"])


@pytest.mark.parametrize(
    "wrap",
    [
        lambda x: collections.deque([x]),
        lambda x: collections.OrderedDict(k=x),
        lambda x: collections.defaultdict(int, {"k": x}),
        lambda x: types.SimpleNamespace(k=x),
        lambda x: types.MappingProxyType({"k": x}),
        lambda x: functools.partial(int, x),
        lambda x: slice(x, None),
        lambda x: {"k": x}.values(),
        lambda x: {"k": x}.items(),
        lambda x: [collections.deque([_IntHolder(x)])],
        lambda x: _IntHolder(collections.deque([x])),
        _IntHolder,
    ],
)
@pytest.mark.parametrize(
    "convert",
    [
        str,
        repr,
        ascii,
        lambda v: f"{v!s}{v!r}{v!a}",
        lambda v: "{!s}{!r}{!a}".format(v, v, v),
        lambda v, template="%s%r%a": template % (v, v, v),  # type: ignore[misc]
    ],
)
def test_text_conversion_of_containers_with_symbolics(space, wrap, convert):
    x = SymbolicInt("x")
    expected = convert(wrap(3))
    with ResumedTracing():
        space.add(x == 3)
        assert convert(wrap(x)) == expected


def test_text_conversion_keeps_identity_of_contents(space):
    value = collections.deque([object()])
    with ResumedTracing():
        assert repr(value) == repr(value)


def test_ascii_escapes_symbolic_str(space):
    _, text = _symbolic_text(str, "\u00e9'\U0001f600")
    expected = ascii("\u00e9'\U0001f600")
    with ResumedTracing():
        assert ascii(text) == expected


@pytest.mark.parametrize("maxsplit", (-1, 0, 1, 2, 5))
@pytest.mark.parametrize("typ", (str, bytes, bytearray))
def test_whitespace_split_keeps_unsplit_remainder(typ, maxsplit, space):
    raw, sym = _symbolic_text(typ, " a  b\tc ")
    with ResumedTracing():
        assert realize(sym.split(None, maxsplit)) == raw.split(None, maxsplit)
        assert realize(sym.rsplit(None, maxsplit)) == raw.rsplit(None, maxsplit)


@pytest.mark.parametrize("tabsize", (0, 1, 4, 8))
@pytest.mark.parametrize("typ", (str, bytes, bytearray))
def test_expandtabs_pads_to_tab_stops(typ, tabsize, space):
    raw, sym = _symbolic_text(typ, "a\tbc\td\r\tx\n\t")
    with ResumedTracing():
        assert realize(sym.expandtabs(tabsize)) == raw.expandtabs(tabsize)


def TODO_test_dict___setitem___on_concrete() -> None:
    # NOTE: This is very challenging to implement: opcode interception could upgrade
    # the concrete dictionary to a symbolic, but the original dictionary may be aliased.
    # One investigation: start everything out as symbolic by intercepting BUILD_MAP and
    # BUILD_SET. This potentially also lets us detect writes to persistent state
    # (because all pre-existing dicts/sets will be concrete).
    def f(k: int, v: int) -> Dict[int, int]:
        """post: _[100] == 200"""
        d = {100: 200}
        d[k] = v
        return d

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("literal", [Literal, typing_extensions.Literal])
def test_literal_ints_are_one_symbolic(space, literal):
    x = proxy_for_type(literal[1, 2, 3], "x")
    assert isinstance(x, SymbolicInt)
    with ResumedTracing():
        for value in (1, 2, 3):
            assert space.is_possible(x == value)
        assert not space.is_possible((x < 1) | (x > 3))


def test_literal_strs_reach_only_declared_values():
    def f(value: Literal["ab", "c"]) -> str:
        """
        post: _ in ("ab", "c")
        """
        return value

    check_states(f, CONFIRMED)


def test_literal_with_one_value_is_concrete(space):
    assert proxy_for_type(Literal["only"], "x") == "only"


def test_dict_type_union_operator() -> None:
    def f(a: int | str, b: int | str) -> Tuple[int | str, int | str]:
        """post: _ != (42, "hi")"""
        return (a, b)

    check_states(f, POST_FAIL)


# The heaprefs + deferred set assumptions make this too expensive.
# TODO: Optimize & re-enable
def TODO_set_test_subtype_union() -> None:
    def f(s: Set[Union[int, str]]) -> Set[Union[int, str]]:
        """post: not ((42 in s) and ('42' in s))"""
        return s

    check_states(f, MessageType.POST_FAIL)

    # leave the iterator incomplete; looking for generator + context mgr problems


class TestProtocols:
    # TODO: move most of this into a collectionslib_test.py file
    def test_hashable_values_fail(self) -> None:
        def f(b: bool, i: int, t: Tuple[str, ...]) -> int:
            """post: _ % 5 != 0"""
            return hash((b, i, t))

        check_states(f, POST_FAIL)

    def test_hashable_values_ok(self) -> None:
        def f(a: Tuple[str, int, float, bool], b: Tuple[str, int, float, bool]) -> int:
            """post: _ or not (a == b)"""
            return hash(a) == hash(b)

        check_states(f, CANNOT_CONFIRM)

    def test_symbolic_hashable(self) -> None:
        def f(a: Hashable) -> int:
            """post[]: 0 <= _ <= 1"""
            return hash(a) % 2

        check_states(f, CONFIRMED)

    def test_symbolic_supports(self) -> None:
        def f(
            a: SupportsAbs,
            f: SupportsFloat,
            i: SupportsInt,
            r: SupportsRound,
            # c: SupportsComplex,  # TODO: symbolic complex not yet really working
            b: SupportsBytes,
        ) -> float:
            """
            pre: math.isfinite(f) and math.isfinite(r)
            post: _.real <= 0
            """
            return abs(a) + float(f) + int(i) + round(r) + len(bytes(b))
            # + complex(c)

        check_states(f, POST_FAIL)

    def test_iterable(self) -> None:
        T = TypeVar("T")

        def f(a: Iterable[T]) -> T:
            """
            pre: a
            post: _ in a
            """
            return next(iter(a))

        check_states(f, CANNOT_CONFIRM)

    def test_bare_type(self, space) -> None:
        a: list = proxy_for_type(List, "a")
        with ResumedTracing():
            space.add(len(a) > 0)
            assert bool(a)


def test_enum_identity_matches_equality(space: StateSpace) -> None:
    color1 = proxy_for_type(Color, "color1")
    color2 = proxy_for_type(Color, "color2")
    with ResumedTracing():
        eq = color1 == color2
        same = color1 is color2
        assert realize(eq == same) is True


def test_enum_in_container() -> None:
    def f(colors: List[Color]) -> bool:
        """post: not _"""
        return Color.RED in colors and Color.BLUE in colors

    check_states(f, POST_FAIL)


def test_issubclass_abc():
    with standalone_statespace as space:
        with NoTracing():
            dict_subtype = SymbolicType("dict_subtype", Type[dict])
        issub = issubclass(dict_subtype, collections.abc.Mapping)
        with NoTracing():
            # `issub` is lazily determined:
            assert type(issub) is SymbolicBool
            assert space.is_possible(issub.var)
            assert space.is_possible(smt.not_(issub.var))
            # We can artificially assert that this dict type is somehow not a Mapping:
            space.add(smt.not_(issub.var))
            # And CrossHair will give up when it comes time to find some such a type:
            with pytest.raises(IgnoreAttempt):
                realize(dict_subtype)


def test_invoke_integer():
    # https://github.com/pschanely/CrossHair/issues/236
    def f(a: int):
        """post: True"""
        return a(1)  # type: ignore

    check_states(f, EXEC_ERR)


def TODO_test_callable_with_typevars() -> None:
    # Right now, this incorrectly reports a counterexample like:
    # a=`lambda x : 42` and k=''
    # (the type vars preclude such a counterexample)
    # Note also a related issue: https://github.com/pschanely/CrossHair/issues/85
    T = TypeVar("T")

    def f(a: Callable[[T], T], k: T) -> T:
        """post: _ != 42"""
        if isinstance(k, int):
            return 0  # type: ignore
        return a(k)

    check_states(f, CANNOT_CONFIRM)  # or maybe CONFIRMED?


def test_all():
    class ExplodingBool(BaseException):
        def __bool__(self):
            raise self

    with standalone_statespace as space:
        true_bool = proxy_for_type(bool, "true_bool")
        space.add(true_bool)
        nonempty_list = proxy_for_type(List[object], "nonempty_list")
        space.add(len(nonempty_list) == 1)
        arbitrary_bool = proxy_for_type(bool, "arbitrary_bool")
        boom = ExplodingBool()

        assert all([true_bool, True, nonempty_list, 42]) is True

        sym_false = all([True, true_bool, nonempty_list, arbitrary_bool])
        with NoTracing():
            assert isinstance(sym_false, SymbolicBool)
            assert space.is_possible(smt.not_(sym_false.var))
        assert space.is_possible(sym_false)

        with pytest.raises(ExplodingBool):
            all([true_bool, True, nonempty_list, boom])

        assert all([true_bool, nonempty_list, False, boom]) is False


def test_any():
    class ExplodingBool(BaseException):
        def __bool__(self):
            raise self

    with standalone_statespace as space:
        false_bool = proxy_for_type(bool, "false_bool")
        space.add(smt.not_(false_bool.var))
        empty_list = proxy_for_type(List[object], "empty_list")
        space.add(len(empty_list) == 0)
        arbitrary_bool = proxy_for_type(bool, "arbitrary_bool")
        # arbitrary_list = proxy_for_type(List[object], "arbitrary_list")
        # TODO: in theory, we should be able to keep `bool(arbitrary_list)`
        # symbolic. However, not enough of the system is resilient to symbolic
        # booleans. (at the very least, the UNARY_NOT opcode)
        boom = ExplodingBool()

        assert any([false_bool, False, empty_list, 0]) is False

        sym_false = any([False, false_bool, empty_list, arbitrary_bool])
        with NoTracing():
            assert isinstance(sym_false, SymbolicBool)
            assert space.is_possible(smt.not_(sym_false.var))
        assert space.is_possible(sym_false)

        with pytest.raises(ExplodingBool):
            any([false_bool, False, empty_list, boom])

        assert any([false_bool, empty_list, True, boom]) is True


def test_hash(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        assert isinstance(hash(x), int)


@pytest.mark.demo
def test_getattr() -> None:
    def f(s: str) -> int:
        """
        Can this function return 42?

        post: _ != 42
        """

        class Otter:
            def do_things(self) -> int:
                return 42

        try:
            return getattr(Otter(), s)()
        except Exception:
            return 0

    check_states(f, POST_FAIL)


def test_getattr_runs_property_with_tracing(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():

        class C:
            @property
            def shouted(self):
                return s.upper()

        r = getattr(C(), "shouted")
        assert space.is_possible(r.startswith("A"))
        assert space.is_possible(not r.startswith("A"))


def test_getattr_runs_dunder_getattr_with_tracing(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():

        class C:
            def __getattr__(self, name):
                return s.upper()

        r = getattr(C(), "anything")
        assert space.is_possible(r.startswith("A"))
        assert space.is_possible(not r.startswith("A"))


def test_getattr_reports_emulated_class(space):
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        assert getattr(i, "__class__") is int


def test_hasattr_runs_property_with_tracing(space):
    s = proxy_for_type(str, "s")
    seen = []
    with ResumedTracing():

        class C:
            @property
            def maybe(self):
                seen.append(type(s))
                return 1

        assert hasattr(C(), "maybe")
    assert seen == [str]


def test_setattr_runs_property_setter_with_tracing(space):
    s = proxy_for_type(str, "s")
    seen = []
    with ResumedTracing():

        class C:
            @property
            def p(self):
                return 1

            @p.setter
            def p(self, value):
                seen.append(type(s))

        setattr(C(), "p", 1)
    assert seen == [str]


def test_setattr_with_symbolic_name(space):
    name = proxy_for_type(str, "name")
    with ResumedTracing():
        space.add(name == "x")

        class C:
            pass

        obj = C()
        setattr(obj, name, 1)
        assert obj.x == 1


def TODO_test_print_ok() -> None:
    def f(x: int) -> bool:
        """
        post: _ == True
        """
        print(x)
        return True

    check_states(f, CONFIRMED)


def test_print_writes_to_given_file(space):
    class ListWriter:
        def __init__(self):
            self.written = []
            self.flushes = 0

        def write(self, text):
            self.written.append(text)

        def flush(self):
            self.flushes += 1

    outer = io.StringIO()
    writer = ListWriter()
    with ResumedTracing():
        inner = io.StringIO()
        print("a", 1, file=inner)
        assert inner.getvalue() == "a 1\n"
        print("b", file=outer, flush=True)
        print("c", file=writer, flush=True)
    assert outer.getvalue() == "b\n"
    assert writer.written == ["c", "\n"]
    assert writer.flushes == 1


def test_print_symbolic_arguments(space):
    x = proxy_for_type(int, "x")
    sep = proxy_for_type(str, "sep")
    end = proxy_for_type(str, "end")
    out = io.StringIO()
    with ResumedTracing():
        space.add(x == 4)
        space.add(sep == "-")
        space.add(end == "!")
        print(x, [x], sep=sep, end=end, file=out)
    assert out.getvalue() == "4-[4]!"


def test_print_calls_str_on_original_object(space):
    class Counter:
        count = 0

        def __str__(self):
            self.count += 1
            return str(self.count)

    counter = Counter()
    out = io.StringIO()
    with ResumedTracing():
        print(counter, counter, file=out)
    assert out.getvalue() == "1 2\n"
    assert counter.count == 2


def test_repr_ok(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        assert isinstance(repr(x), str)


def test_str_of_tuple_with_symbolic(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)
        assert str((x, x)) == "(4, 4)"


class _ReprReturnsInt:
    def __repr__(self):
        return 5


class _StrReturnsInt:
    def __str__(self):
        return 5


@pytest.mark.parametrize("obj", [_ReprReturnsInt(), _StrReturnsInt()])
def test_str_rejects_non_string_result(space, obj):
    with ResumedTracing():
        with pytest.raises(
            TypeError,
            match=r"__str__(\(\) must return a str, not| returned non-string \(type) int",
        ):
            str(obj)


def test_object_str_returns_repr_unchecked(space):
    with ResumedTracing():
        assert object.__str__(_ReprReturnsInt()) == 5


class _TupleWithStrOverride(tuple):
    def __str__(self):
        return "A:" + super().__str__()


def test_super_str_uses_patched_repr(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)
        result = str(_TupleWithStrOverride((x,)))
    assert isinstance(result, LazyIntSymbolicStr)
    with ResumedTracing():
        assert result == "A:(4,)"


@pytest.mark.parametrize(
    "make_exception,expected_str,expected_repr",
    [
        (lambda x: ValueError(x), "7", "ValueError(7)"),
        (lambda x: ValueError(x, 2), "(7, 2)", "ValueError(7, 2)"),
        (lambda x: KeyError(x), "7", "KeyError(7)"),
        (lambda x: OSError(x, "msg"), "[Errno 7] msg", "OSError(7, 'msg')"),
        (lambda x: ImportError(x), "7", "ImportError(7)"),
        pytest.param(
            lambda x: ImportError("m", name=x),
            None,
            "ImportError('m', name=7)",
            marks=pytest.mark.skipif(
                sys.version_info < (3, 15),
                reason="ImportError repr shows name in 3.15+",
            ),
        ),
        (lambda x: SyntaxError("msg", ("f.py", x, 1, "")), "msg (f.py, line 7)", None),
    ],
)
def test_exception_str_and_repr_with_symbolic(
    space, make_exception, expected_str, expected_repr
):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 7)
        exc = make_exception(x)
        results = [(str(exc), expected_str), (repr(exc), expected_repr)]
    for result, expected in results:
        if expected is None:
            continue
        assert isinstance(result, LazyIntSymbolicStr)
        with ResumedTracing():
            assert result == expected


def _modified_os_error(**attrs):
    exc = OSError("msg")
    for name, value in attrs.items():
        setattr(exc, name, value)
    return exc


class _ValueErrorWithStrOverride(ValueError):
    def __str__(self):
        return "custom:" + super().__str__()


@pytest.mark.parametrize(
    "exc",
    [
        BaseException(),
        ValueError(""),
        ValueError(None),
        ValueError("a", "b"),
        ValueError((1,)),
        KeyError(),
        KeyError("k"),
        KeyError(1, 2),
        AttributeError("msg", name="attr", obj=3),
        NameError("msg", name="n"),
        ImportError(),
        ImportError("a", "b"),
        ImportError(name="mod"),
        ImportError("msg", name=None),
        ImportError("msg", name="mod", path="p.py"),
        ImportError(path="p.py"),
        ModuleNotFoundError("msg"),
        OSError(),
        OSError("msg"),
        OSError(None, None),
        OSError(2, "msg", None),
        OSError(2, "msg", "f.txt"),
        OSError(2, "msg", None, None),
        OSError(2, "msg", None, 5),
        OSError(1, 2, 3, 4, 5, 6),
        FileNotFoundError(2, "msg", "f.txt"),
        BlockingIOError(11, "msg", 5),
        _modified_os_error(errno=5),
        _modified_os_error(errno=5, strerror="err"),
        SyntaxError(),
        SyntaxError("msg"),
        SyntaxError("msg", ("dir/f.py", 3, 1, "text")),
        SyntaxError("msg", (None, 3, 1, "text")),
        SyntaxError("msg", ("f.py", None, 1, "text")),
        SyntaxError("msg", ("f.py", True, 1, "text")),
        SyntaxError("msg", ("f.py", 2**70, 1, "text")),
        SyntaxError("msg", (b"f.py", 3, 1, "text")),  # type: ignore
        IndentationError("msg", ("f.py", 3, 1, "text")),
        _ValueErrorWithStrOverride(1, 2),
    ],
    ids=repr,
)
def test_exception_str_and_repr_match_native(exc):
    expected = (str(exc), repr(exc))
    with standalone_statespace:
        assert (str(exc), repr(exc)) == expected


def test_exception_str_rejects_wrong_self_type(space):
    with ResumedTracing():
        with pytest.raises(TypeError, match="requires a 'KeyError' object"):
            KeyError.__str__(ValueError(1))


def test_str_of_caught_exception_with_symbolic():
    def f(x: int) -> str:
        """post: _ != "42" """
        try:
            raise ValueError(x)
        except ValueError as exc:
            return str(exc)

    check_states(f, POST_FAIL, AnalysisOptionSet(max_iterations=10))


@pytest.mark.demo
def test_map() -> None:
    def f(ls: List[int]) -> List[int]:
        """
        Can an incremented list equal [4, 9, 0]?

        post: _ != [4, 9, 0]
        """
        return list(map(lambda x: x + 1, ls))

    check_states(f, POST_FAIL)


def test_map_forwards_keyword_arguments() -> None:
    with standalone_statespace:
        if sys.version_info >= (3, 14):
            assert list(map(abs, [-1], strict=True)) == [1]
        else:
            with pytest.raises(TypeError):
                map(abs, [-1], strict=True)  # type: ignore


def test_max_fail(space) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 0)
        with pytest.raises(ValueError):
            max(ls)


def test_max_ok() -> None:
    def f(ls: List[int]) -> int:
        """
        pre: bool(ls)
        post[]: _ in ls
        """
        return max(ls)

    check_states(f, CANNOT_CONFIRM)


def test_min_ok() -> None:
    def f(ls: List[float]) -> float:
        """
        pre: bool(ls)
        post[]: _ in ls
        """
        return min(ls)

    check_states(f, CANNOT_CONFIRM)


def test_eval_namespaces() -> None:
    def f(i: int) -> int:
        """post: _ == i + 1"""
        return eval("i + Color.BLUE.value")

    check_states(f, CONFIRMED)


def test_eval_with_only_globals(space):
    def f(q, namespace):
        return eval("q", namespace)

    namespace = {"q": 1}
    with ResumedTracing():
        assert f(2, namespace) == 1
        with pytest.raises(NameError):
            f(2, {})
        assert eval("(z := 5)", namespace, None) == 5
    assert namespace["z"] == 5


def test_eval_with_only_locals(space):
    q = 2
    with ResumedTracing():
        assert eval("(q, Color.__name__)", None, {"q": 1}) == (1, "Color")
        assert eval("q", None, None) == 2


def test_eval_namespace_keywords(space):
    with ResumedTracing():
        if sys.version_info >= (3, 13):
            assert eval("q", globals={"q": 1}) == 1
            assert eval("(q, r)", {"q": 1}, locals={"r": 2}) == (1, 2)
        else:
            with pytest.raises(TypeError):
                eval("q", globals={"q": 1})  # type: ignore


def test_eval_of_contract_ignores_evaluator_locals() -> None:
    def f(compiled: int) -> int:
        """
        pre: compiled > 0
        post: _ > 0
        """
        return compiled

    check_states(f, CONFIRMED)


@pytest.mark.parametrize("concrete_x", (25, 15, 6, -4, -15, -25))
def test_int_round(concrete_x, space):
    concrete_ret = round(concrete_x, -1)
    x = proxy_for_type(int, "x")
    d = proxy_for_type(int, "d")
    with ResumedTracing():
        space.add(x == concrete_x)
        space.add(d == -1)
        assert not space.is_possible((round(x, d) != concrete_ret))


class ExplodingValue:
    def __getattribute__(self, name):
        raise CrossHairInternal


@dataclasses.dataclass
class ClassWithSpecialMemberNames:
    typ: str
    var: int


def test_class_with_special_member_names(space):
    obj = proxy_for_type(ClassWithSpecialMemberNames, "obj")
    exploding_value = ExplodingValue()
    with ResumedTracing():
        assert isinstance(obj.typ, str)
        assert isinstance(obj.var, int)
        # Ensure run-time creation doesn't explode either:
        ClassWithSpecialMemberNames(typ=exploding_value, var=exploding_value)  # type: ignore


@pytest.mark.parametrize("type2", (list, set, frozenset, tuple))
@pytest.mark.parametrize(
    "type1",
    (
        list,
        set,
        frozenset,
        tuple,
        array,
    ),
)
def test_container_crosstype_equality(space, type1, type2):
    sym_obj1 = proxy_for_type(type1, "obj1")
    obj2 = type2()
    with ResumedTracing():
        space.add(len(sym_obj1) == 0)
        obj1 = deep_realize(sym_obj1)
        sym_eq_on_left = realize(sym_obj1 == obj2)
        sym_eq_on_right = realize(obj2 == sym_obj1)
    actually_equal = obj1 == obj2
    assert actually_equal == sym_eq_on_left
    assert actually_equal == sym_eq_on_right


@pytest.mark.parametrize("type2", (str, bytes, tuple))
@pytest.mark.parametrize("type1", (str, bytes, tuple, memoryview))
def test_stringlike_crosstype_equality(space, type1, type2):
    sym_obj1 = proxy_for_type(type1, "obj1")
    obj2 = type2()
    with ResumedTracing():
        space.add(len(sym_obj1) == 0)
        obj1 = deep_realize(sym_obj1)
        sym_eq_on_left = realize(sym_obj1 == obj2)
        sym_eq_on_right = realize(obj2 == sym_obj1)
    actually_equal = obj1 == obj2
    assert actually_equal == sym_eq_on_left
    assert actually_equal == sym_eq_on_right


@pytest.mark.parametrize("typ", (List[int],))
def test_deep_realization(space, typ):
    symbolic = proxy_for_type(typ, "symbolic")
    with ResumedTracing():
        space.add(len(symbolic) == 3)
    origin = origin_of(typ)
    assert type(symbolic) != origin
    concrete = deep_realize(symbolic)
    assert type(concrete) == origin
    with ResumedTracing():
        assert concrete == symbolic


def test_float_round_to_zero(space):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    n = proxy_for_type(float, "n")
    d = proxy_for_type(float, "d")
    with ResumedTracing():
        space.add(d != 0.0)
        # This is possible for floats, but not reals:
        assert space.is_possible(n / d != 0.0)
        assert space.is_possible(n / d == 0.0)


def test_float_neg_zero_is_falsey(space):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    x = proxy_for_type(float, "x")
    with ResumedTracing():
        space.add(x == -10.0)
        negzero = x / math.inf
        assert not space.is_possible(negzero != 0.0)
        assert bool(negzero) is False


@pytest.mark.parametrize(
    "val,expected",
    [
        (math.inf, False),
        (-math.inf, False),
        (math.nan, False),
        (3.0, True),
        (2.5, False),
    ],
)
def test_float_is_integer(space, val, expected):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    x = PreciseIeeeSymbolicFloat("x")
    space.add(smt.eq(x.var, smt.fp_val(val, smt.sort_of(x.var))))
    with ResumedTracing():
        assert realize(x.is_integer()) == expected


def TODO_test_int_mod_float():
    # (errors at the Z3 level presently)
    with standalone_statespace as space:
        x = proxy_for_type(int, "x")
        y = proxy_for_type(float, "y")
        modval = x % y
        with NoTracing():
            assert type(modval) == RealBasedSymbolicFloat
        assert space.is_possible(modval == 12.12)


def TODO_test_can_generate_integral():
    with standalone_statespace as space:
        proxy_for_type(Integral, "x")


def _only_value(container):
    (value,) = container.values() if isinstance(container, dict) else container
    return value


@pytest.mark.parametrize(
    "typ",
    [
        List[List[int]],
        Tuple[List[int], ...],
        Dict[int, List[int]],
        List[Set[int]],
        List[List[List[int]]],
    ],
)
def test_deepcopy_independence(space, typ):
    container = proxy_for_type(typ, "container")
    with ResumedTracing():
        space.add(len(container) == 1)
        container_copy = copy.deepcopy(container)
        inner = _only_value(container)
        inner_copy = _only_value(container_copy)
        assert inner is not inner_copy
        space.add(len(inner) == 1)
        inner.clear()
        assert len(inner_copy) == 1


def test_deepcopy_preserves_aliasing_of_inputs():
    def f(xs: List[List[int]]) -> bool:
        """
        pre: len(xs) == 2
        post: not _
        """
        ys = copy.deepcopy(xs)
        return xs[0] is xs[1] and ys[0] is ys[1] and ys[0] is not xs[0]

    check_states(f, POST_FAIL)


def test_deepcopy_preserves_aliasing_from_mutation(space):
    xs = proxy_for_type(List[List[int]], "xs")
    with ResumedTracing():
        space.add(len(xs) == 1)
        xs.append(xs[0])
        xs[0].append(7)
        ys = copy.deepcopy(xs)
        assert ys[0] is ys[1]
        assert ys[0] is not xs[0]
        assert ys[0] == xs[0]


@pytest.mark.parametrize(
    "typ,shallow_copy",
    [
        (List[List[int]], copy.copy),
        (List[List[int]], lambda c: c[:]),
        (List[List[int]], list),
        (List[List[int]], lambda c: [*c]),
        (Dict[int, List[int]], copy.copy),
        (Dict[int, List[int]], lambda c: c.copy()),
        (Dict[int, List[int]], dict),
    ],
)
def test_shallow_copy_shares_inner_objects(space, typ, shallow_copy):
    container = proxy_for_type(typ, "container")
    with ResumedTracing():
        space.add(len(container) == 1)
        container_copy = shallow_copy(container)
        assert _only_value(container_copy) is _only_value(container)


def _pinned_ieee_float(space, value):
    x = PreciseIeeeSymbolicFloat("x")
    space.add(smt.eq(x.var, smt.fp_val(value, x._ch_smt_sort())))
    return x


@pytest.mark.parametrize(
    "concrete_x,ndigits",
    [
        (2.675, 2),
        (0.285, 2),
        (0.125, 2),
        (0.375, 2),
        (-0.04, 1),
        (-0.0, 2),
        (2.5, 0),
        (1250.0, -2),
        (1350.0, -2),
        (123456.0, -2),
        (1e300, 10),
        (1e-300, 22),
        (1e-300, 23),
        (12345678901234567.0, 1),
        (5e-324, 309),
        (-2.6229075025237076e16, 848),
        (1.5, -400),
    ],
)
def test_ieee_float_round_ndigits(concrete_x, ndigits, space):
    x = _pinned_ieee_float(space, concrete_x)
    with ResumedTracing():
        ret = realize(round(x, ndigits))
    assert repr(ret) == repr(round(concrete_x, ndigits))


def test_ieee_float_round_ndigits_stays_symbolic(space):
    with NoTracing():
        x = PreciseIeeeSymbolicFloat("x")
    with ResumedTracing():
        space.add(x >= 2.0)
        space.add(x < 4.0)
        ret = round(x, 2)
        assert space.is_possible(ret == 2.67)
        assert space.is_possible(ret != 2.67)


@pytest.mark.parametrize(
    "concrete_x,ndigits",
    [
        (0.125, 2),
        (123456.0, -2),
        (5e-324, 309),
        (-2.6229075025237076e16, 848),
        (1.5, -400),
    ],
)
def test_real_float_round_ndigits(concrete_x, ndigits, space):
    with NoTracing():
        x = RealBasedSymbolicFloat("x")
    with ResumedTracing():
        space.add(x == concrete_x)
        ret = realize(round(x, ndigits))
    assert ret == round(concrete_x, ndigits)


def test_float_round_ndigits_overflow(space):
    with NoTracing():
        x = PreciseIeeeSymbolicFloat("x")
    with ResumedTracing():
        space.add(x == 1.7976931348623157e308)
        with pytest.raises(OverflowError):
            round(x, -308)


@pytest.mark.parametrize("concrete_x", [0.0, -0.0, 5e-324, -1e-310, 0.1, 6.0, 1e300])
def test_ieee_float_as_integer_ratio(concrete_x, space):
    x = _pinned_ieee_float(space, concrete_x)
    with ResumedTracing():
        ratio = deep_realize(x.as_integer_ratio())
    assert ratio == concrete_x.as_integer_ratio()


def test_ieee_float_as_integer_ratio_without_bit_patterns(space, monkeypatch):
    def unsupported(expr):
        raise CrosshairUnsupported

    monkeypatch.setattr(smt, "fp_to_ieee_bv", unsupported)
    x = _pinned_ieee_float(space, 0.375)
    with ResumedTracing():
        assert x.as_integer_ratio() == (3, 8)


def test_ieee_float_as_integer_ratio_stays_symbolic(space):
    with NoTracing():
        x = PreciseIeeeSymbolicFloat("x")
    with ResumedTracing():
        space.add(x > 0.25)
        space.add(x < 0.5)
        _, denominator = x.as_integer_ratio()
        assert space.is_possible(denominator == 8)
        assert not space.is_possible(denominator == 6)
        assert space.is_possible(x != 0.375)


def test_numeric_right_operand_subclass_overrides(space):
    class Perm(enum.IntFlag):
        R = 4
        W = 2

    class MyInt(int):
        def __radd__(self, other):
            return MyInt(int(other) + int(self))

        def __eq__(self, other):
            return "eq_override"

        def __gt__(self, other):
            return "gt_override"

        def __rdivmod__(self, other):
            return ("dm", int(other), int(self))

    class FallbackInt(int):
        def __radd__(self, other):
            return NotImplemented

    class MyFloat(float):
        def __radd__(self, other):
            return MyFloat(float(other) + float(self))

    mode = proxy_for_type(int, "mode")
    other_mode = proxy_for_type(int, "other_mode")
    flag = proxy_for_type(bool, "flag")
    flt = proxy_for_type(float, "flt")
    with ResumedTracing():
        space.add(0 <= mode)
        space.add(mode <= 7)
        combined = mode | Perm.R
        assert isinstance(combined, Perm)
        assert type(flag | Perm.R) is int

        added = mode + MyInt(1)
        assert type(added) is MyInt
        assert (mode == MyInt(1)) == "eq_override"
        assert (mode < MyInt(100)) == "gt_override"
        assert divmod(mode, MyInt(2))[0] == "dm"

        fallback = other_mode + FallbackInt(3)
        assert space.is_possible(fallback == 5)
        assert type(flag + MyInt(1)) is int

        assert type(flt + MyFloat(1.5)) is MyFloat
        assert type(mode + MyFloat(1.5)) is MyFloat


def test_intflag_or_with_symbolic_int_confirmed():
    class Perm(enum.IntFlag):
        R = 4
        W = 2

    # Warm Python 3.10's lazy IntFlag._value2member_map_ cache so symbolic
    # iterations do not mutate the enum class dict mid-analysis.
    for v in range(8):
        Perm(v)

    def f(mode: int) -> bool:
        """
        pre: 0 <= mode <= 7
        post: _
        """
        return isinstance(mode | Perm.R, Perm)

    check_states(f, CONFIRMED)
