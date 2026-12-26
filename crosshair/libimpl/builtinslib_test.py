# -*- coding: utf-8 -*-

import ast
import collections.abc
import copy
import dataclasses
import enum
import inspect
import math
import operator
import re
import sys
from abc import ABC, abstractmethod
from array import array
from bisect import bisect_left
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
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Set,
    SupportsAbs,
    SupportsBytes,
    SupportsFloat,
    SupportsInt,
    SupportsRound,
    Tuple,
    Type,
    TypedDict,
    TypeVar,
    Union,
    get_type_hints,
)
from unittest.mock import patch

import pytest
import typing_extensions

from crosshair import smt, type_repo
from crosshair.behavior_compare import compare_returns, summarize_execution
from crosshair.core import (
    analyze_function,
    deep_realize,
    pin_to,
    proxy_for_type,
    realize,
    smt_for_python_eq,
    smt_for_unification,
    standalone_statespace,
)
from crosshair.core_and_libs import run_checkables
from crosshair.dynamic_typing import origin_of
from crosshair.libimpl.builtinslib import (
    _INT_TO_FLOAT_OVERFLOW_BOUNDARY,
    LazyIntSymbolicStr,
    ModelingDirector,
    PreciseIeeeSymbolicFloat,
    RealBasedSymbolicFloat,
    SymbolicArrayBasedUniformTuple,
    SymbolicBool,
    SymbolicBoundedInt,
    SymbolicBoundedIntTuple,
    SymbolicByteArray,
    SymbolicBytes,
    SymbolicInt,
    SymbolicList,
    SymbolicObject,
    SymbolicRange,
    SymbolicType,
    crosshair_types_for_python_type,
    smt_not,
)
from crosshair.options import AnalysisOptionSet
from crosshair.statespace import (
    CANNOT_CONFIRM,
    CONFIRMED,
    EXEC_ERR,
    POST_FAIL,
    MessageType,
    StateSpace,
)
from crosshair.test_util import check_exec_err, check_messages, check_states
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import (
    CrossHairInternal,
    CrosshairUnsupported,
    CrossHairValue,
    IgnoreAttempt,
)


class Cat:
    def size(self) -> int:
        return 1


class BiggerCat(Cat):
    def size(self) -> int:
        return 2


class AbstractBase(ABC):
    @abstractmethod
    def do(self):
        pass


class ConcreteSubclass(AbstractBase):
    def do(self):
        pass


# Type repo doesn't load crosshair classes by default; load manually:
type_repo._add_class(AbstractBase)
type_repo._add_class(ConcreteSubclass)


class Color(enum.Enum):
    RED = 0
    BLUE = 1
    GREEN = 2


@dataclasses.dataclass
class SmokeDetector:
    """inv: not (self._is_plugged_in and self._in_original_packaging)"""

    _in_original_packaging: bool
    _is_plugged_in: bool

    def signaling_alarm(self, air_samples: List[str]) -> bool:
        """
        pre: self._is_plugged_in
        post: implies('smoke' in air_samples, _ == True)
        """
        return "smoke" in air_samples


class Movie(TypedDict):
    name: str
    year: int


INF = float("inf")
NAN = float("nan")


def test_crosshair_types_for_python_type() -> None:
    assert SymbolicInt in [t for t, _ in crosshair_types_for_python_type(int)]
    assert crosshair_types_for_python_type(SmokeDetector) == ()


def test_isinstance():
    with standalone_statespace:
        with NoTracing():
            f = RealBasedSymbolicFloat("f")
        assert isinstance(f, float)
        assert not isinstance(f, int)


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


@pytest.mark.demo
def test_range() -> None:
    def f(n: int) -> Sequence[int]:
        """
        Can the length of range() be different than the integer we pass to it?

        post: len(_) == n
        """
        return range(n)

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


def test_bytes_fromhex_uppercase(space: StateSpace) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == "A0fF")
        v = bytes.fromhex(s)
        assert realize(v == b"\xa0\xff")


def test_int_from_byte_iterator(space) -> None:
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 2)
        number = int.from_bytes(iter(byts), byteorder="little")
        assert space.is_possible(number == 5)


def test_int_from_bytes(space) -> None:
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 2)
        number = int.from_bytes(byts, byteorder="little")
        assert space.is_possible(number == 5)


@pytest.mark.parametrize(
    "data,byteorder,signed,expected",
    [
        # Regression: low byte 0x80 alone must not sign-extend the whole width;
        # a buggy implementation returned -65408 (128 - 65536) here.
        (b"\x00\x80", "big", True, 128),
        (b"\xff\x80", "big", True, -128),
        (b"\x80\x00", "big", True, -32768),
        (b"\x80\x00", "little", True, 128),
        (b"\x00\x80", "little", True, -32768),
        (b"\x7f\xff", "big", True, 32767),
    ],
)
def test_int_from_bytes_signed_multibyte_matches_cpython(
    data: bytes,
    byteorder: Literal["big", "little"],
    signed: bool,
    expected: int,
    space: StateSpace,
) -> None:
    """Signed int.from_bytes must use two's complement over the full width (CPython)."""
    with ResumedTracing():
        assert int.from_bytes(data, byteorder, signed=signed) == expected


def test_int_from_bytes_rejects_out_of_range_values(space):
    with ResumedTracing():
        with pytest.raises(ValueError):
            int.from_bytes([1, 256], "big")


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


def test_symbolic_type_reports_realized_doc(space):
    t = proxy_for_type(type, "t")
    with ResumedTracing():
        doc = t.__doc__
    assert doc == realize(t).__doc__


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


@pytest.mark.parametrize("other", ["ab", 7, 1.5, True, [1, "a"]])
def test_symbolic_bounded_int_tuple_rejects_incompatible_unification_values(
    space, other
):
    sym = SymbolicBoundedIntTuple([(0, 255)], "sym")
    assert sym._smt_for_python_eq(other) is None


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


def test_str___bool__() -> None:
    def f(a: str) -> str:
        """post: a"""
        return a

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_str___mul___method() -> None:
    def f(a: str) -> str:
        """
        Can this string-trippling-function produce a 6-character string?

        post: len(_) != 6
        """
        return 3 * a

    check_states(f, POST_FAIL)


def test_str___mul___ok(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        space.add(len(a) == 2)
        assert not space.is_possible(len(a * 3 + 2 * a) != 10)


def test_str___mul___by_symbolic_fail() -> None:
    def f(i: int) -> str:
        """post: len(_) != 6"""
        return "a\x00b" * i

    check_states(f, POST_FAIL)


def test_str___mul___full_symbolic_multiply_unknown() -> None:
    def f(s: str, i: int) -> str:
        """
        pre: s and i > 0
        post: _[0] == s[0]
        """
        return s * i

    check_states(f, CANNOT_CONFIRM)


def test_str___add___prefixing_fail() -> None:
    def f(a: str, indent: bool) -> str:
        """post: len(_) == len(a) + indent"""
        return ("  " if indent else "") + a

    check_states(f, POST_FAIL)


def test_str___add___prefixing_ok() -> None:
    def f(a: str, indent: bool) -> str:
        """post: len(_) == len(a) + (2 if indent else 0)"""
        return ("  " if indent else "") + a

    check_states(f, CONFIRMED)


@pytest.mark.demo
def test_str___contains___method() -> None:
    def f(a: str) -> str:
        """
        What 3 characters can we append to "purple" so that the result contains "please"?

        pre: len(a) == 3
        post: "please" not in _
        """
        return "purple" + a

    check_states(f, POST_FAIL)


def test_str_slice_equals_literal_forks_once(space) -> None:
    with NoTracing():
        string = proxy_for_type(str, "string")
    with ResumedTracing():
        space.add(len(string) >= 5)
        head = string[0:5]
        nodes_before = len(space.choices_made)
        is_false = head == "false"
        assert len(space.choices_made) == nodes_before
        assert space.is_possible(is_false)
        assert space.is_possible(not is_false)
        assert head != "no"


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


def test_int_keyed_dict_lookup_with_non_integral_float(space):
    sym = proxy_for_type(Dict[int, int], "sym")
    with ResumedTracing():
        pin_to(sym, {1: 2})
        with pytest.raises(KeyError):
            sym[1.5]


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


@pytest.mark.parametrize("missing", [1.5, float("nan"), float("inf")])
def test_int_keyed_dict_get_with_float(space, missing):
    sym = proxy_for_type(Dict[int, int], "sym")
    with ResumedTracing():
        pin_to(sym, {1: 2})
        assert sym.get(missing) is None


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


def _symbolic_one_two(space, typ):
    with NoTracing():
        seq = proxy_for_type(typ, "seq" + space.uniq())
    space.add(len(seq) == 2)
    space.add(seq[0] == 1)
    space.add(seq[1] == 2)
    return seq


@pytest.mark.parametrize("source_type", [None, Tuple[int, ...], List[int]])
@pytest.mark.parametrize("other_type", [None, bytes])
def test_bytearray_equality_ignores_storage_type(source_type, other_type):
    with standalone_statespace as space:
        if source_type is None:
            source = (1, 2)
        else:
            source = _symbolic_one_two(space, source_type)
        if other_type is None:
            other = b"\x01\x02"
        else:
            other = _symbolic_one_two(space, other_type)
        assert bytearray(source) == other


def test_bytearray_equals_other_byte_containers():
    with standalone_statespace:
        assert bytearray(range(1, 3)) == b"\x01\x02"
        assert bytearray([1, 2]) == array("B", [1, 2])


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


@pytest.mark.parametrize("typ", [List[int], Tuple[int, ...]])
def test_symbolic_sequences_with_equal_items_are_equal(space, typ):
    first = proxy_for_type(typ, "first")
    second = proxy_for_type(typ, "second")
    with ResumedTracing():
        space.add(len(first) == 1)
        space.add(len(second) == 1)
        space.add(first[0] == 5)
        space.add(second[0] == 5)
        assert not space.is_possible(smt_not(first == second))


def test_symbolic_dicts_with_different_key_types_can_be_equal():
    with standalone_statespace as space:
        with NoTracing():
            int_keyed = proxy_for_type(Dict[int, int], "int_keyed")
            float_keyed = proxy_for_type(Dict[float, int], "float_keyed")
        space.add(len(int_keyed) == 0)
        space.add(len(float_keyed) == 0)
        assert int_keyed == float_keyed


def test_str_find_does_not_realize_string_length() -> None:
    def f(a: str) -> str:
        """post: len(_) != 100"""
        a.find("abc")
        return a

    check_states(f, POST_FAIL)


def test_str_find_with_limits_ok(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        assert not space.is_possible(a.find("abc", 1, 3) != -1)


@pytest.mark.parametrize("method", ["find", "rfind", "count"])
def test_str_search_with_end_stays_symbolic(space, method) -> None:
    string = proxy_for_type(str, "string")
    with ResumedTracing():
        space.add(len(string) >= 4)
        result = getattr(string, method)("\n", 0, 4)
        results = [r for r in (-1, 0, 1, 2, 3) if space.is_possible(result == r)]
        if method == "count":
            assert results == [0, 1, 2, 3]
        else:
            assert results == [-1, 0, 1, 2, 3]


@pytest.mark.parametrize("method", ["find", "rfind"])
def test_bytes_search_with_end_stays_symbolic(space, method) -> None:
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        space.add(len(b) >= 3)
        result = getattr(b, method)(b"ab", 0, 3)
        assert space.is_possible(result == -1)
        assert space.is_possible(result == 0)
        assert space.is_possible(result == 1)


def test_str_find_with_negative_limits_fail(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        assert space.is_possible(a.find("ab", -2, 3) != -1)


def test_str_ljust_fail() -> None:
    def f(s: str) -> str:
        """post: len(_) == len(s)"""
        return s.ljust(3, " ")

    check_states(f, POST_FAIL)


def test_str_rfind_with_limits_ok(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        assert not space.is_possible(a.rfind("abc", 1, 3) != -1)


def test_str_rfind_with_negative_limits_fail(space) -> None:
    a = proxy_for_type(str, "a")
    with ResumedTracing():
        assert space.is_possible(a.rfind("ab", -2, 3) != -1)


def test_str_rindex_fail() -> None:
    def f(a: str) -> int:
        """post: _ != 2"""
        try:
            return a.rindex("abc")
        except ValueError:
            return 0

    check_states(f, POST_FAIL)


def test_str_rindex_err() -> None:
    def f(a: str) -> int:
        """post: True"""
        return a.rindex("abc", 1, 3)

    check_states(f, EXEC_ERR)


def test_str_rjust_fail() -> None:
    def f(s: str) -> str:
        """post: len(_) == len(s)"""
        return s.rjust(3, "x")

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_str_replace_method() -> None:
    def f(a: str) -> str:
        """
        Can this function return a changed string?

        post: _ == a
        """
        return a.replace("abc", "x", 1)

    check_states(f, POST_FAIL)


def test_str_startswith(space) -> None:
    symbolic_char = proxy_for_type(str, "x")
    symbolic_empty = proxy_for_type(str, "y")
    with ResumedTracing():
        space.add(len(symbolic_char) == 1)
        space.add(len(symbolic_empty) == 0)
        assert symbolic_char.startswith(symbolic_empty)
        assert symbolic_char.startswith(symbolic_char)
        assert symbolic_char.startswith(("foo", symbolic_empty))
        assert not symbolic_char.startswith(("foo", "bar"))
        assert symbolic_char.startswith(("", "bar"))
        assert symbolic_char.startswith("")
        assert symbolic_char.startswith(symbolic_empty, 1)
        assert symbolic_char.startswith(symbolic_empty, 1, 1)
        assert str.startswith(symbolic_char, symbolic_empty)
        assert "foo".startswith(symbolic_empty)
        assert not "".startswith(symbolic_char)

        # Yes, the empty string is findable off the left side but not the right
        assert "x".startswith("", -10, -9)
        assert symbolic_char.startswith(symbolic_empty, -10, -9)
        assert not "x".startswith("", 9, 10)
        assert not symbolic_char.startswith(symbolic_empty, 9, 10)


def test_bytes_startswith(space):
    # Regression: pre-3.12 (no PEP 688 buffer protocol) a symbolic-bytes argument
    # reached CPython's bytes.startswith/endswith unrealized and raised TypeError
    # ("first arg must be bytes ... not SymbolicBytes"); AbcString.startswith /
    # endswith now realize the affix first.
    symbolic = proxy_for_type(bytes, "x")
    symbolic_empty = proxy_for_type(bytes, "y")
    with ResumedTracing():
        space.add(len(symbolic) == 1)
        space.add(len(symbolic_empty) == 0)
        assert symbolic.startswith(symbolic_empty)  # empty prefix always matches
        assert symbolic.startswith(symbolic)  # a value starts/ends with itself
        assert symbolic.endswith(symbolic)
        assert symbolic.startswith((b"zz", symbolic_empty))  # tuple-of-prefixes form
        assert not symbolic.startswith((b"zz", b"qq"))
        assert symbolic.removeprefix(symbolic_empty) == symbolic


def test_symbolic_bytes_find_inverts():
    # The bytes search family now runs symbolically (over the shared AbcString
    # codepoint algorithms) instead of realizing the whole value, so CrossHair
    # can invert it: find a bytes whose b"xy" sits at index 2.
    def f(a: bytes) -> int:
        """post: a.find(b'xy') != 2"""
        return a.find(b"xy")

    check_states(f, POST_FAIL)


def test_symbolic_bytes_replace_inverts(space):
    a = proxy_for_type(bytes, "a")
    with ResumedTracing():
        space.add(len(a) == 2)
        assert space.is_possible(a.replace(b"a", b"b") == b"bb")


def test_symbolic_bytearray_count_inverts():
    def f(a: bytearray) -> int:
        """post: a.count(b'a') != 2"""
        return a.count(b"a")

    check_states(f, POST_FAIL)


def test_symbolic_bytes_lower_inverts():
    # bytes/bytearray case + whitespace transforms now run symbolically (ASCII
    # only -- no Unicode tables), instead of realizing the whole value, so
    # CrossHair can invert them.
    def f(a: bytes) -> bytes:
        """
        pre: len(a) == 2
        post: _ != b'hi'
        """
        return a.lower()

    check_states(f, POST_FAIL)


def test_symbolic_bytes_strip_inverts():
    def f(a: bytes) -> bytes:
        """
        pre: len(a) == 4
        post: _ != b'ab'
        """
        return a.strip()

    check_states(f, POST_FAIL)


def test_symbolic_bytearray_swapcase_inverts():
    def f(a: bytearray) -> bytearray:
        """
        pre: len(a) == 2
        post: _ != bytearray(b'aB')
        """
        return a.swapcase()

    check_states(f, POST_FAIL)


def test_bytes_transforms_match_cpython(space):
    # The symbolic transforms must agree with CPython (ASCII-only case mapping;
    # whitespace = {\\t \\n \\v \\f \\r space}).  Pin a symbolic 3-byte value and
    # compare each op against the realized concrete result.
    for idx, raw in enumerate((b"Ab \t", b"xYz", b"\x00A z", b"   ", b"")):
        sym = proxy_for_type(bytes, f"s{idx}")  # fresh name: don't pile
        with ResumedTracing():  # contradictory constraints on one space
            space.add(len(sym) == len(raw))
            for i, byte in enumerate(raw):
                space.add(sym[i] == byte)
            assert realize(sym.lower()) == raw.lower()
            assert realize(sym.upper()) == raw.upper()
            assert realize(sym.swapcase()) == raw.swapcase()
            assert realize(sym.strip()) == raw.strip()
            assert realize(sym.lstrip()) == raw.lstrip()
            assert realize(sym.rstrip()) == raw.rstrip()
            assert realize(sym.strip(b"ab")) == raw.strip(b"ab")


def test_symbolic_bytearray_methods_return_bytearray(space):
    raw = bytearray(b"Ab\tCd\nEf")
    ba = proxy_for_type(bytearray, "ba")
    with ResumedTracing():
        space.add(len(ba) == len(raw))
        for i, byte in enumerate(raw):
            space.add(ba[i] == byte)
        for result, expected in (
            (ba.capitalize(), raw.capitalize()),
            (ba.center(12), raw.center(12)),
            (ba.expandtabs(), raw.expandtabs()),
            (ba.join([b"a", b"b"]), raw.join([b"a", b"b"])),
            (ba.ljust(12), raw.ljust(12)),
            (ba.rjust(12), raw.rjust(12)),
            (ba.title(), raw.title()),
            (ba.zfill(12), raw.zfill(12)),
            (ba.strip(b"Ab"), raw.strip(b"Ab")),
            (ba.lstrip(b"Ab"), raw.lstrip(b"Ab")),
            (ba.rstrip(b"Ef"), raw.rstrip(b"Ef")),
            (ba.replace(b"C", b"c"), raw.replace(b"C", b"c")),
        ):
            assert type(result) is bytearray
            assert realize(result) == expected
        for result, expected in (
            (ba.split(), raw.split()),
            (ba.rsplit(), raw.rsplit()),
            (ba.splitlines(), raw.splitlines()),
        ):
            assert all(type(part) is bytearray for part in result)
            assert realize(result) == expected
        for result, expected in (
            (ba.partition(b"C"), raw.partition(b"C")),
            (ba.rpartition(b"C"), raw.rpartition(b"C")),
        ):
            assert all(type(part) is bytearray for part in result)
            assert realize(result) == expected


@pytest.mark.skipif(
    sys.version_info < (3, 15), reason="bytearray.take_bytes requires 3.15+"
)
@pytest.mark.parametrize("n", [None, 0, 2, 4, -1, -4, 5, -5, True, 1.5, "a"])
def test_symbolic_bytearray_take_bytes(space, n):
    raw = bytearray(b"abcd")
    ba = proxy_for_type(bytearray, "ba")
    with ResumedTracing():
        space.add(len(ba) == len(raw))
        for i, byte in enumerate(raw):
            space.add(ba[i] == byte)
        try:
            taken = ba.take_bytes(n)
        except (IndexError, TypeError) as exc:
            with pytest.raises(type(exc)):
                raw.take_bytes(n)
            assert realize(ba) == b"abcd"
        else:
            assert type(taken) is bytes
            assert realize(taken) == raw.take_bytes(n)
            assert realize(ba) == raw


def test_bytes_strip_rejects_int_chars(space):
    # Unlike the search family, strip does NOT accept an int -- chars must be a
    # bytes-like object (matching CPython bytes.strip).
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        with pytest.raises(TypeError):
            b.strip(0)


def test_bytes_search_accepts_int_byte_value(space):
    # bytes/bytearray find/index/count accept a single int byte value (unlike
    # startswith/replace); an out-of-range int is a ValueError.
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        b.find(0)  # no TypeError -- an int byte value is a valid needle
        b.count(255)
        with pytest.raises(ValueError):
            b.find(256)
        with pytest.raises(TypeError):
            b.startswith(0)  # startswith does NOT accept an int


@pytest.mark.parametrize("typ", [bytes, bytearray])
@pytest.mark.parametrize(
    "method,args",
    [
        ("find", (b"bc",)),
        ("rfind", (b"bc",)),
        ("index", (b"bc",)),
        ("rindex", (b"bc",)),
        ("count", (b"ab",)),
        ("removeprefix", (b"ab",)),
        ("removesuffix", (b"ab",)),
        ("strip", (b"ab",)),
        ("replace", (b"bc", b"X")),
        ("split", (b"c",)),
        ("rsplit", (b"c",)),
    ],
)
def test_bytes_method_solves_for_argument(typ, method, args):
    receiver = typ(b"abcab")
    target = getattr(receiver, method)(*args)

    def f(arg: bytes):
        """
        raises: ValueError
        post: _
        """
        return getattr(receiver, method)(arg, *args[1:]) != target

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("typ", [bytes, bytearray])
def test_bytes_join_solves_for_separator(typ):
    def f(sep: typ):
        """post: _ != b'a-+b-+c'"""
        return sep.join([b"a", b"b", b"c"])  # type: ignore

    check_states(f, POST_FAIL)


def test_bytes_method_rejects_receiver_of_other_type(space):
    arg = proxy_for_type(bytes, "arg")
    with ResumedTracing():
        with pytest.raises(TypeError):
            bytes.find(bytearray(b"ab"), arg)


def test_bytearray_remove_symbolic(space):
    # Regression: bytearray.remove(value) searches via index(int); the shared
    # search family must accept that int argument rather than raising TypeError.
    ba = proxy_for_type(bytearray, "ba")
    with ResumedTracing():
        space.add(len(ba) == 3)
        try:
            ba.remove(ba[0])
        except ValueError:
            pass  # acceptable if the value isn't present after the mutation


@pytest.mark.demo
def test_str_index_method() -> None:
    def f(a: str) -> int:
        """
        Can we find "abc" at position 2?

        raises: ValueError
        post: _ != 2
        """
        return a.rindex("abc")

    check_states(f, POST_FAIL)


def test_str_index_err() -> None:
    def f(s1: str, s2: str) -> int:
        """
        pre: s1 == 'aba'
        pre: 'ab' in s2
        post: True
        """
        return s1.index(s2)

    # index() raises ValueError when a match isn't found:
    actual, expected = check_exec_err(f, "ValueError")
    assert actual == expected


def test_str_negative_index_slicing() -> None:
    def f(s: str) -> Tuple[str, str]:
        """post: sum(map(len, _)) == len(s) - 1"""
        idx = s.find(":")
        return (s[:idx], s[idx + 1 :])

    check_states(f, POST_FAIL)  # (fails when idx == -1)


def test_str_starts_and_ends_ok(space) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == "aba")
        assert s.startswith("ab")
        assert s.endswith("ba")


@pytest.mark.demo
def test_str_count_method() -> None:
    def f(s: str) -> int:
        """
        Can this function find two "a" characters?

        post: _ != 2
        """
        return s.count("a")

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_str_split_method() -> None:
    def f(s: str) -> list:
        """
        Does any string comma-split into "a" and "b"?

        post: _ != ['a', 'b']
        """
        return s.split(",")

    check_states(f, POST_FAIL)


def test_str_rsplit_fail() -> None:
    def f(s: str) -> list:
        """post: __return__ != ['a', 'b']"""
        return s.rsplit(":", 1)

    check_states(f, POST_FAIL)


@pytest.mark.parametrize(
    "text,method",
    [("Ab", "swapcase"), ("\u01f2", "swapcase"), ("A\u01f2", "title"), ("aA", "title")],
)
def test_str_case_conversion_matches_native(space, text, method) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == text)
        converted = getattr(s, method)()
        assert not space.is_possible(converted != getattr(text, method)())


def test_str_partition_ok(space) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 3)
        assert len(s.partition(":")) == 3


@pytest.mark.smoke
@pytest.mark.demo
def test_str_partition_method() -> None:
    def f(s: str) -> tuple:
        """
        Does any input to this partitioning yield ("a", "bc", "d")?

        post: _ != ("a", "bc", "d")
        """
        return s.partition("bc")

    check_states(f, POST_FAIL)


def test_str_rpartition_ok(space) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 2)
        assert len(s.rpartition(":")) == 3


def test_str_rpartition_fail() -> None:
    def f(s: str) -> tuple:
        """
        pre: len(s) == 4
        post: _ != ("abb", "b", "")
        """
        return s.rpartition("b")

    check_states(f, POST_FAIL)


def test_str___ge___fail() -> None:
    def f(s1: str, s2: str) -> bool:
        """post: _"""
        return s1 >= s2

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_str___le___method() -> None:
    def f(a: str, b: str) -> bool:
        """
        Can a be greater than b, even though its first charater is not?

        pre: a[0] <= b[0]
        post: _
        """
        return a <= b

    check_states(f, POST_FAIL)


def test_str_realized_compare() -> None:
    def f(a: str, b: str) -> bool:
        """
        post: implies(_, a == b)
        """
        return realize(a) == b

    check_states(f, CANNOT_CONFIRM)


def test_str_int_comparison(space) -> None:
    a = proxy_for_type(int, "a")
    b = proxy_for_type(str, "b")
    with ResumedTracing():
        assert a != b
        assert b != a
        assert not (a == b)
        assert not (b == a)


def test_str_formatting_wrong_key() -> None:
    def f(o: object) -> str:
        """post: True"""
        return "object of type {typ} with repr {zzzzz}".format(  # type: ignore
            typ=type(o), rep=repr(o)
        )

    check_states(f, EXEC_ERR)


def test_str_format_symbolic_format() -> None:
    def f(fmt: str) -> str:
        """
        pre: '{}' in fmt
        post: True
        """
        return fmt.format(ver=sys.version, platform=sys.platform)

    check_states(f, EXEC_ERR)


def test_str_format_percent_unknown() -> None:
    def f(fmt: str) -> str:
        """
        pre: '%' not in fmt
        post: True
        """
        return fmt % ()

    check_states(f, CANNOT_CONFIRM)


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


def test_sys_intern_symbolic_str(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        assert sys.intern(s) is s


def test_sys_intern_concrete_str(space):
    s = "".join(["not", "_yet_interned"])
    with ResumedTracing():
        assert sys.intern(s) is sys.intern("not_yet_interned")


@pytest.mark.demo
def test_str_join_method() -> None:
    def f(items: List[str]) -> str:
        """
        Any inputs that produce a 5-character string?

        pre: len(items) == 2
        post: len(_) != 5
        """
        return "and".join(items)

    check_states(f, POST_FAIL)


def test_str_upper_fail() -> None:
    def f(s: str) -> str:
        """
        Does any character uppercase to "F"?

        pre: len(s) == 1
        pre: s != "F"
        post: __return__ != "F"
        """
        return s.upper()

    # TODO: make this use case more efficient.
    options = AnalysisOptionSet(per_path_timeout=20.0)
    check_states(f, POST_FAIL, options)


def test_csv_example() -> None:
    def f(lines: List[str]) -> List[str]:
        """
        pre: all(',' in line for line in lines)
        post: __return__ == [line.split(',')[0] for line in lines]
        """
        return [line[: line.index(",")] for line in lines]

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.demo
def test_str_zfill_method() -> None:
    def f(s: str) -> str:
        """
        Can zero-filling a two-character string produce "0ab"?

        pre: len(s) == 2
        post: _ != "0ab"
        """
        return s.zfill(3)

    check_states(f, POST_FAIL)


@pytest.mark.demo("yellow")
def test_str_format_method() -> None:
    def f(s: str) -> str:
        """
        Does any substitution produce the string "abcdef"?

        NOTE: CrossHair will not be effective with a symbolic template string;
        e.g. trying to solve s.format("cd") is much more difficult.

        post: _ != "abcdef"
        """
        return "ab{}ef".format(s)

    check_states(f, POST_FAIL)


def test_str_constructor() -> None:
    with standalone_statespace as space:
        with NoTracing():
            x = LazyIntSymbolicStr("x")
        assert str(x) is x


def test_str_str() -> None:
    with standalone_statespace:
        with NoTracing():
            x = LazyIntSymbolicStr("x")
        strx = x.__str__()
        with NoTracing():
            assert isinstance(strx, str)


def test_str_center():
    with standalone_statespace as space:
        with NoTracing():
            string = LazyIntSymbolicStr("string")
            fillch = LazyIntSymbolicStr("fillch")
            sz = SymbolicInt("sz")
            sz6 = SymbolicInt("sz6")
        space.add(string.__len__() == 3)
        space.add(fillch.__len__() == 1)
        space.add(sz > 5)
        space.add(sz6 == 6)
        assert "boo".center(sz6) == " boo  "
        symbolic_centered = "boo".center(sz, fillch)
        starts_with_nonfill = ord(symbolic_centered[0]) != ord(fillch)
        assert not space.is_possible(starts_with_nonfill)


def test_str_map_chars() -> None:
    with standalone_statespace:
        with NoTracing():
            string = LazyIntSymbolicStr(list(map(ord, "ab")))
        codepoints = list(map(ord, string))


@pytest.mark.demo
def test_str___add___method() -> None:
    def f(s: str) -> str:
        """
        Can any input make this function return "Hello World"?

        post: _ != "Hello World"
        """
        return s + "World"

    check_states(f, POST_FAIL)


def test_str_bool():
    with standalone_statespace as space, NoTracing():
        a = LazyIntSymbolicStr("a")
        with ResumedTracing():
            space.add(a.__len__() > 0)
            assert bool(a)
            # Can we retain our symbolic state after forcing a positive truthiness?:
            assert space.is_possible(a == "this")
            assert space.is_possible(a == "that")


def test_str_eq():
    with standalone_statespace, NoTracing():
        assert LazyIntSymbolicStr([]) == ""


def test_str_getitem():
    with standalone_statespace, NoTracing():
        assert LazyIntSymbolicStr(list(map(ord, "abc")))[0] == "a"
        assert LazyIntSymbolicStr(list(map(ord, "abc")))[-1] == "c"
        assert LazyIntSymbolicStr(list(map(ord, "abc")))[-5:2] == "ab"


def test_str_filter():
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "  ")))
        with ResumedTracing():
            ret = list(filter(str.isspace, [string]))
        assert ret == [string]


def test_str_rstrip_of_a_long_trailing_run(space):
    raw = "x" + " " * (sys.getrecursionlimit() * 2)
    string = LazyIntSymbolicStr([ord(ch) for ch in raw])
    with ResumedTracing():
        stripped = string.rstrip()
    assert realize(stripped) == "x"


def test_str_filter_with_none():
    with standalone_statespace as space, NoTracing():
        string = LazyIntSymbolicStr([ord("a")])
        truthyint = proxy_for_type(int, "truthyint")
        falseyint = proxy_for_type(int, "falseyint")
        with ResumedTracing():
            space.add(truthyint == 10)
            space.add(falseyint == 0)
            ret = deep_realize(list(filter(None, [falseyint, 42, 0, truthyint])))
        assert ret == [42, 10]


def test_str_find() -> None:
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "aabc")))
        assert string.find("ab") == 1


def test_str_find_symbolic() -> None:
    def f(s: str) -> int:
        """
        pre: len(s) == 3
        post: _ == -1
        """
        return "haystack".find(s)

    check_states(f, POST_FAIL)


def test_str_find_notfound() -> None:
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr([])
        assert string.find("abc", 1, 3) == -1


def test_str_format_basic():
    with standalone_statespace as space:
        with NoTracing():
            s = LazyIntSymbolicStr("s")
        space.add(s.__len__() == 1)
        assert space.is_possible(s == "z")
        assert space.is_possible(ord("a{0}c".format(s)[1]) == ord("b"))


def test_str_format_map():
    with standalone_statespace as space:
        with NoTracing():
            s = LazyIntSymbolicStr("s")
        space.add(s.__len__() == 1)
        assert space.is_possible(s == "z")
        assert space.is_possible(ord("a{foo}c".format_map({"foo": s})[1]) == ord("b"))


def test_str_format_self_keyword():
    with standalone_statespace as space:
        with NoTracing():
            s = LazyIntSymbolicStr("s")
        space.add(s.__len__() == 1)
        assert space.is_possible(ord("a{self}c".format(self=s)[1]) == ord("b"))


def test_str_rfind() -> None:
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "ababb")))
        assert string.rfind("ab") == 2


def test_str_rfind_notfound() -> None:
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "ababb")))
        assert string.rfind("ba", 3) == -1


def test_str_split_limits():
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "a:b:c")))
        parts = realize(string.split(":", 1))
        assert parts == ["a", "b:c"]
        parts = realize(string.split(":"))
        assert parts == ["a", "b", "c"]


def test_str_split_no_sep_preserves_symbolics(space):
    string = LazyIntSymbolicStr(list(map(ord, "a b")))
    with ResumedTracing():
        parts = string.split()
        a, b = parts
    assert isinstance(a, LazyIntSymbolicStr)
    assert isinstance(b, LazyIntSymbolicStr)
    assert realize(a) == "a"
    assert realize(b) == "b"


@pytest.mark.parametrize("mx", (-1, 0, 1, 2))
def test_str_split_no_sep_matches_python(mx, space):
    string = "a b c"
    sym = LazyIntSymbolicStr(list(map(ord, string)))
    with ResumedTracing():
        assert realize(sym.split(maxsplit=mx)) == string.split(maxsplit=mx)


@pytest.mark.parametrize("mx", (-1, 0, 1, 2, 3))
def test_str_rsplit_no_sep_matches_python(mx, space):
    s = "a b c d"
    sym = LazyIntSymbolicStr(list(map(ord, s)))
    with ResumedTracing():
        assert sym.rsplit(maxsplit=mx) == s.rsplit(maxsplit=mx)


@pytest.mark.parametrize("string", ("¡\t", "  a  ", "\t¡", "a  ", "a b"))
def test_str_split_no_sep_maxsplit_zero_vs_python(string, space):
    # maxsplit==0: CPython uses lstrip only (split) / rstrip only (rsplit), not full strip.
    expected_split = string.split(maxsplit=0)
    expected_rsplit = string.rsplit(maxsplit=0)
    sym = LazyIntSymbolicStr(list(map(ord, string)))
    with ResumedTracing():
        assert realize(sym.split(maxsplit=0)) == expected_split
        assert realize(sym.rsplit(maxsplit=0)) == expected_rsplit


_SYMBOLIC_TEXT_TYPES = {
    str: LazyIntSymbolicStr,
    bytes: SymbolicBytes,
    bytearray: SymbolicByteArray,
}


def _symbolic_text(typ, text: str):
    raw = text if typ is str else typ(text.encode("latin-1"))
    return raw, _SYMBOLIC_TEXT_TYPES[typ]._ch_create_from_literal(raw)  # type: ignore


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


def test_str_rsplit():
    with standalone_statespace, NoTracing():
        string = LazyIntSymbolicStr(list(map(ord, "a:b:c")))
        parts = realize(string.rsplit(":", 1))
        assert parts == ["a:b", "c"]


def test_str_contains():
    with standalone_statespace:
        with NoTracing():
            small = LazyIntSymbolicStr([ord("b"), ord("c")])
            big = LazyIntSymbolicStr([ord("a"), ord("b"), ord("c"), ord("d")])
        assert small in big
        assert big not in small
        assert small in "bc"
        assert small not in "b"
        assert "c" in small
        assert "cd" not in small


def test_str_contains_symbolic_slice_in_concrete(space):
    s = proxy_for_type(str, "s")
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(s == "abc")
        space.add(i == 1)
        assert s[i:] in "xbc"
        assert s[i:] not in "xyz"


def test_str_deep_realize():
    with standalone_statespace, NoTracing():
        a = LazyIntSymbolicStr("a")
        tupl = (a, (a,))
        realized = deep_realize(tupl)
    assert list(map(type, realized)) == [str, tuple]
    assert list(map(type, realized[1])) == [str]
    assert realized[0] is realized[1][0]


def test_str_strip():
    with standalone_statespace:
        with NoTracing():
            x = LazyIntSymbolicStr(list(map(ord, "  A b\n")))
        assert x.strip() == "A b"


def test_str_lower():
    chr_Idot = "\u0130"  # Capital I with dot above
    # (it's the only unicde char that lower()s to 2 characters)
    with standalone_statespace:
        with NoTracing():
            x = LazyIntSymbolicStr(list(map(ord, "Ab" + chr_Idot)))
        assert x.lower() == "abi\u0307"


def test_str_title():
    chr_lj = "\u01c9"  # "lj"
    chr_Lj = "\u01c8"  # "Lj" (different from "LJ", "\u01c7")
    with standalone_statespace:
        with NoTracing():
            lj = LazyIntSymbolicStr(list(map(ord, chr_lj)))
            lja_b = LazyIntSymbolicStr(list(map(ord, chr_lj + "a_b")))
        assert lja_b.title() == chr_Lj + "a_B"


@pytest.mark.parametrize("method_name", ["capitalize", "lower", "swapcase", "title"])
@pytest.mark.parametrize(
    "concrete",
    [
        "\u03a3",
        "\u03a3\u03a3",
        "A\u03a3",
        "a\u03a3 b",
        "A\u03a3b",
        "1\u03a3",
        "\ua7c9\u03a3",  # cased letter added in Unicode 14
        "A'\u0301\u03a3",  # case-ignorable punctuation and combining mark
        "A\u03a3.b",
        "A\u03a3.\u0301",
        "\u02b0\u03a3",  # cased, but also case-ignorable
    ],
)
def test_str_final_sigma(method_name, concrete):
    with standalone_statespace:
        with NoTracing():
            symbolic = LazyIntSymbolicStr(list(map(ord, concrete)))
        expected = getattr(concrete, method_name)()
        assert getattr(symbolic, method_name)() == expected


@pytest.mark.parametrize(
    "method_name",
    [
        "capitalize",
        "casefold",
        "isalnum",
        "isalpha",
        "isascii",
        "isdecimal",
        "isdigit",
        "islower",
        "isnumeric",
        "isprintable",
        "isspace",
        "istitle",
        "isupper",
        "lower",
        "splitlines",
        "swapcase",
        "title",
        "upper",
    ],
)
def test_str_unicode_method_does_not_realize(space, method_name):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 1)
        space.add(ord(s) >= ord("a"))
        space.add(ord(s) <= ord("z"))
        getattr(s, method_name)()
        assert space.is_possible(s == "a")
        assert space.is_possible(s == "b")


def test_str_translate_on_concrete_map(space):
    # Simple regression test for a previous crash in smt_fanout
    tmap = {ord("a"): ord("z")}
    thestring = proxy_for_type(str, "thestring")
    with ResumedTracing():
        space.add(len(thestring) > 0)
        thestring.translate(tmap)


@pytest.mark.parametrize("on_symbolic_str", [False, True])
def test_str_maketrans_accepts_symbolic_dict(space, on_symbolic_str):
    table = proxy_for_type(Dict[int, str], "table")
    receiver = proxy_for_type(str, "receiver") if on_symbolic_str else ""
    with ResumedTracing():
        result = receiver.maketrans(table)
    assert type(result) is dict
    assert result == deep_realize(table)


def test_str_maketrans_accepts_symbolic_strs(space):
    src = proxy_for_type(str, "src")
    dst = proxy_for_type(str, "dst")
    drop = proxy_for_type(str, "drop")
    with ResumedTracing():
        space.add(len(src) == len(dst))
        result = str.maketrans(src, dst, drop)
    assert result == str.maketrans(realize(src), realize(dst), realize(drop))


@pytest.mark.parametrize("typ", [bytes, bytearray])
def test_bytes_maketrans_on_symbolic(space, typ):
    receiver = proxy_for_type(typ, "receiver")
    src = proxy_for_type(bytes, "src")
    dst = proxy_for_type(bytes, "dst")
    with ResumedTracing():
        space.add(len(src) == len(dst))
        result = receiver.maketrans(src, dst)
    assert result == bytes.maketrans(realize(src), realize(dst))


def test_object_deep_realize():
    @dataclasses.dataclass
    class Container:
        contents: int

    with standalone_statespace as space, NoTracing():
        a = SymbolicObject("a", Container)
        shallow = realize(a)
        assert type(shallow) is Container
        assert type(shallow.contents) is not int
        deep = deep_realize(a)
        assert type(deep) is Container
        assert type(deep.contents) is int


def test_seq_string_deep_realize():
    with standalone_statespace as space:
        with NoTracing():
            tupl = SymbolicArrayBasedUniformTuple("s", List[str])
        space.add(len(tupl) == 2)
        with NoTracing():
            realized = deep_realize(tupl)
    assert list(map(type, realized)) == [str, str]


@pytest.mark.demo
def test_tuple___add___method():
    def f(a: Tuple[int, ...]):
        """
        Can we get this function to return (1, 2, 3, 4)?

        post: _ != (1, 2, 3, 4)
        """
        return (1,) + a + (4,)

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_tuple___getitem___method() -> None:
    def f(t: Tuple[int, ...], idx: int) -> int:
        """
        Can we find 42 in the given tuple at the given index?

        pre: idx >= 0 and idx < len(t)
        post: _ != 42
        """
        return t[idx]

    check_states(f, POST_FAIL)


@pytest.mark.parametrize(
    "start, stop, step",
    [
        (-5, 2, None),
        (-3, 3, None),
        (-10, 1, None),
        (None, None, -1),
        (None, 2, -1),
        (4, None, -1),
        (4, 1, -1),
        (1, 4, -1),
        (-1, -5, -1),
        (-5, -1, -1),
        (None, None, None),
        (None, 0, None),
        (0, None, None),
        (5, 2, None),
        (2, 5, -1),
        (None, 0, -1),
        (3, 0, -1),
        (5, 1, -2),
    ],
)
def test_symbolic_bounded_int_tuple_slice_cases(
    space, start: Optional[int], stop: Optional[int], step: Optional[int]
) -> None:
    concrete = (10, 11, 12, 13, 14, 15)
    t = SymbolicBoundedIntTuple([(0, 100)], "t")
    with ResumedTracing():
        space.add(len(t) == 6)
        sliced_symbolic = t[start:stop:step]
        for idx, val in enumerate(concrete):
            space.add(t[idx] == val)
        sliced = [realize(v) for v in sliced_symbolic]
    expected = list(concrete[start:stop:step])
    assert sliced == expected


def test_symbolic_bounded_int_tuple_empty_prefix_keeps_length_symbolic(space) -> None:
    t = SymbolicBoundedIntTuple([(0, 100)], "t")
    with ResumedTracing():
        assert t[0:0] == []
        assert space.is_possible(len(t) == 0)
        assert space.is_possible(len(t) == 5)


@pytest.mark.demo
def test_tuple___len___method():
    def f(a: Tuple[int, ...]):
        """
        Can we find a tuple of length 8?

        post: _ != 8
        """
        return len(a)

    check_states(f, POST_FAIL)


def test_tuple___repr__symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = (x, x)
        assert repr(container) == "(4, 4)"


def test_tuple___repr__symbolic_in_concrete_namedtuple(space) -> None:
    NamedTupleClass = collections.namedtuple("NamedTupleClass", ["target"])
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = NamedTupleClass(target=x)
        assert repr(container) == "NamedTupleClass(target=4)"


def test_tuple_concatenation_never_equals_list(space) -> None:
    t = proxy_for_type(Tuple[int, ...], "t")
    with ResumedTracing():
        assert not ((t + (7,)) == [1, 7])


def test_tuple_step_slice(space) -> None:
    t = proxy_for_type(Tuple[int, ...], "t")
    with ResumedTracing():
        space.add(len(t) == 2)
        assert not space.is_possible(len(t[::2]) != 1)


def test_tuple_range_intersection_fail() -> None:
    def f(a: Tuple[int, int], b: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """
        pre: a[0] < a[1] and b[0] < b[1]
        post: _[0] <= _[1]
        """
        return (max(a[0], b[0]), min(a[1], b[1]))

    check_states(f, POST_FAIL)


def test_tuple_range_intersection_ok() -> None:
    def f(a: Tuple[int, int], b: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """
        pre: a[0] < a[1] and b[0] < b[1]
        post: _ is None or _[0] <= _[1]
        """
        if a[1] > b[0] and a[0] < b[1]:  # (if the ranges overlap)
            return (max(a[0], b[0]), min(a[1], b[1]))
        else:
            return None

    check_states(f, CONFIRMED)


def test_tuple_with_uniform_values_fail(space) -> None:
    t = proxy_for_type(Tuple[int, ...], "t")
    with ResumedTracing():
        space.add(len(t) == 0)
        with pytest.raises(ZeroDivisionError):
            sum(t) / len(t)


def test_tuple_with_uniform_values_ok() -> None:
    def f(a: Tuple[int, ...]) -> Tuple[int, ...]:
        """
        pre: len(a) < 4
        post: 0 not in _
        """
        return tuple(x for x in a if x)

    check_states(f, CONFIRMED)


def test_tuple_runtime_type() -> None:
    def f(t: Tuple) -> Tuple:
        """post: t != (1, 2)"""
        return t

    check_states(f, POST_FAIL)


def test_empty_tuple(space) -> None:
    t = proxy_for_type(Tuple[()], "t")
    with ResumedTracing():
        assert type(t) is tuple
        assert t == ()


def test_tuple_isinstance_check(space: StateSpace) -> None:
    uniform_tuple = proxy_for_type(Tuple[List[int], ...], "uniform_tuple")
    basic_tuple = proxy_for_type(Tuple[int, int], "basic_tuple")
    with ResumedTracing():
        assert isinstance(uniform_tuple, tuple)
        assert isinstance(basic_tuple, tuple)


def test_range___len___method() -> None:
    for a_val in (5, 0, -3):
        with standalone_statespace as space:
            sym_a = proxy_for_type(int, "a")
            with ResumedTracing():
                space.add(sym_a == a_val)
                r = range(sym_a)
                ln = len(r)
                post = (ln == sym_a) or (sym_a < 0)
            assert realize(post) is True


@pytest.mark.demo
def test_range___reversed___method() -> None:
    def f(start: int, stop: int, step: int) -> List[int]:
        """
        Does some reversed range equal [12, 8]?

        pre: step != 0
        post: _ != [12, 8]
        """
        return list(reversed(range(start, stop, step)))

    check_states(f, POST_FAIL)


def test_range_slicing(space) -> None:
    assert list(range(3, 40, 2)[5::-1]) == [13, 11, 9, 7, 5, 3]
    # Repeat this with a symbolic range:
    rng = proxy_for_type(range, "rng")
    newstart = proxy_for_type(int, "newstart")
    with ResumedTracing():
        space.add(rng.start == 3)  # type: ignore
        space.add(rng.stop == 40)  # type: ignore
        space.add(rng.step == 2)  # type: ignore
        space.add(newstart == 5)  # type: ignore
        assert list(rng[newstart::-1]) == [13, 11, 9, 7, 5, 3]


def test_range_realization(space) -> None:
    rng = proxy_for_type(range, "rng")
    assert isinstance(rng, SymbolicRange)
    with ResumedTracing():
        assert isinstance(rng, range)
    realized_range = realize(rng)
    assert isinstance(realized_range, range)
    with ResumedTracing():
        assert realized_range == rng
        assert hash(realized_range) == hash(rng)


def test_concrete_range_getitem_symbolic_index(space):
    rng = range(3, 103, 2)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i >= 0)
        space.add(i < 50)
        x = rng[i]
        assert space.is_possible(x == 3)
        assert space.is_possible(x == 101)
        assert not space.is_possible(x == 4)
        assert not space.is_possible(x == 103)


def test_concrete_range_getitem_symbolic_negative_index(space):
    rng = range(3, 103, 2)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i == -1)
        x = rng[i]
        assert space.is_possible(x == 101)
        assert not space.is_possible(x != 101)


def test_concrete_range_getitem_symbolic_index_out_of_bounds(space):
    rng = range(50)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i >= 50)
        with pytest.raises(IndexError):
            rng[i]


def test_concrete_range_contains_symbolic_value(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        result = rng.__contains__(x)
        space.add(result)
        assert space.is_possible(x == 7)
        assert space.is_possible(x == 97)
        assert not space.is_possible(x == 8)
        assert not space.is_possible(x == 1)
        assert not space.is_possible(x == 100)


def test_concrete_range_contains_op_symbolic_value(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    y = proxy_for_type(int, "y")
    with ResumedTracing():
        space.add(x == 7)
        space.add(y == 8)
        assert x in rng
        assert y not in rng


def test_concrete_range_count_symbolic_value(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        ct = rng.count(x)
        assert space.is_possible((ct == 1) & (x == 7))
        assert not space.is_possible((ct == 1) & (x == 8))
        assert space.is_possible((ct == 0) & (x == 8))


def test_concrete_range_index_symbolic_value(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 10)
        idx = rng.index(x)
        assert space.is_possible(idx == 2)
        assert not space.is_possible(idx != 2)


def test_concrete_range_index_symbolic_value_not_found(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 9)
        with pytest.raises(ValueError):
            rng.index(x)


def test_symbolic_range_getitem_stays_symbolic(space):
    rng = proxy_for_type(range, "rng")
    with ResumedTracing():
        space.add(rng.start == 3)
        space.add(rng.stop == 40)
        space.add(rng.step == 2)
        x = rng[4]
        assert space.is_possible(x == 11)
        assert not space.is_possible(x != 11)


@pytest.mark.demo
def test_list___contains___method() -> None:
    def f(a: int, b: List[int]) -> bool:
        """
        Is full containment checking equivalent to checking the first 3 elements?

        post: _ == (a in b[:3])
        """
        return a in b

    check_states(f, POST_FAIL)


def test_list___contains___ok(space: StateSpace) -> None:
    a = proxy_for_type(int, "a")
    b = proxy_for_type(List[int], "b")
    with ResumedTracing():
        space.add(len(b) == 1)
        inn = a in b
        same = a == b[0]
        equiv = inn == same
    assert isinstance(equiv, CrossHairValue)
    assert realize(equiv) is True


@pytest.mark.demo
def test_list___add___method() -> None:
    def f(a: List[int]) -> List[int]:
        """
        Does doubling the list always make it longer?

        post: len(_) > len(a)
        """
        return a + a

    check_states(f, POST_FAIL)


def test_list___repr___symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        continer = [x]
        assert f"{continer=}" == "continer=[4]"


def test_list_doubling_ok(space) -> None:
    a = proxy_for_type(List[int], "a")
    with ResumedTracing():
        doubled = a + a
        assert not space.is_possible((len(doubled) <= len(a)) & (len(a) > 0))


def test_list_multiply_ok(space: StateSpace) -> None:
    a = proxy_for_type(List[int], "a")
    with ResumedTracing():
        r = a * 3 + 2 * a
        ok = len(r) == len(a) * 5
    assert isinstance(ok, CrossHairValue)
    assert realize(ok) is True


@pytest.mark.xfail(
    raises=RecursionError, strict=True, reason="seq * n nests n concatenations"
)
@pytest.mark.parametrize("typ", [List[int], Tuple[int, ...]])
def test_sequence_repeated_many_times(space, typ):
    seq = proxy_for_type(typ, "seq")
    with ResumedTracing():
        space.add(len(seq) == 2)
        repeated = seq * 5001
        assert len(repeated) == 10002
        assert space.is_possible(repeated[-1] == 7)
        assert not space.is_possible(repeated[-1] != seq[1])


def test_list_average() -> None:
    def average(numbers: List[float]) -> float:
        """
        pre: len(numbers) > 0
        post: min(numbers) <= _ <= max(numbers)
        """
        return sum(numbers) / len(numbers)

    check_states(average, CANNOT_CONFIRM)


def test_list_mixed_symbolic_and_literal_concat_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i >= 0)
        space.add(len(ls) == 2)
        space.add(i == 1)
        out = ls[:i] + [42] + ls[i:]
        ok = len(out) == len(ls) + 1
    assert isinstance(ok, CrossHairValue)
    assert realize(ok) is True


def test_list_can_realize_nonzero_length_without_exhausting_other_paths() -> None:
    def f(x: int, ls: List[int]) -> list[int]:
        """
        post: len(_) < 5
        """
        lslen = len(ls)
        with NoTracing():
            realize(lslen)

        haystack = list(range(1000))
        y = bisect_left(haystack, x)
        return ls

    check_states(f, POST_FAIL)


def test_list_range_fail(space) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 3)
        n = [ls[i] + 1 for i in range(len(ls))]
        assert not space.is_possible(len(n) > len(ls))


def test_list_range_ok() -> None:
    def f(ls: List[int]) -> List[int]:
        """
        pre: ls and len(ls) < 10  # (max is to cap runtime)
        post: _[0] == ls[0] + 1
        """
        n: List[int] = []
        for i in range(len(ls)):
            n.append(ls[i] + 1)
        return n

    check_states(f, CONFIRMED)


def test_list_equality() -> None:
    def f(ls: List[int]) -> List[int]:
        """
        pre: len(ls) > 0
        post: _ != ls
        """
        # extra check for positive equality:
        assert ls == [x for x in ls], "list does not equal itself"
        nl = ls[:]
        nl[0] = 42
        return nl

    check_states(f, POST_FAIL)


def test_list_equality_mismatched_element_sorts(space) -> None:
    a = proxy_for_type(List[int], "a")
    b = proxy_for_type(List[float], "b")
    with ResumedTracing():
        for op in (lambda a, b: a == b, lambda a, b: a != b, lambda a, b: a < b):
            op(a, b)  # must not raise


def test_list_extend_literal_unknown() -> None:
    def f(ls: List[int]) -> List[int]:
        """
        post: _[:2] == [1, 2]
        """
        r = [1, 2, 3]
        r.extend(ls)
        return r

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.demo
def test_list___getitem___method() -> None:
    def f(ls: List[int], idx: int) -> int:
        """
        Can we find 42 in the given list at the given index?

        pre: idx >= 0 and idx < len(ls)
        post: _ != 42
        """
        return ls[idx]

    check_states(f, POST_FAIL)


def test_list____getitem___error(space) -> None:
    ls = proxy_for_type(List[int], "ls")
    idx = proxy_for_type(int, "idx")
    with ResumedTracing():
        space.add(len(ls) == 3)
        space.add(idx == 5)
        with pytest.raises(IndexError):
            ls[idx]


def test_list____getitem___type_error(space) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing(), pytest.raises(TypeError):
        ls[0.0:]  # type: ignore


def test_list____getitem___ok() -> None:
    def f(ls: List[int]) -> bool:
        """
        pre: len(ls) <= 3
        post: _ == (7 in ls)
        """
        try:
            return ls[ls.index(7)] == 7
            return True
        except ValueError:
            return False

    check_states(f, CONFIRMED)


def test_list_nested_lists_fail() -> None:
    def f(ls: List[List[int]]) -> int:
        """
        post: _ > 0
        """
        total = 0
        for i in ls:
            total += len(i)
        return total

    check_states(f, POST_FAIL)


def test_list_nested_lists_ok() -> None:
    def f(ls: List[List[int]]) -> int:
        """
        pre: len(ls) < 4
        post: _ >= 0
        """
        total = 0
        for i in ls:
            total += len(i)
        return total

    check_states(f, CONFIRMED)


def test_list_iterable(space: StateSpace) -> None:
    a = proxy_for_type(List[int], "a")
    with ResumedTracing():
        space.add(len(a) >= 1)
        x = next(iter(a))
        member_ok = a.__contains__(x)
    assert isinstance(member_ok, CrossHairValue)
    assert realize(member_ok)


def test_list_slice_outside_range_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(len(ls) == 2)
        space.add(ls[0] == 1)
        space.add(ls[1] == 2)
        space.add(i == 5)
        out = ls[:i]
        len_ok = len(out) == 2
        el0_ok = out[0] == ls[0]
        el1_ok = out[1] == ls[1]
    assert isinstance(len_ok, CrossHairValue)
    assert realize(len_ok)
    assert isinstance(el0_ok, CrossHairValue)
    assert realize(el0_ok)
    assert isinstance(el1_ok, CrossHairValue)
    assert realize(el1_ok)


def test_list_slice_amount(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 3)
        space.add(ls[0] == 10)
        space.add(ls[1] == 11)
        space.add(ls[2] == 12)
        frag = ls[2:3]
        frag_len_ok = len(frag) == 1
    assert isinstance(frag_len_ok, CrossHairValue)
    assert realize(frag_len_ok)


def test_list____setitem___ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 4)
        space.add(ls[0] == 0)
        space.add(ls[1] == 1)
        space.add(ls[2] == 2)
        space.add(ls[3] == 3)
        ls[1:-1] = [42, 43]
        assert not space.is_possible(len(ls) != 4)
        assert not space.is_possible(ls[1] != 42)
        assert not space.is_possible(ls[2] != 43)


def test_list___setitem___out_of_bounds() -> None:
    def f(ls: List[int], i: int) -> None:
        """
        pre: i != -1
        post: ls == __old__.ls[:i] + __old__.ls[i+1:]
        """
        ls[i : i + 1] = []

    check_states(f, CANNOT_CONFIRM)


def test_list_insert_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 4)
        ls.insert(-2, 42)
        assert not space.is_possible(len(ls) != 5)
        assert not space.is_possible(ls[2] != 42)


def test_list_insert_with_conversions(space: StateSpace) -> None:
    ls = proxy_for_type(List[Set[int]], "ls")
    a = proxy_for_type(bool, "a")
    b = proxy_for_type(int, "b")
    with ResumedTracing():
        space.add(len(ls) == 1)
        space.add(len(ls[0]) == 1)
        space.add(ls[0].__contains__(0))
        space.add(a)
        space.add(b == 10)
        ls.insert(a, b)  # type: ignore
        assert not space.is_possible(len(ls) != 2)


def test_list_pop_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 2)
        space.add(ls[0] == 4)
        space.add(ls[1] == 5)
        ls.pop()
        assert not space.is_possible(len(ls) != 1)
        assert not space.is_possible(ls[0] != 4)


def test_list_count_ok() -> None:
    def f(ls: List[Dict[int, Dict[int, int]]]) -> int:
        """
        pre: ls == [{1: {2: 3}}]
        post: _ == 1
        """
        return ls.count({1: {2: 3}})

    check_states(f, CONFIRMED)


@pytest.mark.smoke
def test_list___setitem___ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 4)
        ls[3] = 42
        assert not space.is_possible(ls[3] != 42)


@pytest.mark.demo
def test_list___delitem___method() -> None:
    def f(ls: List[int]) -> None:
        """
        Can we trim the tail two elements and have three left over?

        post[ls]: len(ls) != 3
        """
        del ls[-2:]

    check_states(f, POST_FAIL)


def test_list___delitem___ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 5)
        del ls[2]
        assert not space.is_possible(len(ls) != 4)


def test_list___delitem___type_error(space) -> None:
    ls = proxy_for_type(List[float], "ls")
    with ResumedTracing():
        space.add(len(ls) == 0)
        with pytest.raises(TypeError):
            del ls[1.0]  # type: ignore


def test_list___delitem___out_of_bounds(space) -> None:
    ls = proxy_for_type(List[float], "ls")
    with ResumedTracing():
        space.add(len(ls) == 1)
        with pytest.raises(IndexError):
            del ls[1]


def test_list_sort_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 3)
        space.add(ls[0] == 3)
        space.add(ls[1] == 1)
        space.add(ls[2] == 2)
        ls.sort()
        assert not space.is_possible(ls[0] != min(ls))


def test_list_reverse_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 2)
        ls.append(42)
        ls.reverse()
        assert not space.is_possible(ls[0] != 42)


def test_list_comparison_type_error(space) -> None:
    a = proxy_for_type(List[Set], "a")
    b = proxy_for_type(str, "b")
    with ResumedTracing(), pytest.raises(TypeError):
        a <= b  # type: ignore


_LEXICOGRAPHIC_CASES = [
    ([], []),
    ([], [1]),
    ([1], [1, 2]),
    ([1, 2], [1, 2]),
    ([1, 2], [1, 3]),
    ([2], [1, 9]),
]


def _constrain_seq(space, seq, values):
    space.add(len(seq) == len(values))
    for idx, value in enumerate(values):
        space.add(seq[idx] == value)


@pytest.mark.parametrize("left,right", _LEXICOGRAPHIC_CASES)
def test_list_lexicographic_comparison(space, left, right):
    a = proxy_for_type(List[int], "a")
    b = proxy_for_type(List[int], "b")
    with ResumedTracing():
        _constrain_seq(space, a, left)
        _constrain_seq(space, b, right)
        results = (a < b, a <= b, a > b, a >= b)
    assert tuple(realize(r) for r in results) == (
        left < right,
        left <= right,
        left > right,
        left >= right,
    )


@pytest.mark.parametrize("left,right", _LEXICOGRAPHIC_CASES)
def test_tuple_lexicographic_comparison(space, left, right):
    a = proxy_for_type(Tuple[int, ...], "a")
    b = proxy_for_type(Tuple[int, ...], "b")
    with ResumedTracing():
        _constrain_seq(space, a, left)
        _constrain_seq(space, b, right)
        results = (a < b, a <= b, a > b, a >= b)
    assert tuple(realize(r) for r in results) == (
        left < right,
        left <= right,
        left > right,
        left >= right,
    )


def test_tuple_comparison_type_error(space):
    a = proxy_for_type(Tuple[int, ...], "a")
    b = proxy_for_type(List[int], "b")
    with ResumedTracing():
        with pytest.raises(TypeError):
            a < b  # type: ignore


def test_list_shallow_realization():
    with standalone_statespace as space:
        nums = proxy_for_type(List[int], "nums")
        numslen = len(nums)
        space.add(numslen == 1)
        with NoTracing():
            realized = realize(nums)
            assert type(realized) is list
            assert len(realized) == 1
            assert type(realized[0]) is SymbolicInt


def test_list_concrete_with_symbolic_slice(space):
    idx = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(1 <= idx)
        space.add(idx <= 3)
        prefix = [0, 1, 2, 3][:idx]
        prefixlen = len(prefix)
    assert isinstance(prefix, CrossHairValue)
    assert isinstance(prefixlen, CrossHairValue)
    with ResumedTracing():
        assert space.is_possible(prefixlen == 1)
        assert space.is_possible(prefixlen == 3)


def test_list_copy(space):
    lst = proxy_for_type(List[int], "lst")
    with ResumedTracing():
        # Mostly just ensure the various ways of copying don't explode
        assert lst[:] is not lst
        assert lst.copy() is not lst
        assert copy.deepcopy(lst) is not lst
        assert copy.copy(lst) is not lst


def test_list_copy_compare_without_forking(space):
    lst = proxy_for_type(List[int], "lst")
    with ResumedTracing():
        lst2 = copy.deepcopy(lst)
        nodes_before = len(space.choices_made)
        are_same = lst == lst2
        assert len(space.choices_made) == nodes_before
        assert not space.is_possible(smt_not(are_same))


def test_dict___bool___ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        a[0] = "zero"
        assert realize(bool(a))


def test_dict___iter___fail() -> None:
    def f(a: Dict[int, str]) -> List[int]:
        """
        post[a]: 5 in _
        """
        a[10] = "ten"
        return list(a.__iter__())

    check_states(f, POST_FAIL)


def test_dict___iter___ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) < 3)
        a[10] = "ten"
        keys = list(a.__iter__())
        assert realize(keys.__contains__(10))


def test_dict___or___method():
    with standalone_statespace as space:
        d = proxy_for_type(Dict[int, int], "d")
        space.add(len(d) == 0)
        with pytest.raises(TypeError):
            d | set()
        assert d | {1: 2} == {1: 2}


def test_dict___or___operand_precedence(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        pin_to(a, {1: 2, 3: 4})
        assert list(({1: 1, 5: 5} | a).items()) == [(1, 2), (5, 5), (3, 4)]
        assert list((a | {1: 1, 5: 5}).items()) == [(1, 1), (3, 4), (5, 5)]


def test_dict___or___defers_to_other_mapping_types(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        pin_to(a, {1: 2})
        assert type(a | collections.UserDict({1: 1})) is collections.UserDict
        assert type(collections.UserDict({1: 1}) | a) is collections.UserDict


def test_dict___ior___mutates_in_place(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        pin_to(a, {1: 2})
        alias = a
        a |= [(3, 4)]
        a |= {1: 5}
        assert alias is a
        assert list(alias.items()) == [(1, 5), (3, 4)]


def test_dict_overwrite_keeps_position(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        space.add(len(a) == 2)
        k1, k2 = a
        a[k1] = 5
        assert list(a) == [k1, k2]
        assert list(reversed(a)) == [k2, k1]


def test_dict_readded_key_moves_to_end(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        space.add(len(a) == 2)
        k1, k2 = a
        del a[k1]
        a.update([(k2, 0), (k1, 0)])
        assert list(a) == [k2, k1]
        assert list(reversed(a)) == [k1, k2]


def test_dict_copy_after_mutations(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        pin_to(a, {1: 2, 3: 4})
        del a[1]
        a[5] = 6
        a[1] = 7
        b = a.copy()
        assert len(b) == 3
        assert list(b.items()) == [(3, 4), (5, 6), (1, 7)]


@pytest.mark.demo("yellow")
def test_dict___delitem___method() -> None:
    def f(a: Dict[str, int]) -> None:
        """
        Can deleting the key "foo" leave an empty dictionary?

        NOTE: Deleting a symbolic key from a concrete dictionary is not effectively
        reasoned about at present:

            dictionary | key      | effective?
            -----------+----------+-----------
            symbolic  | *        | yes
            *         | concrete | yes
            concrete  | symbolic | no


        raises: KeyError
        post[a]: len(a) != 0
        """
        del a["foo"]

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_dict___eq___method() -> None:
    def f(t: dict) -> dict:
        """
        Can we find a dictionary that maps 50 to 100?

        post: t != {50: 100}
        """
        return t

    check_states(f, POST_FAIL)


def test_dict___eq___deep() -> None:
    def f(a: Dict[bool, set], b: List[Set[float]]) -> object:
        """
        pre: a == {True: set()}
        pre: b == [set(), {1.0}]
        post: _
        """
        if a == {True: set()}:
            if b == [set(), {1.0}]:
                return False
        return True

    check_states(f, POST_FAIL)


def test_dict___eq___ok() -> None:
    def f(d: Dict[int, int]) -> Dict[int, int]:
        """post: _ == {**_}"""
        return d

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.demo
def test_dict___getitem___method() -> None:
    def f(m: Dict[int, int]):
        """
        Can we make a path from 0 to 2, by indexing into the dictionary twice?

        pre: len(m) == 2
        raises: KeyError
        post: _ != 2
        """
        return m[m[0]]

    check_states(f, POST_FAIL)


def test_dict___getitem___implicit_conversion_for_keys_fail() -> None:
    def f(m: Dict[complex, float], b: bool, i: int):
        """
        pre: not m
        post: len(m) != 1
        """
        m[b] = 2.0
        m[i] = 3.0

    check_states(f, POST_FAIL)


def test_dict__items__works_with_symbolic_self(space) -> None:
    x = proxy_for_type(Dict[int, int], "x")
    with ResumedTracing():
        x[42] = 42
        assert (42, 42) in list(dict.items(x))


def test_dict___repr___symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = {x: x}
        assert repr(container) == "{4: 4}"


@pytest.mark.demo("yellow")
def test_dict___setitem___method() -> None:
    def f(a: Dict[int, int], k: int, v: int) -> None:
        """
        Can we make a dictionary assignment, and be left with {4: 5, 10: 20}?

        NOTE: CrossHair cannot effectively handle the assignment of a symbolic key on a
        concrete dictionary, e.g. `d={4:5}; d[k] = 20`

            dictionary | key      | value | effective?
            -----------+----------+-------+-----------
            symbolic  | *        | *     | yes
            *         | concrete | *     | yes
            concrete  | symbolic | *     | no


        post[a]: a != {4: 5, 10: 20}
        """
        a[k] = v

    check_states(f, POST_FAIL)


def test_dict___setitem___ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, int], "a")
    k = proxy_for_type(int, "k")
    v = proxy_for_type(int, "v")
    with ResumedTracing():
        a[k] = v
        assert not space.is_possible(a[k] != v)


def test_dict___setitem___on_copy() -> None:
    def f(d: Dict[int, int]) -> Dict[int, int]:
        """post: _ != d"""
        d = d.copy()
        d[42] = 100
        return d

    check_states(f, POST_FAIL)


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


def test_dict___str__(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 0)
        out = str(a)
    assert realize(out == "{}")


@pytest.mark.demo
def test_dict_get_method():
    def f(x: int) -> int:
        """
        Can we find the key that is mapped to 5?

        post: _ != 5
        """
        a = {2: 3, 4: 5, 6: 7}
        return a.get(x, 9)

    check_states(f, POST_FAIL)


def test_symbolic_dict_views_realize_to_native_views(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 1)
        a[10] = "ten"
        keys, items, values = a.keys(), a.items(), a.values()
    assert type(realize(keys)) is type({}.keys())
    assert type(deep_realize(items)) is type({}.items())
    assert type(realize(values)) is type({}.values())
    assert list(deep_realize(items)) == [(10, "ten")]


@pytest.mark.parametrize("item", [1, (10,), (10, "ten", 3), [10, "ten"], (11, "ten")])
def test_symbolic_dict_items_contains_non_member(space: StateSpace, item) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 0)
        a[10] = "ten"
        assert not realize(item in a.items())


def test_symbolic_dict_items_contains_unhashable_key(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        with pytest.raises(TypeError):
            ([], "ten") in a.items()


@pytest.mark.skipif(sys.version_info < (3, 10), reason="views have .mapping on 3.10+")
def test_symbolic_dict_views_mapping(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 0)
        a[10] = "ten"
        for view in (a.keys(), a.items(), a.values()):
            assert realize(view.mapping[10] == "ten")
            assert realize(len(view.mapping) == 1)


def test_dict_get_with_defaults_ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        r = a.get(4, 2)
        ok = (r == 2) or (r == a[4])
    assert isinstance(ok, CrossHairValue)
    assert realize(ok) is True


def test_dict_items_ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) < 5)
        a[10] = "ten"
        items = a.items()
        assert realize(items.__contains__((10, "ten")))


def test_symbolic_dict_views_return_dict_view_types(space):
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 1)
        a[10] = "ten"
        keys, items, values = a.keys(), a.items(), a.values()
        assert type(keys) is type({}.keys())
        assert type(items) is type({}.items())
        assert type(values) is type({}.values())
        assert isinstance(keys, type({}.keys()))
        assert isinstance(items, type({}.items()))
        assert isinstance(values, type({}.values()))
        assert realize(list(keys)) == [10]
        assert realize(list(items)) == [(10, "ten")]
        assert realize(list(values)) == ["ten"]
        assert realize(keys & {10, 11}) == {10}
        assert realize(keys.isdisjoint({11}))
        assert realize(items == {(10, "ten")})
        assert realize(list(reversed(keys))) == [10]
        assert realize(10 in keys)
        assert len(items) == 1
        assert type(deep_realize(keys)) is type({}.keys())
        assert type(deep_realize(items)) is type({}.items())
        assert type(deep_realize(values)) is type({}.values())


def test_dict_setdefault_float_int_comparison(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        space.add(len(a) == 1)
        space.add(a[2] == 0)
        val = a.setdefault(2.0, {True: "0"})  # type: ignore
        val_ok = val == 0
    assert isinstance(val_ok, CrossHairValue)
    assert realize(val_ok)


def test_dict_construction_from_generator(space):
    with ResumedTracing():
        d = dict((k, v) for k, v in [(1, 2), (3, 4)])
        assert d == {1: 2, 3: 4}


def test_dict_construction_copies_dict(space):
    with ResumedTracing():
        source = {1: 2, 3: 4}
        copy = dict(source)
        source[5] = 6
        assert copy == {1: 2, 3: 4}


def test_dict_construction_with_duplicate_keys(space):
    with ResumedTracing():
        d = dict([(1, 2), (3, 4), (1, 10), (5, 6), (3, 10)])
        assert list(d.items()) == [(1, 10), (3, 10), (5, 6)]


def test_dict_over_objects(space: StateSpace) -> None:
    a = proxy_for_type(Dict[object, object], "a")
    with ResumedTracing():
        len_ok = len(a) >= 0
    assert isinstance(len_ok, CrossHairValue)
    assert realize(len_ok)


def test_dict_over_heap_objects() -> None:
    def f(a: Dict[Tuple[int], int]) -> Optional[int]:
        """
        post: _ != 10
        """
        return a.get((5,))

    check_states(f, POST_FAIL)


def test_dict_complex_contents() -> None:
    def f(d: Dict[Tuple[int, bool], Tuple[float, int]]) -> int:
        """
        post: _ > 0
        """
        if (42, True) in d:
            return d[(42, True)][1]
        else:
            return 42

    check_states(f, MessageType.POST_FAIL)


def test_dict_isinstance_check(space: StateSpace) -> None:
    smtdict = proxy_for_type(Dict[int, int], "smtdict")
    heapdict = proxy_for_type(Dict[str, str], "heapdict")
    with ResumedTracing():
        assert isinstance(smtdict, dict)
        assert isinstance(heapdict, dict)


def test_dict_subtype_lookup(space: StateSpace) -> None:
    d = proxy_for_type(Dict[Tuple[int, str], int], "d")
    with ResumedTracing():
        space.add(len(d) == 0)
        d[(42, "fourty-two")] = 1
        assert realize(list(d.keys()) == [(42, "fourty-two")])


def test_dict_complex_keys(space: StateSpace) -> None:
    dx = proxy_for_type(Dict[Tuple[int, str], int], "dx")
    with ResumedTracing():
        space.add(len(dx) == 0)
        dx[(42, "fourty-two")] = 1
        len_ok = len(dx) == 1
        val_ok = dx[(42, "fourty-two")] == 1
    assert isinstance(len_ok, CrossHairValue)
    assert realize(len_ok)
    assert val_ok


def test_dict_has_unique_keys() -> None:
    def f(d: Dict[Tuple[int, str], int]) -> None:
        """
        pre: len(d) == 2 and (1, 'one') in d
        post[d]: (1, 'one') not in d
        """
        del d[(1, "one")]

    check_states(f, CONFIRMED)


def test_dict_wrong_key_type() -> None:
    def f(d: Dict[int, int], s: str, i: int) -> bool:
        """
        post: _
        raises: KeyError
        """
        if i == 0:
            del d[s]  # type: ignore
        elif i < 0:
            d[s] = 7  # type: ignore
        else:
            _val = d[s]  # type: ignore
        return True

    check_states(f, CANNOT_CONFIRM)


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


def test_dict_key_type_union() -> None:
    def f(d: Dict[Union[int, str], int]) -> Dict:
        """
        pre: len(d) == 2
        post: not (42 in d and '42' in d)
        """
        return d

    check_states(f, POST_FAIL)


if sys.version_info >= (3, 10):

    def test_dict_type_union_operator() -> None:
        def f(a: int | str, b: int | str) -> Tuple[int | str, int | str]:
            """post: _ != (42, "hi")"""
            return (a, b)

        check_states(f, POST_FAIL)


@pytest.mark.smoke
def test_dict_nonuniform_dict_key_types() -> None:
    def f(a: Dict[Hashable, int]) -> Dict[Hashable, int]:
        """
        pre: len(a) == 1
        post: _[0] == 100
        """
        b: Dict[Hashable, int] = {0: 100}
        b.update(a)
        return b

    check_states(f, POST_FAIL)


def test_dict_inside_lists() -> None:
    def f(dicts: List[Dict[int, int]]) -> Dict[int, int]:
        """
        pre: len(dicts) <= 1  # to narrow search space (would love to make this larger)
        post: len(_) <= len(dicts)
        """
        ret = {}
        for d in dicts:
            ret.update(d)
        return ret

    check_states(f, POST_FAIL)


@pytest.mark.skip(
    reason="flakey; seems to get stuck sometimes despite timeout extensions"
)
def test_dict_inside_lists_with_identity() -> None:
    def f(dicts: List[Dict[int, int]]):
        """
        Removes duplicate keys.
        pre: len(dicts) == 2
        pre:  len(dicts[0]) == 1
        post: len(dicts[0]) == 1
        """
        # crosshair: max_uninteresting_iterations=50
        seen: Set[int] = set()
        for d in dicts:
            for k in d.keys():
                if k in seen:
                    del d[k]
                else:
                    seen.add(k)

    check_states(f, POST_FAIL)


def test_dict_consistent_ordering() -> None:
    def f(symbolic: Dict[int, int]) -> Tuple[List[int], List[int]]:
        """post: _[0] == _[1]"""
        return (list(symbolic.keys()), list(symbolic.keys()))

    check_states(f, CANNOT_CONFIRM)


def test_dict_ordering_after_mutations() -> None:
    def f(d: Dict[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """
        pre: len(d) == 3
        post[d]: _[0] == _[1]
        """
        o1, middle, o2 = d.keys()
        d[o1] = 42
        d[o2] = 42
        del d[middle]
        n1, n2 = d.keys()
        return ((o1, o2), (n1, n2))

    check_states(f, CONFIRMED)


def test_dict_alternate_mapping_types() -> None:
    def f(m1: Mapping[int, int], m2: MutableMapping[int, int]) -> int:
        """
        pre: 1 in m1 and 2 in m2
        post: _ != 10
        """
        return m1[1] + m2[2]

    check_states(f, POST_FAIL)


def test_dict_untyped_access():
    def f(d: dict, k: int) -> dict:
        """
        pre: len(d) == 2  # (just to bound the search space a little)
        pre: 42 in d
        post: 42 in __return__
        raises: KeyError
        """
        del d[k]
        return d

    check_states(f, MessageType.POST_FAIL)


def test_TypedDict_fail() -> None:
    def f(td: Movie):
        '''post: _['year'] != 2020 or _['name'] != "hi"'''
        return td

    check_states(f, POST_FAIL)


def test_typing_extensions_TypedDict_with_NotRequired_fail() -> None:
    class Rating(typing_extensions.TypedDict):
        name: str
        stars: typing_extensions.NotRequired[int]

    def f(td: Rating):
        """post: _.get("stars") != 5"""
        return td

    check_states(f, POST_FAIL)


def test_TypedDict_in_container_fail() -> None:
    def f(tdlist: List[Movie]):
        """post: _[1]['year'] != 2020"""
        return tdlist

    check_states(f, POST_FAIL)


@pytest.mark.smoke
def test_set_basic_fail() -> None:
    def f(a: Set[int], k: int) -> None:
        """
        pre: len(a) <= 2
        post[a]: k+1 in a
        """
        a.add(k)

    check_states(f, POST_FAIL)


def test_set_basic_ok(space) -> None:
    a = proxy_for_type(Set[int], "a")
    k = proxy_for_type(int, "k")
    with ResumedTracing():
        a.add(k)
        assert not space.is_possible(smt_not(k in a))


def test_set_union_fail() -> None:
    def f(a: Set[str], b: Set[str]) -> Set[str]:
        """
        pre: len(a) == len(b) == 1  # (just for test performance)
        post: all(((i in a) and (i in b)) for i in _)
        """
        return a | b

    check_states(f, POST_FAIL)


def test_set_union_ok() -> None:
    def f(a: Set[str], b: Set[str]) -> Set[str]:
        """
        post: all(((i in a) or (i in b)) for i in _)
        """
        return a | b

    check_states(f, CANNOT_CONFIRM)


def test_set_contains_different_but_equivalent() -> None:
    def f(s: Set[Union[int, str]]) -> str:
        """
        pre: "foobar" in s
        post: (_ + "bar") in s
        """
        return "foo"

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.parametrize(
    "concrete",
    [{12345, 67890}, frozenset([12345, 67890]), {12345: 0, 67890: 0}.keys()],
)
def test_concrete_set_isdisjoint_with_symbolic(concrete) -> None:
    def f(s: Set[int]) -> bool:
        """
        post: _
        """
        return concrete.isdisjoint(s)

    check_states(f, POST_FAIL)


def test_concrete_dict_items_isdisjoint_with_symbolic() -> None:
    items = {12345: 6, 67890: 8}.items()

    def f(d: Dict[int, int]) -> bool:
        """
        post: _
        """
        return items.isdisjoint(d.items())

    check_states(f, POST_FAIL)


def test_concrete_set_isdisjoint_errors_like_native(space):
    with ResumedTracing():
        with pytest.raises(TypeError):
            {1}.isdisjoint([[]])
        with pytest.raises(TypeError):
            {1}.isdisjoint(42)


# The heaprefs + deferred set assumptions make this too expensive.
# TODO: Optimize & re-enable
def TODO_set_test_subtype_union() -> None:
    def f(s: Set[Union[int, str]]) -> Set[Union[int, str]]:
        """post: not ((42 in s) and ('42' in s))"""
        return s

    check_states(f, MessageType.POST_FAIL)


def test_set_subset_compare_ok(space) -> None:
    s1 = proxy_for_type(Set[int], "s1")
    s2 = proxy_for_type(Set[int], "s2")
    with ResumedTracing():
        pin_to(s1, {0, 1})
        pin_to(s2, {2})
        assert not (s1 >= s2)


def test_set_numeric_promotion(space: StateSpace) -> None:
    b = proxy_for_type(bool, "b")
    s = proxy_for_type(Set[int], "s")
    with ResumedTracing():
        space.add(b)
        space.add(len(s) == 1)
        space.add(s.__contains__(1))
        assert b in s


def test_set_isinstance_check(space: StateSpace) -> None:
    s = proxy_for_type(Set[object], "s")
    with ResumedTracing():
        assert isinstance(s, set)


def test_frozenset___eq__(space):
    fs = proxy_for_type(Set[FrozenSet[int]], "fs")
    with ResumedTracing():
        space.add(len(fs) == 1)
        space.add(len(next(iter(fs))) == 0)
        linearset = set([frozenset()])
        iseq = realize(fs == linearset)
    assert iseq is True


def test_set___eq__() -> None:
    def f(a: Set[FrozenSet[int]]) -> object:
        """
        pre: a == {frozenset({7}), frozenset({42})}
        post: _ in ('{frozenset({7}), frozenset({42})}', '{frozenset({42}), frozenset({7})}')
        """
        return repr(a)

    check_states(
        f,
        MessageType.CONFIRMED,
        AnalysisOptionSet(per_path_timeout=10, per_condition_timeout=10),
    )


def test_frozenset___repr__symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = frozenset([x])
        assert repr(container) == "frozenset({4})"


def test_set___repr__symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = {x}
        assert repr(container) == "{4}"


def test_set_copy(space):
    x = proxy_for_type(Set[int], "x")
    with ResumedTracing():
        space.add(len(x) == 1)
        y, z = copy.deepcopy((x, x))
        assert not space.is_possible(len(y) != 1)
        assert not space.is_possible(list(x)[0] != list(y)[0])


def test_set_no_duplicates(space) -> None:
    s = proxy_for_type(Set[int], "s")
    with ResumedTracing():
        space.add(len(s) == 2)
        i = iter(s)
        x = next(i)
        y = next(i)
        assert not space.is_possible(x == y)


def test_set_additions_to_concrete() -> None:
    class F:
        set_type = set

    def f(self: F, x: int) -> Set[int]:
        """
        post: _ != set([1234])
        """
        return self.set_type([x, x])

    check_states(f, POST_FAIL)


def test_frozenset_realize():
    with standalone_statespace as space:
        with NoTracing():
            x = proxy_for_type(FrozenSet[int], "x")
            y = realize(x)
            assert type(y) is frozenset
        assert type(x) is frozenset


def test_frozenset_covariance():
    with standalone_statespace as space:
        frozen_set = proxy_for_type(FrozenSet[AbstractBase], "x")
        space.add(frozen_set.__len__() == 1)
        with NoTracing():
            assert isinstance(next(iter(frozen_set)), ConcreteSubclass)


def test_set_invariance():
    # `set` is invariant, but that doesn't mean it cannot contain subclasses -
    # it just means that something *typed* as a subclass container cannot be
    # assigned to a superclass container.
    # Therefore, CrossHair should happily create set contents using subclasses:
    with standalone_statespace as space:
        mutable_set = proxy_for_type(Set[AbstractBase], "x")
        space.add(mutable_set.__len__() == 1)
        with NoTracing():
            assert isinstance(next(iter(mutable_set)), ConcreteSubclass)


def test_set_realize():
    with standalone_statespace as space:
        with NoTracing():
            x = proxy_for_type(Set[str], "x")
            assert type(x) is not set
            y = realize(x)
            assert type(y) is set
        assert type(x) is set


def test_set_iter_partial():
    with standalone_statespace as space:
        with NoTracing():
            x = proxy_for_type(Set[int], "x")
        space.add(x.__len__() == 2)
        itr = iter(x)
        first = next(itr)
        # leave the iterator incomplete; looking for generator + context mgr problems


def test_set_containment_check_without_iteration():
    with standalone_statespace as space:
        x = proxy_for_type(FrozenSet[int], "x")
        with ResumedTracing():
            space.add(len(x) == 1)
            assert space.is_possible(x._is_consistent())
            space.add(x.__contains__(42))
            assert space.is_possible(x._is_consistent())
            space.add(x.__contains__(10))
            assert not space.is_possible(x._is_consistent())


def test_set_independence(space):
    with ResumedTracing():
        s = set()
        copy = set(s)
        s |= s
        assert not (s != copy)


def test_frozenset___or__(space):
    x = proxy_for_type(int, "x")
    y = proxy_for_type(int, "y")
    with ResumedTracing():
        space.add(x != y)
        s1 = frozenset([x])
        s2 = frozenset([y])
        assert len(s1 | s2) == 2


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


def test_type_issubclass_ok(space: StateSpace) -> None:
    typ = proxy_for_type(Type[SmokeDetector], "typ")
    with ResumedTracing():
        sub_ok = issubclass(typ, SmokeDetector)
    # issubclass on a symbolic Type[...] stays a CrossHair boolean until realize.
    assert isinstance(sub_ok, CrossHairValue)
    assert realize(sub_ok)


def test_type_can_be_a_subclass() -> None:
    def f(typ: Type[Cat]):
        """post: _ == "<class '__main__.Cat'>" """
        return str(typ)

    # False when the type is instantiated as "BiggerCat":
    check_states(f, POST_FAIL)


def test_type_issubclass_fail() -> None:
    def f(typ: Type):
        """post: _"""
        return issubclass(typ, str)

    check_states(f, POST_FAIL)


def test_type_symbolics_without_literal_types() -> None:
    def f(typ1: Type, typ2: Type[bool], typ3: Type):
        """post: implies(_, issubclass(typ1, typ3))"""
        # The counterexample we expect: typ1==str typ2==bool typ3==int
        return issubclass(typ2, typ3) and typ2 != typ3

    check_states(
        f,
        POST_FAIL,
    )


def test_type_instance_creation(space: StateSpace) -> None:
    t = proxy_for_type(Type[Cat], "t")
    with ResumedTracing():
        inst = t()
        assert inst.size() > 0


class Annotated2d:
    x: int
    y: int


def test_type_annotations_delegate_to_realized_type(space) -> None:
    t = proxy_for_type(Type[Annotated2d], "t")
    with ResumedTracing():
        assert t.__annotations__ == {"x": int, "y": int}


def test_callable_annotations_are_empty(space) -> None:
    f = proxy_for_type(Callable[[int], int], "f")
    with ResumedTracing():
        assert f.__annotations__ == {}


def test_type_comparison() -> None:
    def f(t: Type) -> bool:
        """post: _"""
        return t == int

    check_states(f, POST_FAIL)


def test_type_as_bool(space: StateSpace) -> None:
    t = proxy_for_type(Type, "t")
    with ResumedTracing():
        assert bool(t)


def test_type_generic_object_and_type() -> None:
    def f(thing: object, detector_kind: Type[SmokeDetector]):
        """post: True"""
        if isinstance(thing, detector_kind):
            return thing._is_plugged_in
        return False

    check_states(f, CANNOT_CONFIRM)


def test_object___eq__() -> None:
    def f(thing: object, i: int):
        """post: not _"""
        return thing == i

    check_states(f, POST_FAIL)


def test_object_get_type_hints(space: StateSpace) -> None:
    typ = proxy_for_type(type, "typ")
    with ResumedTracing():
        get_type_hints(typ)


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


def test_object_with_comparison():
    def f(obj):
        """post: _"""
        return obj != b"abc"

    check_states(f, POST_FAIL)


def test_object_addition():
    def f(a, b):
        """post: True"""
        return a + b

    actual, expected = check_messages(
        analyze_function(f),
        state=MessageType.EXEC_ERR,
        # We check the message here, because we used to produce an
        # (incorrect) counterexample of f('', '')
        # See https://github.com/pschanely/CrossHair/issues/235
        message="TypeError:  when calling f('', 0)",
    )
    assert actual == expected


def test_invoke_integer():
    # https://github.com/pschanely/CrossHair/issues/236
    def f(a: int):
        """post: True"""
        return a(1)  # type: ignore

    check_states(f, EXEC_ERR)


def test_callable_zero_args() -> None:
    def f(size: int, initializer: Callable[[], int]) -> Tuple[int, ...]:
        """
        pre: size >= 1
        post: _[0] != 707
        """
        return tuple(initializer() for _ in range(size))

    check_states(f, POST_FAIL)


@pytest.mark.smoke
def test_callable_one_arg() -> None:
    def f(size: int, mapfn: Callable[[int], int]) -> Tuple[int, ...]:
        """
        pre: size >= 1
        post: _[0] != 707
        """
        return tuple(mapfn(i) for i in range(size))

    check_states(f, POST_FAIL)


def test_callable_two_args() -> None:
    def f(i: int, c: Callable[[int, int], int]) -> int:
        """post: _ != i"""
        return c(i, i)

    check_states(f, POST_FAIL)


def test_callable_as_bool(space) -> None:
    fn = proxy_for_type(Callable[[int], int], "fn")
    with ResumedTracing():
        assert bool(fn)


def test_callable_can_return_different_values(space) -> None:
    fn = proxy_for_type(Callable[[], int], "fn")
    with ResumedTracing():
        first_return = fn()
        second_return = fn()
        returns_are_equal = first_return == second_return
        returns_are_not_equal = first_return != second_return
    assert space.is_possible(returns_are_equal)
    assert space.is_possible(returns_are_not_equal)


def test_callable_copy_after_exhaustion(space) -> None:
    fn = proxy_for_type(Callable[[], int], "fn")
    with ResumedTracing():
        space.add(len(fn.values) == 1)
        first_return = fn()
        fn()
        with NoTracing():
            fn_copy = copy.copy(fn)
        returns_can_differ = fn_copy() != first_return
    assert not space.is_possible(returns_can_differ)


@pytest.mark.smoke
def test_callable_repr() -> None:
    def f(f1: Callable[[int], int]) -> int:
        """post: _ != 1234"""
        return f1(4)

    messages = run_checkables(analyze_function(f))
    assert len(messages) == 1
    assert re.compile(
        r"false when calling f\(.*lambda.*\(which returns 1234\)"
    ).fullmatch(messages[0].message)


def test_callable_with_typevar_in_args() -> None:
    T = TypeVar("T")

    def f(a: Callable[[T], int], x: T) -> int:
        """post: _ != 42"""
        return a(x)

    check_states(f, POST_FAIL)


def test_callable_with_typevar_in_return() -> None:
    T = TypeVar("T")

    def f(a: Callable[[int], T], x: int) -> T:
        """post: _"""
        return a(x)

    check_states(f, POST_FAIL)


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
            TypeError, match=r"__str__ returned non-string \(type int\)"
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


def test_list_index_on_concrete(space) -> None:
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i == 5)
        with pytest.raises(ValueError):
            [0, 1, 2].index(i)


def test_list_index_on_concrete_with_start(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 3)
        assert [1, 2, 3].index(x, 1) == 2


def test_list_index_keeps_bounds_symbolic(space) -> None:
    ls = proxy_for_type(List[int], "ls")
    start = proxy_for_type(int, "start")
    with ResumedTracing():
        space.add(len(ls) == 3)
        space.add(ls[2] == 7)
        space.add(start >= 0)
        space.add(start < 2)
        assert ls.index(7, start, 3) <= 2
        assert space.is_possible(start == 0)
        assert space.is_possible(start == 1)


def test_eval_namespaces() -> None:
    def f(i: int) -> int:
        """post: _ == i + 1"""
        return eval("i + Color.BLUE.value")

    check_states(f, CONFIRMED)


def test_bytes_specific_length(space) -> None:
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        assert space.is_possible(len(b) == 5)


def test_bytes_out_of_range_byte(space) -> None:
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        space.add(len(b) == 1)
        assert not space.is_possible(b[0] == 256)


def test_bytes_roundtrip_array_as_symbolic():
    with standalone_statespace as space:
        orig_bytes = proxy_for_type(bytes, "origbytes")
        as_array = bytearray(orig_bytes)
        new_bytes = bytes(as_array)
        assert space.is_possible(new_bytes == b"a")
        assert space.is_possible(new_bytes == b"b")


@pytest.mark.skipif(
    sys.version_info >= (3, 13),
    reason="Need to intercept UnicodeDecodeError.str in 3.13+",
)
@pytest.mark.demo
def test_bytes_decode_method():
    def f(b: bytes) -> str:
        """
        Does any 2-byte sequence represent the character "ε" in UTF-8?

        NOTE: The process of decoding involves a lot of branching;
        most problems will require minutes of processing or more.

        pre: len(b) == 2
        post: _ != "ε"
        raises: UnicodeDecodeError
        """
        return b.decode("utf8")

    check_states(f, POST_FAIL)


@pytest.mark.demo("red")
def test_bytes___str___method():
    def f(b: bytes):
        """
        Is the string form of any byte array equal to b''?

        NOTE: This conversion does not have symbolic support (yet). We are able to find
        the enpty string, but nearly any other bytes string cannot be found.

        post: _ != "b''"
        """
        return str(b)

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_bytearray___add___method():
    def f(a: bytes, count: int) -> bytearray:
        """
        Can some repetitions of a 3-character byte string produce "abcabc"?
        pre: len(a) == 3
        post: _ != b"abcabc"
        """
        ba = bytearray()
        for _ in range(count):
            ba += a
        return ba

    check_states(f, POST_FAIL)


def test_bytearray_mutation_rejects_out_of_range():
    with standalone_statespace:
        ba = proxy_for_type(bytearray, "ba")
        for out_of_range in (-1, 256, 300):
            with pytest.raises(ValueError):
                ba.append(out_of_range)
            with pytest.raises(ValueError):
                ba.insert(0, out_of_range)
            with pytest.raises(ValueError):
                ba.extend([out_of_range])


def test_bytearray_append_enforces_byte_range():
    # Regression: bytearray mutators used to store an out-of-range value silently
    # (see changelog), so CrossHair unsoundly believed a bytearray could hold a
    # byte outside 0..255.  Either the mutation raises, or the byte is in range.
    def f(x: int) -> bool:
        """post: _"""
        ba = bytearray()
        try:
            ba.append(x)
        except ValueError:
            return True
        return 0 <= ba[0] <= 255

    check_states(f, CONFIRMED)


def test_extend_concrete_bytearray():
    with standalone_statespace as space:
        b = bytearray(b"abc")
        xyz = proxy_for_type(bytearray, "xyz")
        b.extend(xyz)
        assert not space.is_possible(b[0] != ord("a"))
        assert space.is_possible(len(b) > 3)


def test_bytearray_slice():
    with standalone_statespace as space:
        xyz = proxy_for_type(bytearray, "xyz")
        space.add(xyz.__len__() == 3)
        assert type(xyz[1:]) is bytearray


def test_memoryview_compare():
    with standalone_statespace as space:
        mv1 = proxy_for_type(memoryview, "mv1")
        mv2 = proxy_for_type(memoryview, "mv2")
        len1, len2 = len(mv1), len(mv2)
        space.add(len1 == 0)
        space.add(len2 == 0)
        views_equal = mv1 == mv2
        with NoTracing():
            assert views_equal is True


def test_memoryview_cast():
    with standalone_statespace as space:
        val = proxy_for_type(int, "val")
        space.add(val == 254)
        mv = memoryview(bytearray([val]))
        assert mv.cast("b")[0] == -2


def test_memoryview_context_manager():
    with standalone_statespace as space:
        data = proxy_for_type(bytes, "data")
        space.add(data.__len__() == 1)
        with memoryview(data) as mv:
            assert mv[0] == data[0]


def test_memoryview_toreadonly():
    with standalone_statespace as space:
        mv = memoryview(proxy_for_type(bytearray, "mv"))
        space.add(mv.__len__() == 1)
        mv2 = mv.toreadonly()
        mv[0] = 12
        assert mv2[0] == 12
        assert mv2[0:1].readonly
        with pytest.raises(TypeError):
            mv2[0] = 24


def test_memoryview_properties():
    with standalone_statespace as space:
        symbolic_mv = proxy_for_type(memoryview, "symbolic_mv")
        space.add(symbolic_mv.__len__() == 1)
        concrete_mv = memoryview(b"a" if symbolic_mv.readonly else bytearray(b"a"))
        assert symbolic_mv.contiguous == concrete_mv.contiguous
        assert symbolic_mv.c_contiguous == concrete_mv.c_contiguous
        assert symbolic_mv.f_contiguous == concrete_mv.f_contiguous
        assert symbolic_mv.readonly == concrete_mv.readonly
        assert symbolic_mv.format == concrete_mv.format
        assert symbolic_mv.itemsize == concrete_mv.itemsize
        assert symbolic_mv.nbytes == concrete_mv.nbytes
        assert symbolic_mv.ndim == concrete_mv.ndim
        assert symbolic_mv.shape == concrete_mv.shape
        assert symbolic_mv.strides == concrete_mv.strides
        assert symbolic_mv.suboffsets == concrete_mv.suboffsets


def test_memoryview_readonly_write_raises():
    with standalone_statespace as space:
        mv = memoryview(proxy_for_type(bytes, "mv"))
        space.add(mv.__len__() == 1)
        assert mv.readonly
        with pytest.raises(TypeError):
            mv[0] = 12


def test_proxied_memoryview_can_be_readonly():
    def f(mv: memoryview) -> bool:
        """post: not _"""
        return mv.readonly

    check_states(f, POST_FAIL)


def test_proxied_memoryview_can_be_writable():
    def f(mv: memoryview) -> bool:
        """post: _"""
        return mv.readonly

    check_states(f, POST_FAIL)


def test_chr(space):
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(10 <= i)
        space.add(i < 256)
        c = chr(i)
        assert space.is_possible(ord(c) == ord("a"))
        assert not space.is_possible(ord(c) == 0)


def test_ord(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 1)
        i = ord(s)
        assert space.is_possible(i == 42)
        assert not space.is_possible(i > sys.maxunicode)


def test_unicode_support(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 1)
        assert space.is_possible(s == "a")
        assert space.is_possible(s == "\u1234")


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


@pytest.mark.xfail(
    reason="PreciseIeeeSymbolicFloat.is_integer() raises on non-finite values",
    raises=(OverflowError, ValueError),
    strict=True,
)
@pytest.mark.parametrize("val", [math.inf, -math.inf, math.nan])
def test_float_is_integer_nonfinite(space, val):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    x = PreciseIeeeSymbolicFloat("x")
    space.add(smt.eq(x.var, smt.fp_val(val, smt.sort_of(x.var))))
    with ResumedTracing():
        assert not x.is_integer()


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
