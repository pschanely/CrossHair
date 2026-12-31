import math
import sys
from fractions import Fraction

import pytest

from crosshair.core import proxy_for_type, standalone_statespace
from crosshair.libimpl.builtinslib import (
    ModelingDirector,
    PreciseIeeeSymbolicFloat,
    RealBasedSymbolicFloat,
)
from crosshair.statespace import POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing


def test_copysign_e2e():
    def can_find_minus_zero(x: float):
        """post: math.copysign(1, _) == 1"""
        if x == 0:
            return x
        return 1

    check_states(can_find_minus_zero, POST_FAIL)


@pytest.mark.parametrize(
    "FloatType", [PreciseIeeeSymbolicFloat, RealBasedSymbolicFloat]
)
def test_copysign_symbolics(FloatType, space):
    space.extra(ModelingDirector).global_representations[float] = FloatType
    x = FloatType("x")
    y = FloatType("y")
    with ResumedTracing():
        assert not space.is_possible(math.copysign(x, -0.0) > 0.0)
        assert space.is_possible(math.copysign(x, y) > 0.0)
        assert space.is_possible(math.copysign(x, y) < 0.0)


class _HasFloat:
    def __init__(self, value):
        self.value = value

    def __float__(self):
        return self.value


class _HasIndex:
    def __index__(self):
        return 6


class _FloatSubclass(float):
    def __float__(self):
        return 9.0


class _IntSubclass(int):
    def __float__(self):
        return -5.0


class _FloatIsNone:
    __float__ = None


@pytest.mark.parametrize(
    "fn,args",
    [
        (math.copysign, (3, -1)),
        (math.copysign, (True, -1)),
        (math.copysign, (Fraction(1, 2), -1)),
        (math.copysign, (_HasFloat(-2.0), 1)),
        (math.copysign, (1, _HasFloat(-2.0))),
        (math.copysign, (_HasIndex(), -1)),
        (math.copysign, ("1", 1)),
        (math.copysign, (_HasFloat(3), 1)),
        (math.copysign, (_HasFloat("1"), 1)),
        (math.copysign, (_FloatSubclass(-2.0), 1)),
        (math.copysign, (_IntSubclass(3), 1)),
        (math.copysign, (_FloatIsNone(), 1)),
        (math.isnan, (_HasFloat(3),)),
        (math.isnan, (_FloatSubclass(math.nan),)),
        (math.isinf, (_HasIndex(),)),
        (math.isfinite, ("1",)),
        (math.gcd, ()),
        (math.gcd, (-4,)),
        (math.gcd, (12, 18, 8)),
        (math.gcd, (_HasIndex(), 4)),
        (math.gcd, (4.0, 2)),
        (math.gcd, ("a", 2)),
    ],
)
def test_concrete_args_match_cpython(fn, args):
    def result():
        try:
            ret = fn(*args)
            return type(ret), ret
        except TypeError as exc:
            return TypeError, str(exc)

    expected = result()
    with standalone_statespace:
        actual = result()
    assert actual == expected


def test_copysign_of_symbolic_int_is_float(space):
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i == 3)
        signed = math.copysign(i, -1.0)
        assert isinstance(signed, float)
        assert not space.is_possible(signed != -3.0)


def test_gcd_of_three_symbolics(space):
    a, b, c = (proxy_for_type(int, name) for name in "abc")
    with ResumedTracing():
        space.add(a == 12)
        space.add(b == 18)
        space.add(c == 8)
        assert not space.is_possible(math.gcd(a, b, c) != 2)


def test_gcd_rejects_keywords(space):
    with ResumedTracing():
        with pytest.raises(TypeError):
            math.gcd(a=1)


@pytest.mark.parametrize(
    "fn,expected",
    [
        (math.isnan, False),
        (math.isinf, False),
        (math.isfinite, True),
    ],
)
def test_user_defined_float_may_return_symbolic(fn, expected, space):
    value = proxy_for_type(float, "value")
    with ResumedTracing():
        space.add(value == 2.5)
        assert fn(_HasFloat(value)) == expected


@pytest.mark.parametrize(
    "fn",
    [lambda x: math.copysign(x, -1), math.isnan, math.isinf, math.isfinite],
    ids=["copysign", "isnan", "isinf", "isfinite"],
)
def test_user_defined_float_keeps_fields_symbolic(fn, space):
    value = proxy_for_type(float, "value")

    class AddsOne:
        def __init__(self, value):
            self.value = value

        def __float__(self):
            return self.value + 1

    with ResumedTracing():
        fn(AddsOne(value))
        assert space.is_possible(value == 1.0)
        assert space.is_possible(value == 2.0)


def test_copysign_uses_symbolic_result_of_user_defined_float(space):
    value = proxy_for_type(float, "value")
    with ResumedTracing():
        space.add(value > 2)
        signed = math.copysign(_HasFloat(value), -1)
        assert space.is_possible(signed == -3.0)
        assert space.is_possible(signed == -4.0)
        assert not space.is_possible(signed > -2.0)


@pytest.mark.parametrize("fn", [math.floor, math.ceil, math.trunc])
def test_user_defined_rounding_may_use_symbolics(fn, space):
    i = proxy_for_type(int, "i")

    class Rounds:
        def _round(self):
            return i + 1

        __floor__ = __ceil__ = __trunc__ = _round

    with ResumedTracing():
        space.add(i == 4)
        assert fn(Rounds()) == 5


def test_isfinite():
    with standalone_statespace:
        with NoTracing():
            x = RealBasedSymbolicFloat("symfloat")
        assert math.isfinite(x)
        assert math.isfinite(2.3)
        assert not math.isfinite(float("nan"))


def test_isinf():
    with standalone_statespace:
        with NoTracing():
            x = RealBasedSymbolicFloat("symfloat")
        assert not math.isinf(x)
        assert not math.isinf(float("nan"))
        assert math.isinf(float("-inf"))


def test_log():
    with standalone_statespace as space:
        with NoTracing():
            i = proxy_for_type(int, "i")
            f = proxy_for_type(float, "f")
        space.add(i > 0)
        space.add(f > 0)
        math.log(i)
        math.log(f)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="sumprod is new in 3.12")
@pytest.mark.parametrize(
    "p,q",
    [
        (
            [-2.6229075025237076e16, 2.5890419884777833e-42],
            [-1.1653754856425306e-07, 1.5033765002359543e40],
        ),
        ([1.0, 2.0], [3.0]),
    ],
)
def test_sumprod_of_generators_matches_concrete(p, q, space):
    space.extra(ModelingDirector).global_representations[float] = (
        PreciseIeeeSymbolicFloat
    )
    p_symbolic = [PreciseIeeeSymbolicFloat(f"p{i}") for i in range(len(p))]
    q_symbolic = [PreciseIeeeSymbolicFloat(f"q{i}") for i in range(len(q))]
    try:
        expected = math.sumprod(p, q)
    except ValueError:
        expected = ValueError
    with ResumedTracing():
        for symbolic, concrete in zip(p_symbolic + q_symbolic, p + q):
            space.add(symbolic == concrete)
        try:
            actual = math.sumprod((x for x in p_symbolic), (x for x in q_symbolic))
        except ValueError:
            actual = ValueError
    assert actual == expected
