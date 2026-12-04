import math
import sys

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
from crosshair.util import set_debug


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
