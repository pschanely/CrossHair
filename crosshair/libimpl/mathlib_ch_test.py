import math
import sys
from fractions import Fraction
from typing import Union

import pytest  # type: ignore

from crosshair.behavior_compare import compare_results
from crosshair.core import realize
from crosshair.options import AnalysisOptionSet
from crosshair.test_util import assert_comparisons_hold


def check_copysign(
    a: Union[int, float], b: Union[int, float], realize_a: bool, realize_b: bool
):
    """post: _"""
    if realize_a:
        a = realize(a)
    if realize_b:
        b = realize(b)
    return compare_results(math.copysign, a, b)


def check_gcd(a: int, b: int):
    """
    pre: all([-10 < a, a < 10, -10 < b, b < 10])  # for performance
    post: _
    """
    return compare_results(math.gcd, a, b)


def check_floor(x: Union[int, float, bool, Fraction, str]):
    """post: _"""
    return compare_results(math.floor, x)


def check_ceil(x: Union[int, float, bool, Fraction, str]):
    """post: _"""
    return compare_results(math.ceil, x)


def check_trunc(x: Union[int, float, bool, Fraction, str]):
    """post: _"""
    return compare_results(math.trunc, x)


# Checks that find a divergence from CPython: check name -> reason. xfail'd.
KNOWN_FAILURES = {
    # https://github.com/pschanely/CrossHair/issues/708
    "check_copysign": "returns an int when given an int; CPython returns a float",
}


# This is the only real test definition.
# It runs crosshair on each of the "check" functions defined above.
@pytest.mark.parametrize("fn_name", [fn for fn in dir() if fn.startswith("check_")])
def test_builtin(fn_name: str, request) -> None:
    if fn_name in KNOWN_FAILURES:
        request.applymarker(
            pytest.mark.xfail(reason=KNOWN_FAILURES[fn_name], strict=False)
        )
    fn = getattr(sys.modules[__name__], fn_name)
    assert_comparisons_hold(fn, AnalysisOptionSet(max_uninteresting_iterations=50))
