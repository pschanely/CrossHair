import operator
import sys
from pathlib import PurePosixPath, PureWindowsPath
from typing import Tuple, Union

import pytest

from crosshair.behavior_compare import ResultComparison, compare_results
from crosshair.test_util import assert_comparisons_hold

AnyPurePath = Union[PurePosixPath, PureWindowsPath]
SameFlavorPair = Union[
    Tuple[PurePosixPath, PurePosixPath], Tuple[PureWindowsPath, PureWindowsPath]
]


def _invoker(method_name):
    def invoke(obj, *args):
        return getattr(obj, method_name)(*args)

    return invoke


def _getter(attr_name):
    def get(obj):
        return getattr(obj, attr_name)

    return get


def check_str(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(str, p)


def check_name(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(_getter("name"), p)


def check_suffix(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(_getter("suffix"), p)


def check_suffixes(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(_getter("suffixes"), p)


def check_stem(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(_getter("stem"), p)


def check_parts(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(_getter("parts"), p)


def check_anchor(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(_getter("anchor"), p)


def check_parent(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(_getter("parent"), p)


def check_parents(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(lambda p: tuple(p.parents), p)


def check_is_absolute(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(_invoker("is_absolute"), p)


def check_as_posix(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(_invoker("as_posix"), p)


def check_with_name(p: AnyPurePath, name: str) -> ResultComparison:
    """post: _"""
    return compare_results(_invoker("with_name"), p, name)


def check_with_stem(p: AnyPurePath, stem: str) -> ResultComparison:
    """post: _"""
    return compare_results(_invoker("with_stem"), p, stem)


def check_with_suffix(p: AnyPurePath, suffix: str) -> ResultComparison:
    """post: _"""
    return compare_results(_invoker("with_suffix"), p, suffix)


def check_joinpath(p: AnyPurePath, other: str) -> ResultComparison:
    """post: _"""
    return compare_results(_invoker("joinpath"), p, other)


def check_match(p: AnyPurePath, pattern: str) -> ResultComparison:
    """post: _"""
    return compare_results(_invoker("match"), p, pattern)


def check_relative_to(pair: SameFlavorPair) -> ResultComparison:
    """post: _"""
    return compare_results(_invoker("relative_to"), *pair)


def check_is_relative_to(pair: SameFlavorPair) -> ResultComparison:
    """post: _"""
    return compare_results(_invoker("is_relative_to"), *pair)


def check_eq(pair: SameFlavorPair) -> ResultComparison:
    """post: _"""
    return compare_results(operator.eq, *pair)


def check_lt(pair: SameFlavorPair) -> ResultComparison:
    """post: _"""
    return compare_results(operator.lt, *pair)


def check_hash(p: AnyPurePath) -> ResultComparison:
    """post: _"""
    return compare_results(hash, p)


# This is the only real test definition.
# It runs crosshair on each of the "check" functions defined above.
@pytest.mark.parametrize("fn_name", [fn for fn in dir() if fn.startswith("check_")])
def test_builtin(fn_name: str) -> None:
    fn = getattr(sys.modules[__name__], fn_name)
    assert_comparisons_hold(fn)
