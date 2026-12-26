import operator
import sys
from copy import deepcopy
from pathlib import PurePosixPath, PureWindowsPath
from typing import Tuple, Union

import pytest

from crosshair.behavior_compare import ResultComparison, compare_results
from crosshair.test_util import assert_comparisons_hold

# crosshair: max_uninteresting_iterations=10

AnyPurePath = Union[PurePosixPath, PureWindowsPath]
SameFlavorPair = Union[
    Tuple[PurePosixPath, PurePosixPath], Tuple[PureWindowsPath, PureWindowsPath]
]


def _copies_faithfully(obj) -> bool:
    # Before 3.13, copying can change a path: deepcopy(PureWindowsPath("/F:"))
    # is PureWindowsPath("F:").
    return sys.version_info >= (3, 13) or deepcopy(obj) == obj


def _invoker(method_name):
    def invoke(obj, *args):
        return getattr(obj, method_name)(*args)

    return invoke


def check_str(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(str, p)


def check_name(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(lambda p: p.name, p)


def check_suffix(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(lambda p: p.suffix, p)


def check_suffixes(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(lambda p: p.suffixes, p)


def check_stem(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(lambda p: p.stem, p)


def check_parts(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(lambda p: p.parts, p)


def check_anchor(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(lambda p: p.anchor, p)


def check_parent(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(lambda p: p.parent, p)


def check_parents(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(lambda p: tuple(p.parents), p)


def check_is_absolute(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(_invoker("is_absolute"), p)


def check_as_posix(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(_invoker("as_posix"), p)


def check_with_name(p: AnyPurePath, name: str) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(_invoker("with_name"), p, name)


def check_with_stem(p: AnyPurePath, stem: str) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    pre: p.name
    post: _
    """
    return compare_results(_invoker("with_stem"), p, stem)


def check_with_suffix(p: AnyPurePath, suffix: str) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(_invoker("with_suffix"), p, suffix)


def check_joinpath(p: AnyPurePath, other: str) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(_invoker("joinpath"), p, other)


def check_match(p: AnyPurePath, pattern: str) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(_invoker("match"), p, pattern)


def check_relative_to(pair: SameFlavorPair) -> ResultComparison:
    """
    pre: _copies_faithfully(pair)
    post: _
    """
    return compare_results(_invoker("relative_to"), *pair)


def check_is_relative_to(pair: SameFlavorPair) -> ResultComparison:
    """
    pre: _copies_faithfully(pair)
    post: _
    """
    return compare_results(_invoker("is_relative_to"), *pair)


def check_eq(pair: SameFlavorPair) -> ResultComparison:
    """
    pre: _copies_faithfully(pair)
    post: _
    """
    return compare_results(operator.eq, *pair)


def check_lt(pair: SameFlavorPair) -> ResultComparison:
    """
    pre: _copies_faithfully(pair)
    post: _
    """
    return compare_results(operator.lt, *pair)


def check_hash(p: AnyPurePath) -> ResultComparison:
    """
    pre: _copies_faithfully(p)
    post: _
    """
    return compare_results(hash, p)


_PERCENT_FORMATS_PATH_IN_ERRORS = (
    "check_with_name",
    "check_with_stem",
    "check_with_suffix",
)


def _check_param(fn_name):
    if sys.version_info < (3, 12) and fn_name in _PERCENT_FORMATS_PATH_IN_ERRORS:
        reason = "%r of a symbolic path can produce a symbolic str (fails natively)"
        return pytest.param(fn_name, marks=pytest.mark.xfail(reason=reason))
    return fn_name


# This is the only real test definition.
# It runs crosshair on each of the "check" functions defined above.
@pytest.mark.parametrize(
    "fn_name", [_check_param(fn) for fn in dir() if fn.startswith("check_")]
)
def test_builtin(fn_name: str) -> None:
    fn = getattr(sys.modules[__name__], fn_name)
    assert_comparisons_hold(fn)
