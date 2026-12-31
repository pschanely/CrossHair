import sys
import unicodedata

import pytest

from crosshair.behavior_compare import compare_results
from crosshair.test_util import assert_comparisons_hold


def check_decimal(ch: str):
    """pre: len(ch) == 1
    post: _
    """
    return compare_results(unicodedata.decimal, ch)


def check_decimal_default(ch: str):
    """pre: len(ch) == 1
    post: _
    """
    return compare_results(unicodedata.decimal, ch, -1)


def check_decimal_none_default(ch: str):
    """pre: len(ch) == 1
    post: _
    """
    return compare_results(unicodedata.decimal, ch, None)


def check_digit(ch: str):
    """pre: len(ch) == 1
    post: _
    """
    return compare_results(unicodedata.digit, ch)


def check_digit_default(ch: str):
    """pre: len(ch) == 1
    post: _
    """
    return compare_results(unicodedata.digit, ch, -1)


def check_digit_none_default(ch: str):
    """pre: len(ch) == 1
    post: _
    """
    return compare_results(unicodedata.digit, ch, None)


def check_numeric(ch: str):
    """pre: len(ch) == 1
    post: _
    """
    return compare_results(unicodedata.numeric, ch)


def check_numeric_default(ch: str):
    """pre: len(ch) == 1
    post: _
    """
    return compare_results(unicodedata.numeric, ch, -1)


def check_numeric_none_default(ch: str):
    """pre: len(ch) == 1
    post: _
    """
    return compare_results(unicodedata.numeric, ch, None)


# This is the only real test definition.
@pytest.mark.parametrize("fn_name", [fn for fn in dir() if fn.startswith("check_")])
def test_builtin(fn_name: str) -> None:
    fn = getattr(sys.modules[__name__], fn_name)
    assert_comparisons_hold(fn)
