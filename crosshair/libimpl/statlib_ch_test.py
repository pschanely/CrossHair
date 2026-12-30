import stat

import pytest

from crosshair.behavior_compare import compare_results
from crosshair.test_util import assert_comparisons_hold

_STAT_FUNCS = [
    name
    for name in (
        "S_IMODE",
        "S_IFMT",
        "S_ISDIR",
        "S_ISCHR",
        "S_ISBLK",
        "S_ISREG",
        "S_ISFIFO",
        "S_ISLNK",
        "S_ISSOCK",
        "S_ISDOOR",
        "S_ISPORT",
        "S_ISWHT",
        "filemode",
    )
    if hasattr(stat, name)
]


@pytest.mark.parametrize("fn_name", _STAT_FUNCS)
def test_stat_func(fn_name):
    fn = getattr(stat, fn_name)

    def check(mode: int):
        """
        pre: 0 <= mode < 2**16
        post: _
        """
        return compare_results(fn, mode)

    assert_comparisons_hold(check)
