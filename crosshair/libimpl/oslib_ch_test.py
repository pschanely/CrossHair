import ntpath
import posixpath
import sys

import pytest

from crosshair.behavior_compare import compare_results
from crosshair.test_util import assert_comparisons_hold


def check_posix_normpath(path: str):
    """post: _"""
    return compare_results(posixpath.normpath, path)


def check_posix_normpath_bytes(path: bytes):
    """post: _"""
    return compare_results(posixpath.normpath, path)


def check_nt_normpath(path: str):
    """post: _"""
    return compare_results(ntpath.normpath, path)


if sys.version_info >= (3, 12):

    def check_posix_splitroot(path: str):
        """post: _"""
        return compare_results(posixpath.splitroot, path)

    def check_posix_splitroot_bytes(path: bytes):
        """post: _"""
        return compare_results(posixpath.splitroot, path)

    def check_nt_splitroot(path: str):
        """post: _"""
        return compare_results(ntpath.splitroot, path)


def _check_param(fn_name):
    # 3.11's normpath round-trips bytes through os.fsdecode/os.fsencode:
    if sys.version_info[:2] == (3, 11) and fn_name == "check_posix_normpath_bytes":
        reason = "symbolic UTF-8 encoding mishandles surrogateescape"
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
