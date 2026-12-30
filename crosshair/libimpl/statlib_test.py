import stat

import pytest

from crosshair.core import proxy_for_type, realize
from crosshair.libimpl.builtinslib import smt_not
from crosshair.statespace import POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing

_MODE_TYPE_TESTS = [
    (func_name, flag_name)
    for func_name, flag_name in (
        ("S_ISDIR", "S_IFDIR"),
        ("S_ISCHR", "S_IFCHR"),
        ("S_ISBLK", "S_IFBLK"),
        ("S_ISREG", "S_IFREG"),
        ("S_ISFIFO", "S_IFIFO"),
        ("S_ISLNK", "S_IFLNK"),
        ("S_ISSOCK", "S_IFSOCK"),
        ("S_ISDOOR", "S_IFDOOR"),
        ("S_ISPORT", "S_IFPORT"),
        ("S_ISWHT", "S_IFWHT"),
    )
    if hasattr(stat, func_name)
]


class _OnlyIndex:
    def __index__(self):
        return stat.S_IFDIR


class _OverriddenModInt(int):
    def __mod__(self, other):
        return 999


def _outcome(fn, arg):
    try:
        return ("return", realize(fn(arg)))
    except Exception as exc:
        return (type(exc), str(exc))


def test_S_ISDIR_reachable():
    def isdir_reachable(mode: int) -> bool:
        """
        pre: 0 <= mode < 2**16
        post: not _
        """
        return stat.S_ISDIR(mode)

    check_states(isdir_reachable, POST_FAIL)


def test_S_IMODE_reachable():
    def imode_reachable(mode: int) -> int:
        """
        pre: 0 <= mode < 2**16
        post: _ != 0o4755
        """
        return stat.S_IMODE(mode)

    check_states(imode_reachable, POST_FAIL)


def test_S_IFMT_reachable():
    def ifmt_reachable(mode: int) -> int:
        """
        pre: 0 <= mode < 2**16
        post: _ != stat.S_IFREG
        """
        return stat.S_IFMT(mode)

    check_states(ifmt_reachable, POST_FAIL)


@pytest.mark.parametrize("func_name,flag_name", _MODE_TYPE_TESTS)
def test_mode_predicates_stay_symbolic(space, func_name, flag_name):
    fn = getattr(stat, func_name)
    flag = getattr(stat, flag_name, 0)
    mode = proxy_for_type(int, "mode")
    with ResumedTracing():
        space.add(mode >= 0)
        space.add(mode < 2**16)
        result = fn(mode)
        if flag == 0:
            assert result is False
            assert space.is_possible(mode == 0)
            assert space.is_possible(mode == stat.S_IFDIR)
        else:
            assert space.is_possible(result)
            assert space.is_possible(smt_not(result))
            assert space.is_possible(mode == flag)
            assert space.is_possible(mode == 0)


@pytest.mark.parametrize(
    "value",
    [-1, 0, 2**16 - 1, 2**16, 2**32 - 1, 2**32, 2**64 - 1, 2**64],
)
@pytest.mark.parametrize("fn", [stat.S_IMODE, stat.S_IFMT, stat.S_ISDIR])
def test_boundary_values_match_cpython(space, fn, value):
    with NoTracing():
        expected = _outcome(fn, value)
    mode = proxy_for_type(int, "mode")
    with ResumedTracing():
        space.add(mode == value)
        actual = _outcome(fn, mode)
    assert actual == expected


def test_bool_stays_symbolic(space):
    flag = proxy_for_type(bool, "flag")
    with ResumedTracing():
        imode = stat.S_IMODE(flag)
        ifmt = stat.S_IFMT(flag)
        isdir = stat.S_ISDIR(flag)
        assert type(imode) is int
        assert type(ifmt) is int
        assert type(isdir) is bool
        assert space.is_possible(imode == 0)
        assert space.is_possible(imode == 1)
        assert not space.is_possible(ifmt != 0)
        assert isdir is False
        assert space.is_possible(flag)
        assert space.is_possible(smt_not(flag))


@pytest.mark.parametrize(
    "arg",
    [1.5, "1", None, _OnlyIndex(), _OverriddenModInt(stat.S_IFDIR | 0o755)],
)
def test_non_int_and_int_subclass_match_cpython(space, arg):
    with NoTracing():
        expected = _outcome(stat.S_ISDIR, arg)
    with ResumedTracing():
        actual = _outcome(stat.S_ISDIR, arg)
    assert actual == expected


def test_symbolic_float_and_keyword_arg_rejected(space):
    with NoTracing():
        expected = _outcome(stat.S_ISDIR, 1.5)
    assert expected[0] is TypeError
    sym_float = proxy_for_type(float, "sym_float")
    with ResumedTracing():
        assert _outcome(stat.S_ISDIR, sym_float) == expected
        with pytest.raises(TypeError):
            stat.S_ISDIR(mode=0)
