from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

import pytest

from crosshair.core import analyze_function, proxy_for_type, run_checkables
from crosshair.statespace import MessageType
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing

_PATH_TYPES = [PurePath, PurePosixPath, PureWindowsPath, Path, type(Path())]


def test_PurePath___init__(space):
    pathstr = proxy_for_type(str, "pathstr")
    with ResumedTracing():
        PurePath(pathstr)


@pytest.mark.parametrize("typ", _PATH_TYPES)
def test_proxy_for_path_type(typ, space):
    path = proxy_for_type(typ, "path")
    with ResumedTracing():
        assert isinstance(path, typ)


@pytest.mark.parametrize("typ", _PATH_TYPES)
def test_path_parameter_counterexample(typ):
    def f(p) -> str:
        """post: _ != '..'"""
        return p.name

    f.__annotations__["p"] = typ
    check_states(f, MessageType.POST_FAIL)


def test_path_parameter_is_copyable():
    def f(p: PurePosixPath) -> str:
        """post: _ != '..'"""
        return p.name

    (message,) = run_checkables(analyze_function(f))
    assert message.state == MessageType.POST_FAIL
    assert "could not copy" not in message.message
