import stat

import pytest

from crosshair.core import analyze_function, proxy_for_type, run_checkables
from crosshair.core_and_libs import standalone_statespace
from crosshair.statespace import MessageType
from crosshair.tracers import NoTracing


def test_s_isdir_finds_symbolic_counterexample():
    def isdir_reachable(mode: int) -> bool:
        """
        pre: 0 <= mode < 2**16
        post: not _
        """
        return stat.S_ISDIR(mode)

    messages = run_checkables(analyze_function(isdir_reachable))
    assert any(m.state == MessageType.POST_FAIL for m in messages)


def test_s_imode_finds_symbolic_counterexample():
    def imode_reachable(mode: int) -> int:
        """
        pre: 0 <= mode < 2**16
        post: _ != 0o4755
        """
        return stat.S_IMODE(mode)

    messages = run_checkables(analyze_function(imode_reachable))
    assert any(m.state == MessageType.POST_FAIL for m in messages)


def test_s_ifmt_and_errors_match_cpython():
    with standalone_statespace as space:
        with NoTracing():
            mode = proxy_for_type(int, "mode")
            neg = proxy_for_type(int, "neg")
        space.add(mode == stat.S_IFREG | 0o644)
        space.add(neg == -1)
        assert stat.S_IFMT(mode) == stat.S_IFREG
        assert stat.S_IMODE(mode) == 0o644
        assert stat.S_ISREG(mode) is True
        assert stat.S_ISDIR(mode) is False
        with pytest.raises(OverflowError):
            stat.S_IMODE(neg)
        with pytest.raises(TypeError):
            stat.S_ISDIR("not-an-int")  # type: ignore[arg-type]
