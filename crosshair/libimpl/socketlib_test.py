import socket

import pytest

from crosshair.core import analyze_function, proxy_for_type, run_checkables
from crosshair.core_and_libs import standalone_statespace
from crosshair.statespace import MessageType
from crosshair.tracers import NoTracing


def test_inet_aton_accepts_symbolic_str():
    with standalone_statespace as space:
        with NoTracing():
            s = proxy_for_type(str, "s")
        space.add(s == "127.0.0.1")
        assert socket.inet_aton(s) == b"\x7f\x00\x00\x01"


def test_inet_pton_accepts_symbolic_str():
    with standalone_statespace as space:
        with NoTracing():
            s = proxy_for_type(str, "s")
        space.add(s == "127.0.0.1")
        assert socket.inet_pton(socket.AF_INET, s) == b"\x7f\x00\x00\x01"


@pytest.mark.skipif(not hasattr(socket, "if_nametoindex"), reason="if_nametoindex unavailable")
def test_if_nametoindex_accepts_symbolic_str():
    with standalone_statespace as space:
        with NoTracing():
            s = proxy_for_type(str, "s")
        space.add(s == "definitely_nonexistent_iface_xyz")
        with pytest.raises(OSError):
            socket.if_nametoindex(s)


def test_htons_finds_symbolic_counterexample():
    def check_htons(x: int) -> int:
        """
        pre: 0 <= x < 65536
        post: __return__ != 258
        """
        return socket.htons(x)

    messages = run_checkables(analyze_function(check_htons))
    assert any(m.state == MessageType.POST_FAIL for m in messages)


def test_ntohs_matches_cpython_errors_and_values():
    with standalone_statespace as space:
        with NoTracing():
            neg = proxy_for_type(int, "neg")
            big = proxy_for_type(int, "big")
            ok = proxy_for_type(int, "ok")
        space.add(neg == -1)
        space.add(big == 65536)
        space.add(ok == 0x0102)
        with pytest.raises(OverflowError):
            socket.ntohs(neg)
        with pytest.raises(OverflowError):
            socket.ntohs(big)
        assert socket.ntohs(ok) == socket.ntohs(0x0102)
        with pytest.raises(TypeError):
            socket.ntohs("not-an-int")  # type: ignore[arg-type]
