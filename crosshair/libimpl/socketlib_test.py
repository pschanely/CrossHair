import socket

import pytest

from crosshair.core import proxy_for_type
from crosshair.statespace import CANNOT_CONFIRM, CONFIRMED, POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing

_INTERFACES = socket.if_nameindex() if hasattr(socket, "if_nameindex") else []
_INDEX, _NAME = _INTERFACES[0] if _INTERFACES else (0, "")
needs_interface = pytest.mark.skipif(not _INTERFACES, reason="no network interfaces")


@pytest.mark.parametrize(
    "function, value",
    [
        (socket.htonl, 0x01020304),
        (socket.htons, 0x0102),
        (socket.ntohl, 0x01020304),
        (socket.ntohs, 0x0102),
        (socket.inet_aton, "1.2.3.4"),
        (socket.inet_ntoa, b"\x01\x02\x03\x04"),
        (lambda s: socket.inet_pton(socket.AF_INET, s), "1.2.3.4"),
        (lambda s: socket.inet_pton(socket.AF_INET6, s), "::1"),
        (lambda b: socket.inet_ntop(socket.AF_INET, b), b"\x01\x02\x03\x04"),
    ],
    ids=[
        "htonl",
        "htons",
        "ntohl",
        "ntohs",
        "inet_aton",
        "inet_ntoa",
        "inet_pton",
        "inet_pton-ipv6",
        "inet_ntop",
    ],
)
def test_function_accepts_symbolic(space, function, value):
    symbolic = proxy_for_type(type(value), "symbolic")
    with ResumedTracing():
        space.add(symbolic == value)
        result = function(symbolic)
    assert result == function(value)


@needs_interface
def test_interface_functions_accept_symbolic(space):
    symbolic_index = proxy_for_type(int, "index")
    symbolic_name = proxy_for_type(str, "name")
    with ResumedTracing():
        space.add(symbolic_index == _INDEX)
        space.add(symbolic_name == _NAME)
        assert socket.if_indextoname(symbolic_index) == _NAME
        assert socket.if_nametoindex(symbolic_name) == _INDEX


def test_malformed_address_is_reported_as_an_error(space):
    address = proxy_for_type(str, "address")
    with ResumedTracing():
        space.add(address == "1.2.3.")
        with pytest.raises(OSError):
            socket.inet_aton(address)


def test_code_after_inet_aton_is_checked():
    def f(s: str) -> bytes:
        """
        pre: s in ("1.2.3.4", "5.6.7.8")
        post: _ != bytes([5, 6, 7, 8])
        """
        return socket.inet_aton(s)

    check_states(f, POST_FAIL)


def test_pure_function_result_can_be_confirmed():
    def f(flag: bool) -> bytes:
        """post: _ == bytes([1, 2, 3, 4])"""
        return socket.inet_aton("1.2.3.4")

    check_states(f, CONFIRMED)


@needs_interface
def test_interface_lookup_by_index_is_not_confirmed():
    def f(flag: bool) -> str:
        """post: _ == _NAME"""
        return socket.if_indextoname(_INDEX)

    check_states(f, CANNOT_CONFIRM)


@needs_interface
def test_interface_lookup_by_name_is_not_confirmed():
    def f(flag: bool) -> int:
        """post: _ == _INDEX"""
        return socket.if_nametoindex(_NAME)

    check_states(f, CANNOT_CONFIRM)
