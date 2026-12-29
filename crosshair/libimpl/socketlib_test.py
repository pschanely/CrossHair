import socket

import pytest

import crosshair
from crosshair.core import analyze_function, proxy_for_type, run_checkables
from crosshair.statespace import CONFIRMED, POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing

needs_interface_functions = pytest.mark.skipif(
    not hasattr(socket, "if_nametoindex"), reason="no interface functions"
)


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


@needs_interface_functions
@pytest.mark.parametrize("name", [1, None, bytearray(b"lo")])
def test_if_nametoindex_rejects_non_path_types(space, name):
    with ResumedTracing():
        with pytest.raises(TypeError):
            socket.if_nametoindex(name)


@needs_interface_functions
@pytest.mark.parametrize(
    "value, error",
    [("", OSError), ("a\0", ValueError), ("x" * 300, OSError)],
)
def test_if_nametoindex_rejects_impossible_names(space, value, error):
    name = proxy_for_type(str, "name")
    with ResumedTracing():
        space.add(name == value)
        with pytest.raises(error):
            socket.if_nametoindex(name)


@needs_interface_functions
@pytest.mark.parametrize(
    "value, error",
    [
        (0, OSError),
        (-1, (OverflowError, ValueError)),
        (2**32, OverflowError),
    ],
)
def test_if_indextoname_rejects_impossible_indices(space, value, error):
    index = proxy_for_type(int, "index")
    with ResumedTracing():
        space.add(index == value)
        with pytest.raises(error):
            socket.if_indextoname(index)


@needs_interface_functions
@pytest.mark.parametrize("index", [1.0, "1", None])
def test_if_indextoname_rejects_non_integers(space, index):
    with ResumedTracing():
        with pytest.raises(TypeError):
            socket.if_indextoname(index)


@needs_interface_functions
def test_if_nametoindex_result_is_a_valid_index():
    def f(name: str) -> int:
        """
        pre: 0 < len(name) < 16 and chr(0) not in name
        post: 0 < _ < 2**32
        """
        return socket.if_nametoindex(name)

    check_states(f, CONFIRMED)


@needs_interface_functions
def test_if_indextoname_result_is_a_valid_name():
    def f(index: int) -> str:
        """
        pre: 0 < index < 2**32
        post: 0 < len(_) < 16 and chr(0) not in _
        """
        return socket.if_indextoname(index)

    check_states(f, CONFIRMED)


@needs_interface_functions
def test_repeated_if_nametoindex_calls_agree():
    def f(name: str) -> bool:
        """
        pre: 0 < len(name) < 16 and chr(0) not in name
        post: _
        """
        return socket.if_nametoindex(name) == socket.if_nametoindex(name)

    check_states(f, CONFIRMED)


@needs_interface_functions
def test_repeated_if_indextoname_calls_agree():
    def f(index: int) -> bool:
        """
        pre: 0 < index < 2**32
        post: _
        """
        return socket.if_indextoname(index) == socket.if_indextoname(index)

    check_states(f, CONFIRMED)


@needs_interface_functions
def test_name_round_trips_through_index():
    def f(name: str) -> str:
        """
        pre: 0 < len(name) < 16 and chr(0) not in name
        post: _ == name
        """
        return socket.if_indextoname(socket.if_nametoindex(name))

    check_states(f, CONFIRMED)


@needs_interface_functions
def test_index_round_trips_through_name():
    def f(index: int) -> int:
        """
        pre: 0 < index < 2**32
        post: _ == index
        """
        return socket.if_nametoindex(socket.if_indextoname(index))

    check_states(f, CONFIRMED)


@needs_interface_functions
def test_bytes_and_str_names_agree():
    def f(flag: bool) -> bool:
        """post: _"""
        index_from_bytes = socket.if_nametoindex(b"lo")  # type: ignore
        return index_from_bytes == socket.if_nametoindex("lo")

    check_states(f, CONFIRMED)


@needs_interface_functions
def test_if_nametoindex_counterexample_reproduces():
    def f(name: str) -> int:
        """
        pre: name == "eth0"
        post: _ != 7
        """
        return socket.if_nametoindex(name)

    messages = list(run_checkables(analyze_function(f)))
    assert [m.state for m in messages] == [POST_FAIL]
    assert "crosshair.patch_to_return({_socket.if_nametoindex: [7]})" in (
        messages[0].message
    )
    with crosshair.patch_to_return({socket.if_nametoindex: [7]}):
        assert f("eth0") == 7
