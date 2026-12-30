from io import StringIO
from typing import IO, BinaryIO, TextIO

import pytest

from crosshair.core import deep_realize, proxy_for_type
from crosshair.core_and_libs import standalone_statespace
from crosshair.libimpl.iolib import BackedStringIO
from crosshair.statespace import POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing


@pytest.mark.parametrize("nl", [None, "", "\n", "\r\n", "\r"])
def test_StringIO_newlines(nl) -> None:
    text = "CR\rCRNL\r\nNL\nEND"
    concrete_input = StringIO(text, newline=nl)
    concrete_output = concrete_input.readlines()
    with standalone_statespace as space:
        symbolic_input = BackedStringIO(text, newline=nl)
        symbolic_output = deep_realize(symbolic_input.readlines())
    assert symbolic_output == concrete_output


@pytest.mark.parametrize("nl", [None, "", "\n", "\r\n", "\r"])
@pytest.mark.parametrize("text", ["", "ab", "a\nb", "a\r\nb", "\r", "a\rb\r\nc\n"])
@pytest.mark.parametrize("size", [0, 1, 100])
def test_StringIO_realization_preserves_newlines(text, nl, size) -> None:
    def prepare(stream):
        stream.truncate(size)
        stream.seek(2)
        return stream

    expected = prepare(StringIO(text, newline=nl))
    with standalone_statespace:
        actual = deep_realize(prepare(BackedStringIO(text, newline=nl)))
    assert type(actual) is StringIO
    assert actual.newlines == expected.newlines
    assert actual.getvalue() == expected.getvalue()
    assert actual.tell() == expected.tell()


def test_StringIO_returned_after_close():
    def f(text: str) -> StringIO:
        """post: not _.closed"""
        stream = StringIO(text, None)
        stream.close()
        return stream

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("nl", [None, "", "\n", "\r\n", "\r"])
@pytest.mark.parametrize("method", ["read", "readline"])
def test_StringIO_read_sizes(method, nl) -> None:
    text = "ab\rcd\r\nef\ngh"

    def read_from_each_position(stream):
        results = []
        for pos in range(len(text) + 4):
            for size in (None, -2, -1, 0, 1, 2, 3, 100):
                stream.seek(pos)
                results.append((getattr(stream, method)(size), stream.tell()))
        return results

    concrete_output = read_from_each_position(StringIO(text, newline=nl))
    with standalone_statespace:
        symbolic_output = deep_realize(
            read_from_each_position(BackedStringIO(text, newline=nl))
        )
    assert symbolic_output == concrete_output


@pytest.mark.parametrize("method", ["read", "readline"])
def test_StringIO_read_rejects_non_integer_sizes(method) -> None:
    with standalone_statespace:
        stream = BackedStringIO("a")
        with pytest.raises(TypeError):
            getattr(stream, method)(1.5)
        assert stream.tell() == 0


@pytest.mark.parametrize(
    "stream_type,contents_type",
    [
        (BinaryIO, bytes),
        (IO[bytes], bytes),
        (TextIO, str),
        (IO[str], str),
        (IO, str),
    ],
)
def test_typing_streams_read_contents(space, stream_type, contents_type):
    stream = proxy_for_type(stream_type, "stream")
    with ResumedTracing():
        assert isinstance(stream.read(), contents_type)


def test_TextIO_contents_are_symbolic():
    def f(stream: TextIO) -> str:
        """
        post: _ != "ab"
        """
        return stream.read()

    check_states(f, POST_FAIL)


def test_BinaryIO_contents_vary():
    def f(stream: BinaryIO) -> bytes:
        """
        post: len(_) == 0
        """
        return stream.read()

    check_states(f, POST_FAIL)
