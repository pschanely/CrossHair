from io import StringIO

import pytest

from crosshair.core import deep_realize
from crosshair.core_and_libs import standalone_statespace
from crosshair.libimpl.iolib import BackedStringIO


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
