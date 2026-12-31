import sys
from io import BytesIO, StringIO
from typing import List, Optional, Tuple, Union

import pytest  # type: ignore

from crosshair import IgnoreAttempt
from crosshair.behavior_compare import compare_returns
from crosshair.libimpl.iolib import BackedBytesIO, BackedStringIO
from crosshair.test_util import assert_comparisons_hold


def _do_something(s: Union[StringIO, BackedStringIO], opname: str) -> object:
    if opname == "closed":
        return s.closed
    elif opname == "flush":
        s.flush()
    elif opname == "getvalue":
        return s.getvalue()
    elif opname == "line_buffering":
        return s.line_buffering
    elif opname == "newlines":
        return s.newlines
    elif opname == "read":
        return s.read()
    elif opname == "readlines":
        return s.readlines()
    elif opname == "readable":
        return s.readable()
    elif opname == "seek":
        return s.seek(1)
    elif opname == "seekable":
        return s.seekable()
    elif opname == "tell":
        return s.tell()
    elif opname == "truncate":
        return s.truncate()
    elif opname == "writable":
        return s.writable()
    elif opname == "write":
        return s.write("")
    return None


def check_stringio_realize(s: str, mode: Optional[str]):
    """post: _"""
    if mode not in (None, "", "\n", "\r", "\r\n"):
        raise IgnoreAttempt
    return compare_returns(
        lambda io: (io.getvalue(), io.newlines), BackedStringIO(s, mode)
    )


def check_stringio_readlines(s: StringIO, hint: int):
    """post: _"""

    def readlines(s, hint: int):
        return s.readlines(hint)

    return compare_returns(readlines, s, hint)


def check_stringio_writelines(s: StringIO, lines: List[str]):
    """post: _"""

    def writelines(s, lines: List[str]):
        retval = s.writelines(lines)
        return (retval, s.tell(), s.getvalue())

    return compare_returns(writelines, s, lines)


def check_stringio_seek1(s: StringIO, o1: int, w1: int):
    """post: _"""

    def seek_double(s, o1: int, w1: int) -> int:
        s.seek(o1, w1)
        return s.tell()

    return compare_returns(seek_double, s, o1, w1)


def check_stringio_seek_seek(s: StringIO, o1: int, w1: int, o2: int, w2: int):
    """post: _"""

    def seek_seek(s, o1: int, w1: int, o2: int, w2: int) -> int:
        s.seek(o1, w1)
        s.seek(o2, w2)
        return s.tell()

    return compare_returns(seek_seek, s, o1, w1, o2, w2)


def check_stringio_seek_write(s: StringIO, o1: int, w1: int, ws: str):
    """post: _"""
    # crosshair: max_uninteresting_iterations=15

    def seek_write(s, o1: int, w1: int, ws: str) -> Tuple[int, int, str]:
        s.seek(o1, w1)
        retval = s.write(ws)
        return (retval, s.tell(), s.getvalue())

    return compare_returns(seek_write, s, o1, w1, ws)


def check_stringio_seek_read(s: StringIO, pos: int, size: Optional[int]):
    """post: _"""

    def seek_read(s, pos: int, size: Optional[int]) -> Tuple[str, int]:
        s.seek(pos)
        return (s.read(size), s.tell())

    return compare_returns(seek_read, s, pos, size)


def check_stringio_seek_readline(s: StringIO, pos: int, limit: Optional[int]):
    """post: _"""

    def seek_readline(s, pos: int, limit: Optional[int]) -> Tuple[str, int]:
        s.seek(pos)
        return (s.readline(limit), s.tell())

    return compare_returns(seek_readline, s, pos, limit)


def check_stringio_seek_truncate(s: StringIO, pos: int, size: Optional[int]):
    """post: _"""

    def seek_truncate(s, pos: int, size: Optional[int]) -> Tuple[int, int, str]:
        s.seek(pos)
        return (s.truncate(size), s.tell(), s.getvalue())

    return compare_returns(seek_truncate, s, pos, size)


def check_stringio_write_newlines(newline_mode: Optional[str], ws: str):
    """post: _"""

    def write_newlines(newline_mode: Optional[str], ws: str):
        if newline_mode in (None, "", "\n", "\r", "\r\n"):
            s = StringIO("", newline_mode)
            s.write(ws)
            return s.newlines

    return compare_returns(write_newlines, newline_mode, ws)


def check_stringio_simple_operation(s: StringIO, opname: str):
    """post: _"""

    def simple_operation(s, opname: str) -> object:
        return _do_something(s, opname)

    return compare_returns(simple_operation, s, opname)


def check_stringio_operation_while_closed(s: StringIO, opname: str):
    """post: _"""

    def closed_operation(s, opname: str) -> object:
        s.close()
        return _do_something(s, opname)

    return compare_returns(closed_operation, s, opname)


def _do_something_bytes(s: Union[BytesIO, BackedBytesIO], opname: str) -> object:
    if opname == "closed":
        return s.closed
    elif opname == "flush":
        return s.flush()
    elif opname == "getvalue":
        return s.getvalue()
    elif opname == "isatty":
        return s.isatty()
    elif opname == "read":
        return s.read()
    elif opname == "read1":
        return s.read1()
    elif opname == "readline":
        return s.readline()
    elif opname == "readable":
        return s.readable()
    elif opname == "seek":
        return s.seek(1)
    elif opname == "seekable":
        return s.seekable()
    elif opname == "tell":
        return s.tell()
    elif opname == "truncate":
        return s.truncate()
    elif opname == "writable":
        return s.writable()
    elif opname == "write":
        return s.write(b"")
    return None


def check_bytesio_realize(s: bytes):
    """post: _"""

    def read_basics(s):
        return (
            s.getvalue(),
            s.tell(),
            s.readable(),
            s.writable(),
            s.seekable(),
            s.isatty(),
        )

    return compare_returns(read_basics, BackedBytesIO(s))


def check_bytesio_read(s: BytesIO, pos: int, size: Optional[int]):
    """post: _"""

    def read_at(s, pos: int, size: Optional[int]):
        s.seek(pos)
        return (s.read(size), s.tell())

    return compare_returns(read_at, s, pos, size)


def check_bytesio_readline(s: BytesIO, pos: int, limit: Optional[int]):
    """post: _"""

    def readline_at(s, pos: int, limit: Optional[int]):
        s.seek(pos)
        return (s.readline(limit), s.tell())

    return compare_returns(readline_at, s, pos, limit)


def check_bytesio_readlines(s: BytesIO, hint: int):
    """post: _"""

    def readlines(s, hint: int):
        return (s.readlines(hint), s.tell())

    return compare_returns(readlines, s, hint)


def check_bytesio_writelines(s: BytesIO, lines: List[bytes]):
    """post: _"""

    def writelines(s, lines: List[bytes]):
        retval = s.writelines(lines)
        return (retval, s.tell(), s.getvalue())

    return compare_returns(writelines, s, lines)


def check_bytesio_seek(s: BytesIO, o1: int, w1: int):
    """post: _"""

    def seek_stream(s, o1: int, w1: int) -> int:
        s.seek(o1, w1)
        return s.tell()

    return compare_returns(seek_stream, s, o1, w1)


def check_bytesio_seek_write(s: BytesIO, o1: int, w1: int, ws: bytes):
    """post: _"""
    # crosshair: max_uninteresting_iterations=15

    def seek_write(s, o1: int, w1: int, ws: bytes) -> Tuple[int, int, bytes]:
        s.seek(o1, w1)
        retval = s.write(ws)
        return (retval, s.tell(), s.getvalue())

    return compare_returns(seek_write, s, o1, w1, ws)


def check_bytesio_truncate(s: BytesIO, pos: int, size: Optional[int]):
    """post: _"""

    def seek_truncate(s, pos: int, size: Optional[int]) -> Tuple[int, int, bytes]:
        s.seek(pos)
        return (s.truncate(size), s.tell(), s.getvalue())

    return compare_returns(seek_truncate, s, pos, size)


def check_bytesio_simple_operation(s: BytesIO, opname: str):
    """post: _"""

    def simple_operation(s, opname: str) -> object:
        return _do_something_bytes(s, opname)

    return compare_returns(simple_operation, s, opname)


def check_bytesio_operation_while_closed(s: BytesIO, opname: str):
    """post: _"""

    def closed_operation(s, opname: str) -> object:
        s.close()
        return _do_something_bytes(s, opname)

    return compare_returns(closed_operation, s, opname)


# This is the only real test definition.
# It runs crosshair on each of the "check" functions defined above.
@pytest.mark.parametrize("fn_name", [fn for fn in dir() if fn.startswith("check_")])
def test_builtin(fn_name: str) -> None:
    fn = getattr(sys.modules[__name__], fn_name)
    assert_comparisons_hold(fn)
