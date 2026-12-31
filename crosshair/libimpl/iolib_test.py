from array import array
from io import SEEK_CUR, SEEK_END, SEEK_SET, BytesIO, StringIO, UnsupportedOperation
from typing import IO, BinaryIO, TextIO

import pytest

from crosshair.core import deep_realize, proxy_for_type
from crosshair.core_and_libs import standalone_statespace
from crosshair.libimpl.iolib import BackedBytesIO, BackedStringIO
from crosshair.statespace import CONFIRMED, EXEC_ERR, POST_FAIL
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


class _One:
    def __index__(self):
        return 1


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize(
    "method,args",
    [
        ("read", (1.5,)),
        ("read", (_One(),)),
        ("readline", (1.5,)),
        ("readline", (_One(),)),
        ("write", (None,)),
        ("write", (b"",)),
        ("write", (b"x",)),
        ("write", ("",)),
        ("seek", (1.5,)),
        ("seek", (None,)),
        ("seek", (-1,)),
        ("seek", (_One(),)),
        ("seek", (0, 1.0)),
        ("seek", (0, 3)),
        ("truncate", (-1,)),
        ("truncate", (0,)),
        ("truncate", (100,)),
        ("truncate", (_One(),)),
        ("getvalue", ()),
        ("__getattribute__", ("newlines",)),
        ("__getattribute__", ("line_buffering",)),
    ],
)
def test_StringIO_argument_and_closed_checks(method, args, closed) -> None:
    def outcome(stream):
        stream.seek(2)
        if closed:
            stream.close()
        try:
            result = getattr(stream, method)(*args)
        except (TypeError, ValueError) as exc:
            result = type(exc)
        return (result, None if closed else (stream.tell(), stream.getvalue()))

    expected = outcome(StringIO("abc"))
    with standalone_statespace:
        actual = deep_realize(outcome(BackedStringIO("abc")))
    assert actual == expected


def test_StringIO_truncate_rejects_non_integer_sizes() -> None:
    with standalone_statespace:
        stream = BackedStringIO("abc")
        with pytest.raises(TypeError):
            stream.truncate(1.5)
        assert stream.getvalue() == "abc"


def test_StringIO_getvalue_after_close():
    def f(text: str) -> str:
        """post: True"""
        with StringIO() as stream:
            stream.write(text)
        return stream.getvalue()

    check_states(f, EXEC_ERR)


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


# BytesIO tests


@pytest.mark.parametrize(
    "initial",
    [
        b"",
        None,
        b"abc",
        bytearray(b"abc"),
        memoryview(b"abc"),
        memoryview(bytearray(b"abc")),
        array("B", [1, 2]),
        array("H", [1, 2]),
        memoryview(array("H", [1, 2])),
    ],
)
def test_BytesIO_initial_values(initial):
    expected = BytesIO(initial).getvalue()
    with standalone_statespace:
        actual = deep_realize(BackedBytesIO(initial).getvalue())
    assert actual == expected
    assert type(actual) is bytes


@pytest.mark.parametrize("initial", [5, -1, "ab", [1, 2], [256], object()])
def test_BytesIO_rejects_invalid_initial_values(initial):
    with standalone_statespace:
        with pytest.raises(TypeError):
            BackedBytesIO(initial)


def test_BytesIO_rejects_noncontiguous_memoryview():
    view = memoryview(b"abc")[::2]
    with pytest.raises(BufferError):
        BytesIO(view)
    with standalone_statespace:
        with pytest.raises(BufferError):
            BackedBytesIO(view)


def test_BytesIO_copies_initial_buffer():
    initial = bytearray(b"abc")
    with standalone_statespace:
        stream = BackedBytesIO(initial)
        initial[0] = ord("Z")
        assert deep_realize(stream.getvalue()) == b"abc"
        stream.seek(0)
        stream.write(b"X")
        assert initial == bytearray(b"Zbc")


def test_BytesIO_initial_bytes_are_symbolic():
    with standalone_statespace as space:
        data = proxy_for_type(bytes, "data")
        stream = BackedBytesIO(data)
        with ResumedTracing():
            assert space.is_possible(stream.getvalue() == data)
            assert space.is_possible(stream.getvalue() == b"xyz")
            assert space.is_possible(stream.getvalue() != b"xyz")


def test_BytesIO_symbolic_bytearray_and_memoryview_initial():
    with standalone_statespace as space:
        data = proxy_for_type(bytearray, "data")
        space.add(data == b"ab")
        with ResumedTracing():
            from_array = BackedBytesIO(data)
            from_view = BackedBytesIO(memoryview(data))
            assert deep_realize(from_array.getvalue()) == b"ab"
            assert deep_realize(from_view.getvalue()) == b"ab"


def test_BytesIO_copies_symbolic_memoryview_initial():
    with standalone_statespace as space:
        data = proxy_for_type(bytearray, "data")
        space.add(data == b"ab")
        with ResumedTracing():
            view = memoryview(data)
            stream = BackedBytesIO(view)
            data[0] = ord("Z")
            assert deep_realize(stream.getvalue()) == b"ab"


def test_BytesIO_rejects_negative_initial_position():
    with standalone_statespace:
        with pytest.raises(ValueError):
            BackedBytesIO(b"abc", pos=-1)


@pytest.mark.parametrize("data", [b"", b"abc", b"a\nb\r\nc\n", b"\x00\xff\n", b"a\nb"])
@pytest.mark.parametrize("method", ["read", "read1"])
def test_BytesIO_read_sizes(data, method):
    def read_from_each_position(stream):
        results = []
        for pos in range(len(data) + 2):
            for size in (None, -2, -1, 0, 1, 2, 3, 100):
                stream.seek(pos)
                results.append((getattr(stream, method)(size), stream.tell()))
        return results

    expected = read_from_each_position(BytesIO(data))
    with standalone_statespace:
        actual = deep_realize(read_from_each_position(BackedBytesIO(data)))
    assert actual == expected


@pytest.mark.parametrize("data", [b"", b"abc", b"a\nb\r\nc\n", b"\x00\xff\n"])
@pytest.mark.parametrize("method", ["readline"])
def test_BytesIO_readline_sizes(data, method):
    def read_from_each_position(stream):
        results = []
        for pos in range(len(data) + 2):
            for size in (None, -2, -1, 0, 1, 2, 3, 100):
                stream.seek(pos)
                results.append((getattr(stream, method)(size), stream.tell()))
        return results

    expected = read_from_each_position(BytesIO(data))
    with standalone_statespace:
        actual = deep_realize(read_from_each_position(BackedBytesIO(data)))
    assert actual == expected


@pytest.mark.parametrize("data", [b"", b"abc", b"a\nb\nc", b"a\n\nb\n", b"a\nb"])
def test_BytesIO_readlines_parity(data):
    def read_lines_everywhere(stream):
        results = []
        for pos in range(len(data) + 2):
            for hint in (None, -2, -1, 0, 1, 2, 3, 4, 5, 100):
                stream.seek(pos)
                results.append((stream.readlines(hint), stream.tell()))
        return results

    expected = read_lines_everywhere(BytesIO(data))
    with standalone_statespace:
        actual = deep_realize(read_lines_everywhere(BackedBytesIO(data)))
    assert actual == expected


def test_BytesIO_readlines_symbolic_hint():
    def f(hint: int) -> int:
        """
        post: _ >= 0
        """
        stream = BytesIO(b"a\nb\n" + b"c" * 4)
        return len(stream.readlines(hint))

    check_states(f, CONFIRMED)


def test_BytesIO_readlines_symbolic_contents_vary():
    def f(data: bytes) -> int:
        """
        post: _ == 0
        """
        return len(BytesIO(data).readlines())

    check_states(f, POST_FAIL)


@pytest.mark.parametrize(
    "initial,pos,lines",
    [
        (b"abcdef", 0, [b"XY"]),
        (b"abcdef", 2, [b"XY"]),
        (b"abcdef", 6, [b"XY"]),
        (b"abcdef", 8, [b"XY"]),
        (b"abcdef", 10, []),
        (b"", 0, [b"ab", b"cd"]),
        (b"abcdef", 4, [b"X", bytearray(b"YZ"), memoryview(b"!")]),
    ],
)
def test_BytesIO_writelines_parity(initial, pos, lines):
    def run(stream):
        stream.seek(pos)
        result = stream.writelines(lines)
        return result, stream.tell(), stream.getvalue()

    expected = run(BytesIO(initial))
    with standalone_statespace:
        actual = deep_realize(run(BackedBytesIO(initial)))
    assert actual == expected


@pytest.mark.parametrize(
    "initial,pos,data",
    [
        (b"abcdef", 0, b""),
        (b"abcdef", 2, b""),
        (b"abcdef", 8, b""),
        (b"abcdef", 2, b"XY"),
        (b"abcdef", 6, b"XY"),
        (b"abcdef", 8, b"XY"),
        (b"abcdef", 10, b"XY"),
        (b"", 0, b"abc"),
        (b"abcdef", 2, bytearray(b"XY")),
        (b"abcdef", 2, memoryview(b"XY")),
    ],
)
def test_BytesIO_write_parity(initial, pos, data):
    def run(stream):
        stream.seek(pos)
        result = stream.write(data)
        return result, stream.tell(), stream.getvalue()

    expected = run(BytesIO(initial))
    with standalone_statespace:
        actual = deep_realize(run(BackedBytesIO(initial)))
    assert actual == expected


def test_BytesIO_concrete_and_symbolic_readinto():
    initial = b"abcdef"
    buf = bytearray(b"ZZZZZ")
    with standalone_statespace:
        stream = BackedBytesIO(initial)
        stream.seek(2)
        n = stream.readinto(buf)
        assert n == 4
        assert bytes(buf) == b"cdefZ"
        assert deep_realize(stream.tell()) == 6
        stream.seek(4)
        buf2 = bytearray(b"ZZZZZ")
        n2 = stream.readinto1(buf2)
        assert n2 == 2
        assert bytes(buf2) == b"efZZZ"

    with standalone_statespace as space:
        stream = BackedBytesIO(b"abcdef")
        stream.seek(4)
        buf = proxy_for_type(bytearray, "buf")
        space.add(len(buf) == 4)
        with ResumedTracing():
            n = stream.readinto(buf)
            assert space.is_possible(n == 2)
            assert not space.is_possible(n != 2)
            assert not space.is_possible(buf != b"ef" + b"\x00" * 2)
            assert deep_realize(stream.tell()) == 6


def test_BytesIO_readinto_memoryview_targets():
    target = bytearray(b"ZZZZZ")
    arr = array("H", [0, 0, 0])
    raw_view = memoryview(arr)
    with standalone_statespace as space:
        stream = BackedBytesIO(b"abcdef")
        stream.seek(1)
        view = memoryview(target)
        with ResumedTracing():
            n = stream.readinto(view)
        assert n == 5
        assert bytes(target) == b"bcdef"
        assert deep_realize(stream.tell()) == 6

        stream.seek(3)
        n2 = stream.readinto(raw_view)
        assert n2 == 3
        assert arr.tobytes() == b"def\x00\x00\x00"

        stream = BackedBytesIO(b"abcdef")
        source = proxy_for_type(bytearray, "source")
        space.add(len(source) == 2)
        with ResumedTracing():
            source_mv = memoryview(source)
            n3 = stream.readinto(source_mv)
            assert deep_realize(n3) == 2
            assert deep_realize(source) == b"ab"


@pytest.mark.parametrize(
    "bad_buffer",
    [b"abc", "abc", memoryview(b"abc"), 1, None, memoryview(bytearray(b"abcdef"))[::2]],
)
@pytest.mark.parametrize("method", ["readinto", "readinto1"])
def test_BytesIO_readinto_rejects_invalid_buffers(bad_buffer, method):
    def outcome(stream):
        try:
            return getattr(stream, method)(bad_buffer)
        except Exception as exc:
            return type(exc)

    expected = outcome(BytesIO(b"abcdef"))
    with standalone_statespace:
        actual = deep_realize(outcome(BackedBytesIO(b"abcdef")))
    assert actual == expected


def test_BytesIO_seek_parity():
    def seek_everywhere(stream):
        results = []
        for start in (0, 2, 6, 10):
            for args in (
                (0,),
                (1,),
                (-1,),
                (0, SEEK_SET),
                (2, SEEK_SET),
                (-1, SEEK_SET),
                (100, SEEK_SET),
                (0, SEEK_CUR),
                (1, SEEK_CUR),
                (-1, SEEK_CUR),
                (-100, SEEK_CUR),
                (0, SEEK_END),
                (-1, SEEK_END),
                (-100, SEEK_END),
                (5, SEEK_END),
                (0, 3),
                (0, -1),
                (1.5, 0),
                (0, 1.5),
                (None,),
            ):
                stream.seek(start)
                try:
                    result = stream.seek(*args)
                    results.append((result, stream.tell()))
                except Exception as exc:
                    results.append((type(exc), stream.tell()))
        return results

    expected = seek_everywhere(BytesIO(b"abcdef"))
    with standalone_statespace:
        actual = deep_realize(seek_everywhere(BackedBytesIO(b"abcdef")))
    assert actual == expected


def test_BytesIO_truncate_parity():
    def truncate_everywhere(stream):
        results = []
        for start in (0, 2, 6, 10):
            for size in (None, -1, 0, 1, 3, 6, 10, 1.5, _One()):
                stream.seek(start)
                try:
                    result = stream.truncate(size)
                    results.append(
                        (result, stream.tell(), stream.getvalue()),
                    )
                except Exception as exc:
                    results.append((type(exc), stream.tell(), stream.getvalue()))
                stream.seek(0)
                stream.write(b"abcdef")
        return results

    expected = truncate_everywhere(BytesIO(b"abcdef"))
    with standalone_statespace:
        actual = deep_realize(truncate_everywhere(BackedBytesIO(b"abcdef")))
    assert actual == expected


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize(
    "method,args",
    [
        ("read", (1.5,)),
        ("read", (None,)),
        ("read", (_One(),)),
        ("read1", (1.5,)),
        ("read1", (_One(),)),
        ("readline", (1.5,)),
        ("readline", (None,)),
        ("readline", (_One(),)),
        ("readlines", (1.5,)),
        ("readlines", (None,)),
        ("readlines", (_One(),)),
        ("write", (None,)),
        ("write", ("x",)),
        ("write", (b"x",)),
        ("write", (bytearray(b"x"),)),
        ("write", (memoryview(b"x"),)),
        ("writelines", ([1],)),
        ("writelines", ("ab",)),
        ("writelines", ([b"x"],)),
        ("seek", (1.5,)),
        ("seek", (None,)),
        ("seek", (-1,)),
        ("seek", (_One(),)),
        ("seek", (0, 1.0)),
        ("seek", (0, 3)),
        ("seek", (-1, SEEK_SET)),
        ("seek", (-1, SEEK_CUR)),
        ("seek", (-1, SEEK_END)),
        ("truncate", (-1,)),
        ("truncate", (0,)),
        ("truncate", (100,)),
        ("truncate", (_One(),)),
        ("truncate", (1.5,)),
        ("truncate", (None,)),
        ("getvalue", ()),
        ("tell", ()),
        ("flush", ()),
        ("readable", ()),
        ("writable", ()),
        ("seekable", ()),
        ("isatty", ()),
    ],
)
def test_BytesIO_argument_and_closed_checks(method, args, closed):
    def outcome(stream):
        stream.seek(2)
        if closed:
            stream.close()
        try:
            result = getattr(stream, method)(*args)
            if isinstance(result, (bytes, bytearray)):
                result = bytes(result)
        except (TypeError, ValueError, BufferError) as exc:
            result = type(exc)
        final = None if closed else (stream.tell(), stream.getvalue())
        return (result, final)

    expected = outcome(BytesIO(b"abc"))
    with standalone_statespace:
        actual = deep_realize(outcome(BackedBytesIO(b"abc")))
    assert actual == expected


def test_BytesIO_getbuffer():
    with standalone_statespace:
        stream = BackedBytesIO(b"abc")
        view = stream.getbuffer()
        assert deep_realize(view.tobytes()) == b"abc"
        assert not view.readonly
        assert view is not None
        view[1] = ord("Z")
        assert deep_realize(stream.getvalue()) == b"aZc"
        assert deep_realize(stream.tell()) == 0
        view[:] = b"XYZ"
        assert deep_realize(stream.getvalue()) == b"XYZ"
        with pytest.raises(BufferError):
            stream.write(b"!")
        with pytest.raises(BufferError):
            stream.truncate(1)
        with pytest.raises(BufferError):
            stream.close()
        assert not stream.closed
        view.release()
        stream.write(b"!")
        assert deep_realize(stream.getvalue()) == b"!YZ"
        stream.close()


def test_BytesIO_getbuffer_exports_track_derived_views():
    with standalone_statespace:
        stream = BackedBytesIO(b"abc")
        view = stream.getbuffer()
        readonly = view.toreadonly()
        sliced = view[1:]
        view.release()
        with pytest.raises(BufferError):
            stream.close()
        readonly.release()
        with pytest.raises(BufferError):
            stream.close()
        sliced.release()
        stream.close()
        assert stream.closed


def test_BytesIO_getbuffer_released_view_errors():
    with standalone_statespace:
        stream = BackedBytesIO(b"abc")
        view = stream.getbuffer()
        view.release()
        view.release()
        for operation in (
            lambda: len(view),
            lambda: view[0],
            lambda: view.tobytes(),
            lambda: view.tolist(),
            lambda: list(view),
            lambda: view.readonly,
            lambda: view.toreadonly(),
            lambda: view[0:1],
        ):
            with pytest.raises(ValueError):
                operation()
        assert not (view == b"abc")
        assert view != b"abc"
        stream.close()


def test_BytesIO_getbuffer_closed():
    with standalone_statespace:
        stream = BackedBytesIO(b"abc")
        stream.close()
        with pytest.raises(ValueError):
            stream.getbuffer()


def test_BytesIO_getbuffer_symbolic_contents():
    with standalone_statespace as space:
        data = proxy_for_type(bytes, "data")
        stream = BackedBytesIO(data)
        view = stream.getbuffer()
        with ResumedTracing():
            assert space.is_possible(view.tobytes() == data)
            assert space.is_possible(view.tobytes() == b"x")
        view.release()
        assert not stream.closed


@pytest.mark.parametrize("closed", [False, True])
def test_BytesIO_context_manager_and_iteration(closed):
    def exercise(make_stream):
        lines = []
        try:
            if closed:
                stream = make_stream(b"a\nb\n")
                stream.close()
                with stream:
                    pass
            else:
                with make_stream(b"a\nb\n") as stream:
                    lines.append(stream.readline())
                    lines.extend(list(stream))
                return lines, stream.closed
        except Exception as exc:
            return type(exc)

    def make_concrete(data):
        return BytesIO(data)

    expected = exercise(make_concrete)
    with standalone_statespace:

        def make_symbolic(data):
            return BackedBytesIO(data)

        actual = exercise(make_symbolic)
    assert actual == expected


def test_BytesIO_iteration_exhaustion_and_two_contexts():
    with standalone_statespace:
        stream = BackedBytesIO(b"a\nb")
        assert list(stream) == [b"a\n", b"b"]
        with pytest.raises(StopIteration):
            next(stream)
        with stream:
            assert stream.__enter__() is stream
        assert stream.closed


def test_BytesIO_flags_and_errors_after_close():
    with standalone_statespace:
        stream = BackedBytesIO(b"abc")
        assert stream.readable()
        assert stream.writable()
        assert stream.seekable()
        assert not stream.isatty()
        stream.flush()
        stream.close()
        assert stream.closed
        stream.close()
        assert isinstance(stream, BytesIO)
        for operation in (
            lambda: stream.read(),
            lambda: stream.read1(),
            lambda: stream.readline(),
            lambda: stream.readlines(),
            lambda: stream.readinto(bytearray(2)),
            lambda: stream.readinto1(bytearray(2)),
            lambda: stream.write(b"x"),
            lambda: stream.writelines([b"x"]),
            lambda: stream.getvalue(),
            lambda: stream.getbuffer(),
            lambda: stream.tell(),
            lambda: stream.seek(0),
            lambda: stream.truncate(),
            lambda: stream.flush(),
            lambda: stream.readable(),
            lambda: stream.writable(),
            lambda: stream.seekable(),
            lambda: stream.isatty(),
        ):
            with pytest.raises(ValueError):
                operation()
        with pytest.raises(UnsupportedOperation):
            stream.detach()
        with pytest.raises(UnsupportedOperation):
            stream.fileno()


def test_BytesIO_realization_preserves_state():
    for initial, pos in [(b"", 0), (b"abcdef", 0), (b"abcdef", 2), (b"abcdef", 8)]:
        with standalone_statespace:
            stream = BackedBytesIO(initial, pos=pos)
            realized = deep_realize(stream)
            assert type(realized) is BytesIO
            assert realized.getvalue() == initial
            assert realized.tell() == pos
            assert not realized.closed
            assert repr(realized) == repr(BytesIO(initial)) or isinstance(
                repr(realized), str
            )
            stream.close()
            closed_realized = deep_realize(stream)
            assert type(closed_realized) is BytesIO
            assert closed_realized.closed


def test_BytesIO_realization_exact_bytes_for_symbolic_contents():
    with standalone_statespace as space:
        data = proxy_for_type(bytes, "data")
        space.add(data == b"hi")
        stream = BackedBytesIO(data, pos=1)
        with ResumedTracing():
            realized = deep_realize(stream)
        assert type(realized) is BytesIO
        assert realized.getvalue() == b"hi"
        assert realized.tell() == 1


def test_BytesIO_deepcopy_is_independent():
    from copy import deepcopy

    with standalone_statespace:
        stream = BackedBytesIO(b"abcdef", pos=2)
        duplicate = deepcopy(stream)
        duplicate.write(b"XY")
        assert deep_realize(stream.getvalue()) == b"abcdef"
        assert deep_realize(duplicate.getvalue()) == b"abXYef"
        assert deep_realize(stream.tell()) == 2
        assert deep_realize(duplicate.tell()) == 4


def test_BytesIO_repr_mentions_contents_and_position():
    with standalone_statespace:
        assert repr(BackedBytesIO(b"abc")) == "BackedBytesIO(b'abc')"
        assert repr(BackedBytesIO(b"abc", pos=2)) == ("BackedBytesIO(b'abc', pos=2)")


def test_BytesIO_constructed_in_function_with_symbolic_bytes():
    def f(data: bytes) -> bytes:
        """post: _ != data"""
        stream = BytesIO(data)
        return stream.getvalue()

    check_states(f, POST_FAIL)


def test_BytesIO_write_in_function_with_symbolic_bytes():
    def f(data: bytes) -> bytes:
        """post: len(_) == 0"""
        stream = BytesIO()
        stream.write(data)
        return stream.getvalue()

    check_states(f, POST_FAIL)


def test_BytesIO_read_in_function_with_symbolic_contents():
    def f(data: bytes) -> bytes:
        """post: _ != data"""
        return BytesIO(data).read()

    check_states(f, POST_FAIL)


def test_BytesIO_seek_tell_in_function():
    def f(pos: int) -> int:
        """post: _ >= 0"""
        stream = BytesIO(b"abcdef")
        stream.seek(pos, SEEK_END)
        return stream.tell()

    check_states(f, CONFIRMED)


def test_BytesIO_truncate_in_function():
    def f(size: int) -> bytes:
        """
        pre: size >= 0
        post: len(_) == min(size, 6)
        """
        stream = BytesIO(b"abcdef")
        stream.truncate(size)
        return stream.getvalue()

    check_states(f, CONFIRMED)


def test_BytesIO_parameter_read_contents_vary():
    def f(stream: BytesIO) -> bytes:
        """post: len(_) == 0"""
        return stream.read()

    check_states(f, POST_FAIL)


def test_BytesIO_parameter_methods_work():
    def f(stream: BytesIO) -> bool:
        """post: _"""
        assert stream.readable()
        assert stream.writable()
        assert stream.seekable()
        assert stream.tell() >= 0
        stream.write(b"abc")
        stream.seek(0)
        assert stream.read(3) == b"abc"
        assert stream.getvalue().startswith(b"abc")
        return True

    check_states(f, CONFIRMED)


def test_BytesIO_closed_operations_raise_in_function():
    def f() -> bool:
        """post: _"""
        stream = BytesIO(b"abc")
        stream.close()
        try:
            stream.read()
        except ValueError:
            return True
        return False

    check_states(f, CONFIRMED)


def test_BytesIO_returned_after_close():
    def f(data: bytes) -> BytesIO:
        """post: not _.closed"""
        stream = BytesIO(data)
        stream.close()
        return stream

    check_states(f, POST_FAIL)


def test_BinaryIO_parameter_is_backed_bytesio():
    def f(stream: BinaryIO) -> int:
        """
        pre: stream.tell() == 0
        post: _ == 0
        """
        stream.seek(0, SEEK_END)
        stream.write(b"XYZ")
        stream.seek(0)
        return len(stream.read())

    check_states(f, POST_FAIL)
