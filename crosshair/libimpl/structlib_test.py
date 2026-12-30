import re
import struct
import sys

import pytest

from crosshair.core import proxy_for_type, standalone_statespace
from crosshair.core_and_libs import NoTracing
from crosshair.libimpl.structlib import (
    _calcsize,
    _get_item_size,
    _iter_unpack,
    _pack,
    _pack_arg_count,
    _pack_into,
    _parse_format,
    _struct_items_total_size,
    _unpack,
    _unpack_from,
)
from crosshair.statespace import MessageType
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing, is_tracing


@pytest.mark.parametrize(
    "fmt",
    [
        ">h",
        "<i",
        ">q",
        ">h i",
        ">2h",
        ">hH",
        ">5s",
        ">10p",
        ">b",
        ">B",
        ">?",
        ">f",
        ">d",
        ">e",
        "=h",
        "!h",
        ">3h 2H",
    ],
)
def test_calcsize_matches_parse_format(fmt: str) -> None:
    """calcsize should match size computed from _parse_format + _get_item_size."""
    expected = struct.calcsize(fmt)
    prefix, items = _parse_format(fmt)
    computed = sum(_get_item_size(fc, count, prefix) for fc, count in items)
    assert computed == expected, f"Format {fmt!r}: computed {computed} != {expected}"


def test_pack_arg_count_ignores_padding() -> None:
    _, items = _parse_format(">h3x")
    assert _pack_arg_count(items) == 1
    _, items = _parse_format("3x")
    assert _pack_arg_count(items) == 0


def test_calcsize_with_symbolic_format(space) -> None:
    """calcsize with symbolic format string - should not explode (realize format)."""
    fmt = proxy_for_type(str, "fmt")
    with ResumedTracing():
        space.add(fmt == ">h")
        result = struct.calcsize(fmt)
    assert result == 2


def test_unpack_char_stays_symbolic(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x >= -32768)
        space.add(x < 32768)
        packed = struct.pack(">h3x", x)
    assert len(packed) == 5
    assert struct.pack(">h3x", 42) == _pack(">h3x", 42)


def test_pack_with_symbolic_int_bounded(space) -> None:
    """pack with bounded symbolic int (2-byte short) - should produce SymbolicBytes."""
    # x in range(-32768, 32768) always yields 2 bytes for ">h"
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x >= -32768)
        space.add(x < 32768)
        packed = struct.pack(">h", x)
        assert len(packed) == 2
        assert space.is_possible(packed[0] == 42)
        assert space.is_possible(packed[0] == 43)
        # Round-trip: unpack should give back equivalent value
        unpacked = struct.unpack(">h", packed)
        assert len(unpacked) == 1
        assert not space.is_possible(unpacked[0] != x)


def test_unpack_int(space) -> None:
    """unpack on SymbolicBytes - should produce symbolic int"""
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 2)
        unpacked = struct.unpack(">h", byts)
        assert len(unpacked) == 1
        unpacked_int = unpacked[0]
        with NoTracing():
            assert not isinstance(unpacked_int, int)
        assert space.is_possible(unpacked_int == 42)
        assert not space.is_possible(unpacked_int >= 32768)
        assert not space.is_possible(unpacked_int < -32768)
        # Verify result is usable - round-trip pack/unpack preserves value
        repacked = struct.pack(">h", unpacked_int)
        assert len(repacked) == 2
        assert not space.is_possible(repacked != byts)


def test_unpack_char(space) -> None:
    """unpack 'c' format on SymbolicBytes - should produce symbolic bytes (chunk)."""
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 1)
        unpacked = struct.unpack(">c", byts)
        chunk = unpacked[0]
        assert len(unpacked) == 1
    assert not isinstance(chunk, bytes)
    with ResumedTracing():
        assert space.is_possible(len(chunk) == 1)


def test_unpack_multiple_ints(space) -> None:
    """unpack '>2h' on SymbolicBytes - should produce tuple of symbolic ints."""
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 4)
        unpacked = struct.unpack(">2h", byts)
        assert len(unpacked) == 2
        a, b = unpacked[0], unpacked[1]
    assert not isinstance(a, int)
    assert not isinstance(b, int)
    with ResumedTracing():
        assert space.is_possible(a == 42)
        assert space.is_possible(b == 43)


def test_unpack_from(space) -> None:
    """unpack_from on SymbolicBytes with offset - should produce symbolic int."""
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 4)
        unpacked = struct.unpack_from(">h", byts, 2)
        assert len(unpacked) == 1
    assert not isinstance(unpacked[0], int)
    with ResumedTracing():
        assert space.is_possible(unpacked[0] == 42)


def test_iter_unpack(space) -> None:
    """iter_unpack on SymbolicBytes - should yield tuples of symbolic ints."""
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 4)
        items = list(struct.iter_unpack(">h", byts))
        a, b = items[0][0], items[1][0]
        assert len(items) == 2
    assert not isinstance(a, int)
    assert not isinstance(b, int)
    with ResumedTracing():
        assert space.is_possible(a == 42)
        assert space.is_possible(b == 43)


def test_pack_into(space) -> None:
    """pack_into into SymbolicByteArray - should retain symbolic state."""
    buf = proxy_for_type(bytearray, "buf")
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(len(buf) == 4)
        space.add(x >= -32768)
        space.add(x < 32768)
        struct.pack_into(">h", buf, 0, x)
        (unpacked,) = struct.unpack(">h", bytes(buf[:2]))
        assert not space.is_possible(unpacked != x)


@pytest.mark.parametrize(
    "fn,args",
    [
        (struct.unpack, (1, b"a")),
        (struct.unpack, ("i", 1)),
        (struct.pack_into, ("i", 1, 0, 1)),
        (struct.unpack_from, ("i", 1, 0)),
        (struct.iter_unpack, ("b", 1)),
        (struct.pack_into, ("i", bytearray(4), "0", 1)),
        (struct.unpack_from, ("i", b"abcd", "0")),
        (struct.pack_into, (">h", bytearray(4), 3, 1)),
        (struct.pack_into, (">h", bytearray(4), -1, 1)),
        (struct.pack_into, (">h", bytearray(4), -5, 1)),
        (struct.iter_unpack, ("h", b"abc")),
        (struct.iter_unpack, ("", b"ab")),
    ],
)
def test_errors_match_struct(space, fn, args) -> None:
    with pytest.raises(Exception) as native_error:
        fn(*args)
    with ResumedTracing(), pytest.raises(native_error.type) as symbolic_error:
        fn(*args)
    assert str(symbolic_error.value) == str(native_error.value)


@pytest.mark.parametrize("offset", [0, 2, -2, -4])
def test_pack_into_writes_in_place(space, offset) -> None:
    native_buf = bytearray(4)
    struct.pack_into(">h", native_buf, offset, 258)
    buf = bytearray(4)
    with ResumedTracing():
        struct.pack_into(">h", buf, offset, 258)
    assert buf == native_buf


def test_positional_only_signature_rejections():
    with pytest.raises(TypeError):
        _calcsize(fmt="i")
    with pytest.raises(TypeError):
        _pack(fmt="i")
    with pytest.raises(TypeError):
        _unpack(fmt="i", buffer=b"1234")
    with pytest.raises(TypeError):
        _iter_unpack(fmt="i", buffer=b"1234")


def test_unpack_from_keyword_shape_matches_struct():
    # buffer/offset are keyword-acceptable in CPython; format is positional-only.
    assert _unpack_from("i", buffer=b"1234") == struct.unpack_from("i", buffer=b"1234")
    assert _unpack_from("i", b"1234", offset=0) == struct.unpack_from(
        "i", b"1234", offset=0
    )
    with pytest.raises(TypeError):
        _unpack_from(format="i", buffer=b"1234")


def test_invalid_format_validated_before_pack_arity() -> None:
    """Like C struct.pack, reject bad format codes before counting arguments."""
    msg = "bad char in struct format"
    with pytest.raises(struct.error, match=re.escape(msg)):
        struct.pack("a")
    with pytest.raises(struct.error, match=re.escape(msg)):
        _pack("a")
    buf = bytearray(4)
    with pytest.raises(struct.error, match=re.escape(msg)):
        struct.pack_into("a", buf, 0)
    with pytest.raises(struct.error, match=re.escape(msg)):
        _pack_into("a", buf, 0)


@pytest.mark.parametrize("fmt", ["@Q", "=Q", "Q"])
def test_native_byteorder_unpack(space, fmt) -> None:
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 8)
        (unpacked,) = struct.unpack(fmt, byts)
        expected = int.from_bytes(byts, byteorder=sys.byteorder)
        assert not space.is_possible(unpacked != expected)


def test_unpack_symbolic_buffer_validates_format_like_cpython():
    with pytest.raises(ValueError) as concrete_error:
        struct.unpack("\u00e9", b"")
    with standalone_statespace:
        buf = proxy_for_type(bytes, "buf")
        assert _unpack("", buf[:0]) == ()
        with pytest.raises(ValueError) as symbolic_error:
            _unpack("\u00e9", buf)
    assert symbolic_error.type is concrete_error.type


def test_iter_unpack_preserves_tracing(space):
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 4)
        it = struct.iter_unpack(">h", byts)
        assert is_tracing()
        next(it)
        assert is_tracing()
        next(it)
        assert is_tracing()
        with pytest.raises(StopIteration):
            next(it)
        assert is_tracing()
        concrete_it = struct.iter_unpack(">h", b"\x01\x02\x03\x04")
        assert next(concrete_it) == (0x0102,)
        assert is_tracing()
        assert next(concrete_it) == (0x0304,)
        assert is_tracing()


def test_iter_unpack_preserves_tracing_off(space):
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 4)
        it = struct.iter_unpack(">h", byts)
    assert not is_tracing()
    next(it)
    assert not is_tracing()


@pytest.mark.parametrize(
    "fmt,args",
    [
        ("bi", (1, 2)),
        ("l", (2,)),
        ("L", (2,)),
        ("bh", (1, 2)),
        ("b2h", (1, 2, 3)),
        ("b0i", (1,)),
        ("b0ib", (1, 2)),
        ("b0s", (1, b"")),
        ("b0p", (1, b"")),
        ("b2s", (1, b"ab")),
        ("b2p", (1, b"a")),
        ("b3xi", (1, 2)),
        ("b1xi", (1, 2)),
        ("ib", (1, 2)),
        ("n", (-5,)),
        ("N", (5,)),
        ("f", (1.5,)),
        ("d", (2.5,)),
        ("e", (1.0,)),
        ("bf", (1, 1.5)),
        ("bd", (1, 2.5)),
        ("b0c", (1,)),
        ("b0x", (1,)),
        ("=l", (2,)),
        (">bi", (1, 2)),
    ],
)
def test_native_and_standard_pack_match_struct(fmt, args):
    prefix, items = _parse_format(fmt)
    assert _struct_items_total_size(prefix, items) == struct.calcsize(fmt)
    assert _pack(fmt, *args) == struct.pack(fmt, *args)


@pytest.mark.parametrize(
    "fmt,sample,raw_override",
    [
        ("bi", (1, 2), b"\x01\xaa\xbb\xcc" + struct.pack("i", 2)),
        ("l", (1 << (struct.calcsize("@l") * 8 - 2),), None),
        ("=l", (2,), None),
        ("b0ib", (1, 2), b"\x01\xaa\xbb\xcc\x02"),
        ("b2h", (1, 2, 3), b"\x01\xaa" + struct.pack("2h", 2, 3)),
        ("b0i", (1,), b"\x01\xaa\xbb\xcc"),
        ("b0s", (1, b""), None),
        pytest.param(
            "b0p",
            (1, b""),
            None,
            marks=pytest.mark.skipif(
                sys.version_info < (3, 12, 7),
                reason="CPython raises SystemError unpacking 0p before 3.12.7 (gh-124248)",
            ),
        ),
        ("b3xi", (1, 2), b"\x01\xaa\xbb\xcc" + struct.pack("i", 2)),
        ("@l", (1 << (struct.calcsize("@l") * 8 - 2),), None),
    ],
)
def test_native_unpack_symbolic_buffer_matches_struct(space, fmt, sample, raw_override):
    raw = raw_override if raw_override is not None else struct.pack(fmt, *sample)
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(byts == raw)
        unpacked = struct.unpack(fmt, byts)
        assert tuple(unpacked) == struct.unpack(fmt, raw)


def test_native_pack_symbolic_int_alignment(space):
    expected = struct.pack("bi", 1, 2)
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 2)
        packed = struct.pack("bi", 1, x)
        assert not space.is_possible(packed != expected)


def test_native_pack_into_size_check(space):
    native_buf = bytearray(8)
    struct.pack_into("bi", native_buf, 0, 1, 2)
    buf = bytearray(8)
    sym_buf = proxy_for_type(bytearray, "sym_buf")
    with pytest.raises(struct.error) as native_error:
        struct.pack_into("bi", bytearray(7), 0, 1, 2)
    with ResumedTracing():
        struct.pack_into("bi", buf, 0, 1, 2)
        with pytest.raises(struct.error) as symbolic_error:
            struct.pack_into("bi", bytearray(7), 0, 1, 2)
        space.add(len(sym_buf) == 8)
        struct.pack_into("bi", sym_buf, 0, 1, 2)
        assert not space.is_possible(bytes(sym_buf) != bytes(native_buf))
    assert buf == native_buf
    assert str(symbolic_error.value) == str(native_error.value)


def test_unpack_symbolic_rejects_oversized_buffer(space):
    byts = proxy_for_type(bytes, "byts")
    with pytest.raises(struct.error) as native_error:
        struct.unpack(">h", b"\x00\x00\x00")
    with ResumedTracing():
        space.add(len(byts) == 3)
        with pytest.raises(struct.error) as symbolic_error:
            struct.unpack(">h", byts)
    assert str(symbolic_error.value) == str(native_error.value)


def test_unpack_from_allows_trailing_bytes(space):
    assert _unpack_from(">b", b"ab") == struct.unpack_from(">b", b"ab")
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(byts == b"abcd")
        unpacked = struct.unpack_from(">b", byts, 1)
        assert tuple(unpacked) == struct.unpack_from(">b", b"abcd", 1)


@pytest.mark.parametrize(
    "fmt,buf,offset",
    [
        ("", b"ab", 2),
        ("", b"ab", -2),
        (">h", b"ab", -2),
    ],
)
def test_unpack_from_symbolic_boundary_offsets(space, fmt, buf, offset):
    expected = struct.unpack_from(fmt, buf, offset)
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(byts == buf)
        assert tuple(struct.unpack_from(fmt, byts, offset)) == expected


def test_unpack_from_unconstrained_symbolic_length():
    def positive_offset(byts: bytes):
        """post: _ != 0"""
        try:
            struct.unpack_from(">h", byts, 1)
        except struct.error:
            return 0
        return 1

    def negative_offset(byts: bytes):
        """post: _ != 0"""
        try:
            struct.unpack_from(">h", byts, -1)
        except struct.error:
            return 0
        return 1

    def negative_too_short(byts: bytes):
        """post: _ != 0"""
        try:
            struct.unpack_from(">h", byts, -3)
        except struct.error:
            return 0
        return 1

    for fn in (positive_offset, negative_offset, negative_too_short):
        check_states(fn, MessageType.POST_FAIL)


@pytest.mark.parametrize(
    "fmt,buf,offset",
    [
        (">h", b"a", 0),
        (">h", b"abc", 2),
        (">h", b"abc", -1),
        (">h", b"abc", -4),
        (">h", b"a", -2),
        (">h", b"", -1),
        ("", b"ab", 3),
        ("", b"ab", -3),
        (">h", b"abcd", 2**100),
        (">h", b"abcd", -(2**100)),
        (">h", b"abcd", sys.maxsize + 1),
        (">h", b"abcd", -sys.maxsize - 2),
    ],
)
def test_unpack_from_symbolic_errors_match_struct(space, fmt, buf, offset):
    with pytest.raises(Exception) as native_error:
        struct.unpack_from(fmt, buf, offset)
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(byts == buf)
        with pytest.raises(native_error.type) as symbolic_error:
            struct.unpack_from(fmt, byts, offset)
    assert str(symbolic_error.value) == str(native_error.value)


@pytest.mark.parametrize("val", [0, 1, 5, -1, "", "abc", None, [], [1], 0.0, 0.5])
def test_pack_bool_matches_struct(val):
    assert _pack(">?", val) == struct.pack(">?", val)


def test_pack_symbolic_bool(space):
    t = proxy_for_type(bool, "t")
    f = proxy_for_type(bool, "f")
    u = proxy_for_type(bool, "u")
    with ResumedTracing():
        space.add(t)
        assert struct.pack(">?", t) == b"\x01"
        assert not space.is_possible(struct.pack(">h", t)[1] != 1)
        space.add(f.__eq__(False))
        assert struct.pack(">?", f) == b"\x00"
        assert not space.is_possible(struct.pack(">h", f)[1] != 0)
        packed_u = struct.pack(">h", u)
        assert not space.is_possible(packed_u[0] != 0)
        assert space.is_possible(packed_u[1] == 0)
        assert space.is_possible(packed_u[1] == 1)


def test_pack_symbolic_bool_q_unconstrained():
    def not_always_true(flag: bool):
        """post: _ == b'\\x01'"""
        return struct.pack(">?", flag)

    def not_always_false(flag: bool):
        """post: _ == b'\\x00'"""
        return struct.pack(">?", flag)

    check_states(not_always_true, MessageType.POST_FAIL)
    check_states(not_always_false, MessageType.POST_FAIL)


@pytest.mark.parametrize(
    "val",
    [b"A", b"", b"AB", bytearray(b"A"), memoryview(b"A"), 65, "A", None],
)
def test_pack_char_matches_struct(val):
    try:
        expected = struct.pack(">c", val)
    except struct.error as native_error:
        with pytest.raises(struct.error) as symbolic_error:
            _pack(">c", val)
        assert str(symbolic_error.value) == str(native_error)
    else:
        assert _pack(">c", val) == expected


class _IndexValue:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


class _BadIndexValue:
    def __index__(self):
        return "not int"


class _NoneIndexValue:
    __index__ = None


class _MetaWithIndex(type):
    def __index__(cls):
        return 5


class _InstanceOfMetaWithIndex(metaclass=_MetaWithIndex):
    pass


class _SubIntBadToBytes(int):
    def to_bytes(self, *args, **kwargs):
        return b"\xff\xff"


@pytest.mark.parametrize(
    "fmt,val",
    [
        (">h", 1.5),
        (">h", "a"),
        (">h", None),
        (">h", _IndexValue(5)),
        (">h", _BadIndexValue()),
        (">h", _NoneIndexValue()),
        (">h", _InstanceOfMetaWithIndex),
        (">h", _InstanceOfMetaWithIndex()),
        (">h", _SubIntBadToBytes(5)),
        (">h", _IndexValue(99999)),
        (">h", 99999),
        (">H", -1),
        ("@l", 1 << (struct.calcsize("@l") * 8 - 1)),
    ],
)
def test_pack_int_validation_matches_struct(fmt, val):
    try:
        expected = struct.pack(fmt, val)
    except Exception as native_error:
        with pytest.raises(type(native_error)) as symbolic_error:
            _pack(fmt, val)
        if sys.version_info >= (3, 12) or (
            "format requires" not in str(native_error)
            and str(native_error) != "argument out of range"
        ):
            assert str(symbolic_error.value) == str(native_error)
    else:
        assert _pack(fmt, val) == expected


def test_pack_symbolic_object_int(space):
    obj_int = proxy_for_type(object, "obj_int")
    with ResumedTracing():
        space.add(isinstance(obj_int, int))
        space.add(obj_int == 5)
        assert not space.is_possible(struct.pack(">h", obj_int) != b"\x00\x05")


def test_pack_symbolic_object_bool(space):
    obj_bool = proxy_for_type(object, "obj_bool")
    with ResumedTracing():
        space.add(isinstance(obj_bool, bool))
        packed_bool = struct.pack(">h", obj_bool)
        assert not space.is_possible(packed_bool[0] != 0)
        assert space.is_possible(packed_bool[1] == 0)
        assert space.is_possible(packed_bool[1] == 1)


def test_pack_symbolic_object_non_int(space):
    obj_str = proxy_for_type(object, "obj_str")
    with ResumedTracing():
        space.add(isinstance(obj_str, str))
        with pytest.raises(struct.error) as err:
            struct.pack(">h", obj_str)
        assert str(err.value) == "required argument is not an integer"


def test_pack_symbolic_object_unconstrained(space):
    obj = proxy_for_type(object, "obj")
    with ResumedTracing():
        try:
            packed = struct.pack(">h", obj)
        except struct.error as err:
            assert str(err) == "required argument is not an integer"
        else:
            assert len(packed) == 2
