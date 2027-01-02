import sys
from array import array
from typing import List, Literal, Tuple

import pytest

from crosshair.core import proxy_for_type, realize, standalone_statespace
from crosshair.statespace import CONFIRMED, POST_FAIL, StateSpace
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing


def _symbolic_one_two(space, typ):
    with NoTracing():
        seq = proxy_for_type(typ, "seq" + space.uniq())
    space.add(len(seq) == 2)
    space.add(seq[0] == 1)
    space.add(seq[1] == 2)
    return seq


def test_bytes_fromhex_uppercase(space: StateSpace) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == "A0fF")
        v = bytes.fromhex(s)
        assert realize(v == b"\xa0\xff")


def test_bytearray_fromhex() -> None:
    with standalone_statespace:
        ret = bytearray.fromhex("a0 Ff")
        assert type(ret) is bytearray
        assert ret == bytearray(b"\xa0\xff")


@pytest.mark.parametrize("typ", [bytes, bytearray])
def test_encoding_constructor_arguments(typ, space) -> None:
    with ResumedTracing():
        assert typ("é", encoding="latin-1") == b"\xe9"
        assert typ("é", "ascii", errors="ignore") == b""
        assert typ(source=b"a") == b"a"
        with pytest.raises(TypeError):
            typ(b"a", encoding="utf-8")


@pytest.mark.parametrize("typ", [bytes, bytearray])
def test_encoding_constructor_preserves_symbolic_str(typ, space) -> None:
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 1)
        space.add(ord(s[0]) < 128)
        encoded = typ(s, "utf-8")
        assert space.is_possible(encoded[0] == 97)
        assert space.is_possible(encoded[0] == 98)


def test_int_from_bytes(space) -> None:
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 2)
        number = int.from_bytes(byts, byteorder="little")
        assert space.is_possible(number == 5)


@pytest.mark.parametrize(
    "data,byteorder,signed,expected",
    [
        # Regression: low byte 0x80 alone must not sign-extend the whole width;
        # a buggy implementation returned -65408 (128 - 65536) here.
        (b"\x00\x80", "big", True, 128),
        (b"\xff\x80", "big", True, -128),
        (b"\x80\x00", "big", True, -32768),
        (b"\x80\x00", "little", True, 128),
        (b"\x00\x80", "little", True, -32768),
        (b"\x7f\xff", "big", True, 32767),
    ],
)
def test_int_from_bytes_signed_multibyte_matches_cpython(
    data: bytes,
    byteorder: Literal["big", "little"],
    signed: bool,
    expected: int,
    space: StateSpace,
) -> None:
    """Signed int.from_bytes must use two's complement over the full width (CPython)."""
    with ResumedTracing():
        assert int.from_bytes(data, byteorder, signed=signed) == expected


def test_int_from_bytes_rejects_out_of_range_values(space):
    with ResumedTracing():
        with pytest.raises(ValueError):
            int.from_bytes([1, 256], "big")


@pytest.mark.parametrize("source_type", [None, Tuple[int, ...], List[int]])
@pytest.mark.parametrize("other_type", [None, bytes])
def test_bytearray_equality_ignores_storage_type(source_type, other_type):
    with standalone_statespace as space:
        if source_type is None:
            source = (1, 2)
        else:
            source = _symbolic_one_two(space, source_type)
        if other_type is None:
            other = b"\x01\x02"
        else:
            other = _symbolic_one_two(space, other_type)
        assert bytearray(source) == other


def test_bytearray_equals_other_byte_containers():
    with standalone_statespace:
        assert bytearray(range(1, 3)) == b"\x01\x02"
        assert bytearray([1, 2]) == array("B", [1, 2])


@pytest.mark.parametrize("method", ["find", "rfind"])
def test_bytes_search_with_end_stays_symbolic(space, method) -> None:
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        space.add(len(b) >= 3)
        result = getattr(b, method)(b"ab", 0, 3)
        assert space.is_possible(result == -1)
        assert space.is_possible(result == 0)
        assert space.is_possible(result == 1)


def test_bytes_startswith(space):
    # Regression: pre-3.12 (no PEP 688 buffer protocol) a symbolic-bytes argument
    # reached CPython's bytes.startswith/endswith unrealized and raised TypeError
    # ("first arg must be bytes ... not SymbolicBytes"); AbcString.startswith /
    # endswith now realize the affix first.
    symbolic = proxy_for_type(bytes, "x")
    symbolic_empty = proxy_for_type(bytes, "y")
    with ResumedTracing():
        space.add(len(symbolic) == 1)
        space.add(len(symbolic_empty) == 0)
        assert symbolic.startswith(symbolic_empty)  # empty prefix always matches
        assert symbolic.startswith(symbolic)  # a value starts/ends with itself
        assert symbolic.endswith(symbolic)
        assert symbolic.startswith((b"zz", symbolic_empty))  # tuple-of-prefixes form
        assert not symbolic.startswith((b"zz", b"qq"))
        assert symbolic.removeprefix(symbolic_empty) == symbolic


def test_symbolic_bytes_find_inverts():
    # The bytes search family now runs symbolically (over the shared AbcString
    # codepoint algorithms) instead of realizing the whole value, so CrossHair
    # can invert it: find a bytes whose b"xy" sits at index 2.
    def f(a: bytes) -> int:
        """post: a.find(b'xy') != 2"""
        return a.find(b"xy")

    check_states(f, POST_FAIL)


def test_symbolic_bytes_replace_inverts(space):
    a = proxy_for_type(bytes, "a")
    with ResumedTracing():
        space.add(len(a) == 2)
        assert space.is_possible(a.replace(b"a", b"b") == b"bb")


def test_symbolic_bytearray_count_inverts():
    def f(a: bytearray) -> int:
        """post: a.count(b'a') != 2"""
        return a.count(b"a")

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("typ", [bytes, bytearray])
def test_count_empty_substring_start_bounds(space, typ):
    s = proxy_for_type(typ, "s")
    start = proxy_for_type(int, "start")
    with ResumedTracing():
        space.add(len(s) == 3)
        space.add(start == 4)
        assert s.count(b"", start) == 0
        assert s.count(b"", 3) == 1


def test_symbolic_bytes_lower_inverts():
    # bytes/bytearray case + whitespace transforms now run symbolically (ASCII
    # only -- no Unicode tables), instead of realizing the whole value, so
    # CrossHair can invert them.
    def f(a: bytes) -> bytes:
        """
        pre: len(a) == 2
        post: _ != b'hi'
        """
        return a.lower()

    check_states(f, POST_FAIL)


def test_symbolic_bytes_strip_inverts():
    def f(a: bytes) -> bytes:
        """
        pre: len(a) == 4
        post: _ != b'ab'
        """
        return a.strip()

    check_states(f, POST_FAIL)


def test_symbolic_bytearray_swapcase_inverts():
    def f(a: bytearray) -> bytearray:
        """
        pre: len(a) == 2
        post: _ != bytearray(b'aB')
        """
        return a.swapcase()

    check_states(f, POST_FAIL)


def test_bytes_transforms_match_cpython(space):
    # The symbolic transforms must agree with CPython (ASCII-only case mapping;
    # whitespace = {\\t \\n \\v \\f \\r space}).  Pin a symbolic 3-byte value and
    # compare each op against the realized concrete result.
    for idx, raw in enumerate((b"Ab \t", b"xYz", b"\x00A z", b"   ", b"")):
        sym = proxy_for_type(bytes, f"s{idx}")  # fresh name: don't pile
        with ResumedTracing():  # contradictory constraints on one space
            space.add(len(sym) == len(raw))
            for i, byte in enumerate(raw):
                space.add(sym[i] == byte)
            assert realize(sym.lower()) == raw.lower()
            assert realize(sym.upper()) == raw.upper()
            assert realize(sym.swapcase()) == raw.swapcase()
            assert realize(sym.strip()) == raw.strip()
            assert realize(sym.lstrip()) == raw.lstrip()
            assert realize(sym.rstrip()) == raw.rstrip()
            assert realize(sym.strip(b"ab")) == raw.strip(b"ab")


def test_symbolic_bytearray_methods_return_bytearray(space):
    raw = bytearray(b"Ab\tCd\nEf")
    ba = proxy_for_type(bytearray, "ba")
    with ResumedTracing():
        space.add(len(ba) == len(raw))
        for i, byte in enumerate(raw):
            space.add(ba[i] == byte)
        for result, expected in (
            (ba.capitalize(), raw.capitalize()),
            (ba.center(12), raw.center(12)),
            (ba.expandtabs(), raw.expandtabs()),
            (ba.join([b"a", b"b"]), raw.join([b"a", b"b"])),
            (ba.ljust(12), raw.ljust(12)),
            (ba.rjust(12), raw.rjust(12)),
            (ba.title(), raw.title()),
            (ba.zfill(12), raw.zfill(12)),
            (ba.strip(b"Ab"), raw.strip(b"Ab")),
            (ba.lstrip(b"Ab"), raw.lstrip(b"Ab")),
            (ba.rstrip(b"Ef"), raw.rstrip(b"Ef")),
            (ba.replace(b"C", b"c"), raw.replace(b"C", b"c")),
        ):
            assert type(result) is bytearray
            assert realize(result) == expected
        for result, expected in (
            (ba.split(), raw.split()),
            (ba.rsplit(), raw.rsplit()),
            (ba.splitlines(), raw.splitlines()),
        ):
            assert all(type(part) is bytearray for part in result)
            assert realize(result) == expected
        for result, expected in (
            (ba.partition(b"C"), raw.partition(b"C")),
            (ba.rpartition(b"C"), raw.rpartition(b"C")),
        ):
            assert all(type(part) is bytearray for part in result)
            assert realize(result) == expected


@pytest.mark.skipif(
    sys.version_info < (3, 15), reason="bytearray.take_bytes requires 3.15+"
)
@pytest.mark.parametrize("n", [None, 0, 2, 4, -1, -4, 5, -5, True, 1.5, "a"])
def test_symbolic_bytearray_take_bytes(space, n):
    raw = bytearray(b"abcd")
    ba = proxy_for_type(bytearray, "ba")
    with ResumedTracing():
        space.add(len(ba) == len(raw))
        for i, byte in enumerate(raw):
            space.add(ba[i] == byte)
        try:
            taken = ba.take_bytes(n)
        except (IndexError, TypeError) as exc:
            with pytest.raises(type(exc)):
                raw.take_bytes(n)
            assert realize(ba) == b"abcd"
        else:
            assert type(taken) is bytes
            assert realize(taken) == raw.take_bytes(n)
            assert realize(ba) == raw


def test_bytes_strip_rejects_int_chars(space):
    # Unlike the search family, strip does NOT accept an int -- chars must be a
    # bytes-like object (matching CPython bytes.strip).
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        with pytest.raises(TypeError):
            b.strip(0)


def test_bytes_search_accepts_int_byte_value(space):
    # bytes/bytearray find/index/count accept a single int byte value (unlike
    # startswith/replace); an out-of-range int is a ValueError.
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        b.find(0)  # no TypeError -- an int byte value is a valid needle
        b.count(255)
        with pytest.raises(ValueError):
            b.find(256)
        with pytest.raises(TypeError):
            b.startswith(0)  # startswith does NOT accept an int


@pytest.mark.parametrize("typ", [bytes, bytearray])
@pytest.mark.parametrize(
    "method,args",
    [
        ("find", (b"bc",)),
        ("rfind", (b"bc",)),
        ("index", (b"bc",)),
        ("rindex", (b"bc",)),
        ("count", (b"ab",)),
        ("removeprefix", (b"ab",)),
        ("removesuffix", (b"ab",)),
        ("strip", (b"ab",)),
        ("replace", (b"bc", b"X")),
        ("split", (b"c",)),
        ("rsplit", (b"c",)),
    ],
)
def test_bytes_method_solves_for_argument(typ, method, args):
    receiver = typ(b"abcab")
    target = getattr(receiver, method)(*args)

    def f(arg: bytes):
        """
        raises: ValueError
        post: _
        """
        return getattr(receiver, method)(arg, *args[1:]) != target

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("typ", [bytes, bytearray])
def test_bytes_join_solves_for_separator(typ):
    def f(sep: typ):
        """post: _ != b'a-+b-+c'"""
        return sep.join([b"a", b"b", b"c"])  # type: ignore

    check_states(f, POST_FAIL)


def test_bytes_method_rejects_receiver_of_other_type(space):
    arg = proxy_for_type(bytes, "arg")
    with ResumedTracing():
        with pytest.raises(TypeError):
            bytes.find(bytearray(b"ab"), arg)


def test_bytearray_remove_symbolic(space):
    # Regression: bytearray.remove(value) searches via index(int); the shared
    # search family must accept that int argument rather than raising TypeError.
    ba = proxy_for_type(bytearray, "ba")
    with ResumedTracing():
        space.add(len(ba) == 3)
        try:
            ba.remove(ba[0])
        except ValueError:
            pass  # acceptable if the value isn't present after the mutation


@pytest.mark.parametrize("typ", [bytes, bytearray])
def test_bytes_maketrans_on_symbolic(space, typ):
    receiver = proxy_for_type(typ, "receiver")
    src = proxy_for_type(bytes, "src")
    dst = proxy_for_type(bytes, "dst")
    with ResumedTracing():
        space.add(len(src) == len(dst))
        result = receiver.maketrans(src, dst)
    assert result == bytes.maketrans(realize(src), realize(dst))


def test_bytes_specific_length(space) -> None:
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        assert space.is_possible(len(b) == 5)


def test_bytes_out_of_range_byte(space) -> None:
    b = proxy_for_type(bytes, "b")
    with ResumedTracing():
        space.add(len(b) == 1)
        assert not space.is_possible(b[0] == 256)


def test_bytes_roundtrip_array_as_symbolic():
    with standalone_statespace as space:
        orig_bytes = proxy_for_type(bytes, "origbytes")
        as_array = bytearray(orig_bytes)
        new_bytes = bytes(as_array)
        assert space.is_possible(new_bytes == b"a")
        assert space.is_possible(new_bytes == b"b")


@pytest.mark.skipif(
    sys.version_info >= (3, 13),
    reason="Need to intercept UnicodeDecodeError.str in 3.13+",
)
@pytest.mark.demo
def test_bytes_decode_method():
    def f(b: bytes) -> str:
        """
        Does any 2-byte sequence represent the character "ε" in UTF-8?

        NOTE: The process of decoding involves a lot of branching;
        most problems will require minutes of processing or more.

        pre: len(b) == 2
        post: _ != "ε"
        raises: UnicodeDecodeError
        """
        return b.decode("utf8")

    check_states(f, POST_FAIL)


@pytest.mark.demo("red")
def test_bytes___str___method():
    def f(b: bytes):
        """
        Is the string form of any byte array equal to b''?

        NOTE: This conversion does not have symbolic support (yet). We are able to find
        the enpty string, but nearly any other bytes string cannot be found.

        post: _ != "b''"
        """
        return str(b)

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_bytearray___add___method():
    def f(a: bytes, count: int) -> bytearray:
        """
        Can some repetitions of a 3-character byte string produce "abcabc"?
        pre: len(a) == 3
        post: _ != b"abcabc"
        """
        ba = bytearray()
        for _ in range(count):
            ba += a
        return ba

    check_states(f, POST_FAIL)


def test_bytearray_mutation_rejects_out_of_range():
    with standalone_statespace:
        ba = proxy_for_type(bytearray, "ba")
        for out_of_range in (-1, 256, 300):
            with pytest.raises(ValueError):
                ba.append(out_of_range)
            with pytest.raises(ValueError):
                ba.insert(0, out_of_range)
            with pytest.raises(ValueError):
                ba.extend([out_of_range])


def test_bytearray_append_enforces_byte_range():
    # Regression: bytearray mutators used to store an out-of-range value silently
    # (see changelog), so CrossHair unsoundly believed a bytearray could hold a
    # byte outside 0..255.  Either the mutation raises, or the byte is in range.
    def f(x: int) -> bool:
        """post: _"""
        ba = bytearray()
        try:
            ba.append(x)
        except ValueError:
            return True
        return 0 <= ba[0] <= 255

    check_states(f, CONFIRMED)


def test_extend_concrete_bytearray():
    with standalone_statespace as space:
        b = bytearray(b"abc")
        xyz = proxy_for_type(bytearray, "xyz")
        b.extend(xyz)
        assert not space.is_possible(b[0] != ord("a"))
        assert space.is_possible(len(b) > 3)


def test_bytearray_slice():
    with standalone_statespace as space:
        xyz = proxy_for_type(bytearray, "xyz")
        space.add(xyz.__len__() == 3)
        assert type(xyz[1:]) is bytearray


def test_memoryview_compare():
    with standalone_statespace as space:
        mv1 = proxy_for_type(memoryview, "mv1")
        mv2 = proxy_for_type(memoryview, "mv2")
        len1, len2 = len(mv1), len(mv2)
        space.add(len1 == 0)
        space.add(len2 == 0)
        views_equal = mv1 == mv2
        with NoTracing():
            assert views_equal is True


def test_memoryview_cast():
    with standalone_statespace as space:
        val = proxy_for_type(int, "val")
        space.add(val == 254)
        mv = memoryview(bytearray([val]))
        assert mv.cast("b")[0] == -2


def test_memoryview_context_manager():
    with standalone_statespace as space:
        data = proxy_for_type(bytes, "data")
        space.add(data.__len__() == 1)
        with memoryview(data) as mv:
            assert mv[0] == data[0]


def test_memoryview_toreadonly():
    with standalone_statespace as space:
        mv = memoryview(proxy_for_type(bytearray, "mv"))
        space.add(mv.__len__() == 1)
        mv2 = mv.toreadonly()
        mv[0] = 12
        assert mv2[0] == 12
        assert mv2[0:1].readonly
        with pytest.raises(TypeError):
            mv2[0] = 24


def test_memoryview_properties():
    with standalone_statespace as space:
        symbolic_mv = proxy_for_type(memoryview, "symbolic_mv")
        space.add(symbolic_mv.__len__() == 1)
        concrete_mv = memoryview(b"a" if symbolic_mv.readonly else bytearray(b"a"))
        assert symbolic_mv.contiguous == concrete_mv.contiguous
        assert symbolic_mv.c_contiguous == concrete_mv.c_contiguous
        assert symbolic_mv.f_contiguous == concrete_mv.f_contiguous
        assert symbolic_mv.readonly == concrete_mv.readonly
        assert symbolic_mv.format == concrete_mv.format
        assert symbolic_mv.itemsize == concrete_mv.itemsize
        assert symbolic_mv.nbytes == concrete_mv.nbytes
        assert symbolic_mv.ndim == concrete_mv.ndim
        assert symbolic_mv.shape == concrete_mv.shape
        assert symbolic_mv.strides == concrete_mv.strides
        assert symbolic_mv.suboffsets == concrete_mv.suboffsets


def test_memoryview_readonly_write_raises():
    with standalone_statespace as space:
        mv = memoryview(proxy_for_type(bytes, "mv"))
        space.add(mv.__len__() == 1)
        assert mv.readonly
        with pytest.raises(TypeError):
            mv[0] = 12


def test_proxied_memoryview_can_be_readonly():
    def f(mv: memoryview) -> bool:
        """post: not _"""
        return mv.readonly

    check_states(f, POST_FAIL)


def test_proxied_memoryview_can_be_writable():
    def f(mv: memoryview) -> bool:
        """post: _"""
        return mv.readonly

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("value", [b"", b"ab"])
@pytest.mark.parametrize(
    "operation",
    [
        lambda b: b.replace(b"zz", b""),
        lambda b: b.replace(b"a", b"", 0),
        lambda b: b.removeprefix(b"zz"),
        lambda b: b.removesuffix(b"zz"),
        lambda b: b.removesuffix(b""),
        lambda b: b.partition(b"zz")[0],
        lambda b: b.rpartition(b"zz")[2],
    ],
    ids=[
        "replace",
        "replace_count_0",
        "removeprefix",
        "removesuffix",
        "removesuffix_empty",
        "partition",
        "rpartition",
    ],
)
def test_unchanged_result_is_copied_only_for_bytearray(space, operation, value):
    immutable = proxy_for_type(bytes, "immutable")
    mutable = proxy_for_type(bytearray, "mutable")
    with ResumedTracing():
        space.add(immutable == value)
        assert operation(immutable) is immutable
        space.add(mutable == value)
        result = operation(mutable)
        result.append(1)
        assert mutable == value
        mutable.append(2)
        assert result == value + b"\x01"


@pytest.mark.parametrize(
    "view_slice,assign_slice,value,expected",
    [
        (slice(None), slice(None, 2), b"XY", b"XYcdef"),
        (slice(None), slice(2, None), b"WXYZ", b"abWXYZ"),
        (slice(1, 4), slice(-2, -1), b"Z", b"abZdef"),
        (slice(1, 4), slice(-10, 1), b"Z", b"aZcdef"),
        (slice(1, 4), slice(0, 10), b"XYZ", b"aXYZef"),
        (slice(1, 4), slice(0, 10, 2), b"XY", b"aXcYef"),
        (slice(None), slice(None, None, -1), b"123456", b"654321"),
        (slice(1, 5), slice(None, None, -2), b"XY", b"abYdXf"),
        (slice(1, 4), slice(None, 0, -1), b"XY", b"abYXef"),
        (slice(None), slice(-10, -20, -1), b"", b"abcdef"),
    ],
)
def test_memoryview_slice_setitem(space, view_slice, assign_slice, value, expected):
    ba = proxy_for_type(bytearray, "ba")
    with ResumedTracing():
        space.add(ba == bytearray(b"abcdef"))
        mv = memoryview(ba)[view_slice]
        mv[assign_slice] = value
        assert ba == expected


def test_memoryview_slice_setitem_overlapping(space):
    ba = proxy_for_type(bytearray, "ba")
    with ResumedTracing():
        space.add(ba == bytearray(b"abcdef"))
        mv = memoryview(ba)
        mv[:3] = mv[1:4]
        assert ba == b"bcddef"


def test_memoryview_slice_setitem_length_mismatch_raises(space):
    ba = proxy_for_type(bytearray, "ba")
    with ResumedTracing():
        space.add(ba == bytearray(b"abcdef"))
        with pytest.raises(ValueError):
            memoryview(ba)[2:2][1:0][0:1] = b"X"
        with pytest.raises(ValueError):
            memoryview(ba)[1:4][0:10] = b"XYZW"
        assert ba == b"abcdef"


def test_memoryview_slice_setitem_symbolic():
    def f(b: bytearray) -> bool:
        """
        pre: len(b) == 4
        post: _
        """
        tail = bytes(b[2:])
        mv = memoryview(b)
        mv[:2] = b"XY"
        return b[:2] == b"XY" and b[2:] == tail

    check_states(f, CONFIRMED)
