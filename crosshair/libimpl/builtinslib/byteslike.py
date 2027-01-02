import codecs
import copy
import operator as ops
import sys
from array import array
from numbers import Integral
from sys import version_info
from typing import Any, Callable, Iterable, Optional, Sequence, Union

from crosshair import smt
from crosshair.core import (
    SymbolicFactory,
    deep_realize,
    realize,
    register_patch,
    register_type,
    smt_for_python_eq,
    with_realized_args,
    with_symbolic_self,
)
from crosshair.libimpl.builtinslib import (
    _ORD_OF_ZERO,
    SymbolicIntable,
    _Missing,
)
from crosshair.libimpl.builtinslib.mappings import _MISSING
from crosshair.libimpl.builtinslib.sequences import (
    ShellMutableSequence,
    ShellSequence,
    SliceView,
    SymbolicBoundedIntTuple,
    compose_slices,
)
from crosshair.libimpl.builtinslib.strings import AnySymbolicStr, LazyIntSymbolicStr
from crosshair.libimpl.builtinslib.text import (
    AbcString,
    _join,
    select_first,
)
from crosshair.tracers import NoTracing, ResumedTracing, is_tracing, tracing_iter
from crosshair.util import (
    CrossHairValue,
    assert_tracing,
    is_bytes_like,
    is_iterable,
    name_of_type,
)

if sys.version_info >= (3, 12):
    from collections.abc import Buffer
else:
    from collections.abc import ByteString as Buffer


def buffer_to_byte_seq(obj: object) -> Optional[Sequence[int]]:
    if isinstance(obj, (bytes, bytearray)):
        return list(obj)
    elif isinstance(obj, (array, memoryview)):
        if isinstance(obj, memoryview):
            if obj.ndim > 1 or obj.format != "B":
                return None
        else:
            if obj.typecode != "B":
                return None
        return list(obj)
    elif isinstance(obj, SymbolicBytes):
        return obj.inner
    elif isinstance(obj, SymbolicByteArray):
        return obj.inner
    elif isinstance(obj, SymbolicMemoryView):
        return obj._sliced
    elif isinstance(obj, Sequence):
        return obj
    return None


@assert_tracing(True)
def buffer_to_raw_bytes(
    obj: object, *, require_c_contiguous: bool = True
) -> Sequence[int]:
    with NoTracing():
        if type(obj) in (bytes, bytearray):
            return obj  # type: ignore[return-value]
        if isinstance(obj, (SymbolicBytes, SymbolicByteArray)):
            return obj.inner
        if isinstance(obj, SymbolicMemoryView) and (
            type(obj.obj) in (bytes, bytearray)
            or isinstance(obj.obj, (SymbolicBytes, SymbolicByteArray))
        ):
            return obj._sliced
        is_symbolic = isinstance(obj, CrossHairValue)
    if is_symbolic:
        if not isinstance(obj, (Buffer, array)):
            raise TypeError(
                f"a bytes-like object is required, not '{name_of_type(type(obj))}'"
            )
        with NoTracing():
            obj = realize(obj)
    with NoTracing():
        try:
            view = memoryview(obj)  # type: ignore[arg-type]
        except TypeError:
            view = None
    if view is None:
        raise TypeError(
            f"a bytes-like object is required, not '{name_of_type(type(obj))}'"
        )
    if require_c_contiguous and not view.c_contiguous:
        raise BufferError("memoryview: underlying buffer is not C-contiguous")
    with NoTracing():
        return view.cast("B") if view.c_contiguous else view.tobytes()


@assert_tracing(False)
def _comparable_byte_seq(byte_seq: Sequence[int]) -> Sequence[int]:
    """
    `byte_seq` as a sequence whose `==` compares contents with any other result
    of this function, whatever their container types.
    """
    if isinstance(byte_seq, ShellSequence):
        byte_seq = byte_seq.inner
    if isinstance(byte_seq, (list, CrossHairValue, SymbolicBoundedIntTuple)):
        return byte_seq
    return list(byte_seq)


_ALL_BYTES_TYPES = (bytes, bytearray, memoryview, array)
_ORD_OF_ZERO_PLUS_TEN = ord("0") + 10
_ORD_OF_LOWERCASE_A_MINUS_TEN = ord("a") - 10
_ORD_OF_LOWERCASE_A = ord("a")
_ORD_OF_LOWERCASE_F = ord("f")
_ORD_OF_UPPERCASE_A_MINUS_TEN = ord("A") - 10
_ORD_OF_UPPERCASE_A = ord("A")
_ORD_OF_UPPERCASE_F = ord("F")


def make_hex_digit(value: int) -> int:
    num = value % 16
    if num < 10:
        return _ORD_OF_ZERO + num
    else:
        return _ORD_OF_LOWERCASE_A_MINUS_TEN + num


def parse_hex_digit(char_ordinal: int) -> Optional[int]:
    if all([_ORD_OF_ZERO <= char_ordinal, char_ordinal < _ORD_OF_ZERO_PLUS_TEN]):
        return char_ordinal - _ORD_OF_ZERO
    if all([_ORD_OF_LOWERCASE_A <= char_ordinal, char_ordinal <= _ORD_OF_LOWERCASE_F]):
        return char_ordinal - _ORD_OF_LOWERCASE_A_MINUS_TEN
    if all([_ORD_OF_UPPERCASE_A <= char_ordinal, char_ordinal <= _ORD_OF_UPPERCASE_F]):
        return char_ordinal - _ORD_OF_UPPERCASE_A_MINUS_TEN
    return None


def _is_ascii_upper(byte: int) -> bool:
    return (0x41 <= byte) & (byte <= 0x5A)


def _is_ascii_lower(byte: int) -> bool:
    return (0x61 <= byte) & (byte <= 0x7A)


def _is_ascii_digit(byte: int) -> bool:
    return (0x30 <= byte) & (byte <= 0x39)


def is_ascii_space_ord(char_ord: int):
    return any(
        [
            # source: see PY_CTF_SPACE in Python/pyctype.c
            all(
                [
                    char_ord >= 0x09,  # (\t \n \v \f \r)
                    char_ord <= 0x0D,
                ]
            ),
            char_ord == 0x20,  # (space)
        ]
    )


class BytesLike(Buffer, AbcString, CrossHairValue):
    _ch_select_first = staticmethod(select_first)

    def __eq__(self, other) -> bool:
        if not isinstance(other, _ALL_BYTES_TYPES):
            return False
        with NoTracing():
            my_points = buffer_to_byte_seq(self)
            other_points = buffer_to_byte_seq(other)
            if other_points is not None:
                my_points = _comparable_byte_seq(my_points)
                other_points = _comparable_byte_seq(other_points)
        if other_points is None:
            if len(self) != len(other):
                return False
            return all([a == b for a, b in zip(self, other)])
        return my_points == other_points

    def _ch_operand_points(self, operand):
        # Hook for AbcString's shared algorithms: a bytes needle/separator must
        # be a bytes-like buffer (not a plain int sequence), and its elements
        # are already its byte values.
        with NoTracing():
            byte_seq = buffer_to_byte_seq(operand)
            if byte_seq is None or byte_seq is operand:
                raise TypeError
            return byte_seq

    def _ch_search_operand_points(self, operand):
        # find/index/rindex/count also accept a single int byte value.
        if isinstance(operand, Integral):
            if any((operand < 0, operand > 255)):
                raise ValueError("byte must be in range(0, 256)")
            return [operand]
        return self._ch_operand_points(operand)

    # ---- ASCII case / whitespace transforms ------------------------------
    # Unlike str (whose case mapping needs the full Unicode tables),
    # bytes/bytearray only case-map ASCII: A-Z (0x41-0x5A) <-> a-z (0x61-0x7A).  So these stay symbolic with plain byte arithmetic,
    # overriding AbcString's realizing ``self.data.<op>()`` versions and
    # building the result through the _ch_make hook (bytes -> bytes,
    # bytearray -> bytearray).
    def _ch_swap_ascii_case(self, byte, do_lower, do_upper):
        # Branch-free per byte (see AGENTS.md: avoid forking the state space).
        # An if/elif on the symbolic byte would fork on *every* character, so
        # instead fold the case shift into one SMT expression: ``&`` (not the
        # short-circuiting ``and``) keeps it a single symbolic bool, and
        # ``0x20 * <bool>`` turns it into the 0/+-0x20 delta with no branch.
        # (``do_lower``/``do_upper`` are concrete per-op flags, so branching on
        # them is a normal Python choice, not a state-space fork.)
        delta = 0
        if do_lower:
            delta = delta + 0x20 * _is_ascii_upper(byte)
        if do_upper:
            delta = delta - 0x20 * _is_ascii_lower(byte)
        return byte + delta

    def lower(self):
        return self._ch_make(
            [self._ch_swap_ascii_case(b, True, False) for b in self._ch_codepoints]
        )

    def upper(self):
        return self._ch_make(
            [self._ch_swap_ascii_case(b, False, True) for b in self._ch_codepoints]
        )

    def swapcase(self):
        return self._ch_make(
            [self._ch_swap_ascii_case(b, True, True) for b in self._ch_codepoints]
        )

    def capitalize(self):
        return self._ch_make(
            [
                self._ch_swap_ascii_case(b, idx > 0, idx == 0)
                for idx, b in enumerate(self._ch_codepoints)
            ]
        )

    def title(self):
        ret = []
        previous_is_cased = False
        for byte in self._ch_codepoints:
            is_upper = _is_ascii_upper(byte)
            is_lower = _is_ascii_lower(byte)
            delta = 0x20 * (is_upper & previous_is_cased) - 0x20 * (
                is_lower & (previous_is_cased ^ True)
            )
            ret.append(byte + delta)
            previous_is_cased = is_upper | is_lower
        return self._ch_make(ret)

    def _ch_all_bytes(self, predicate, if_empty=False):
        points = self._ch_codepoints
        if len(points) == 0:
            return if_empty
        return all([predicate(b) for b in points])

    def isalnum(self):
        return self._ch_all_bytes(
            lambda b: any([_is_ascii_upper(b), _is_ascii_lower(b), _is_ascii_digit(b)])
        )

    def isalpha(self):
        return self._ch_all_bytes(
            lambda b: any([_is_ascii_upper(b), _is_ascii_lower(b)])
        )

    def isascii(self):
        return self._ch_all_bytes(lambda b: b < 0x80, if_empty=True)

    def isdigit(self):
        return self._ch_all_bytes(_is_ascii_digit)

    def isspace(self):
        return self._ch_all_bytes(is_ascii_space_ord)

    def islower(self):
        points = self._ch_codepoints
        return any([_is_ascii_lower(b) for b in points]) & (
            any([_is_ascii_upper(b) for b in points]) ^ True
        )

    def isupper(self):
        points = self._ch_codepoints
        return any([_is_ascii_upper(b) for b in points]) & (
            any([_is_ascii_lower(b) for b in points]) ^ True
        )

    def istitle(self):
        cased = False
        previous_is_cased = False
        for byte in self._ch_codepoints:
            if _is_ascii_upper(byte):
                if previous_is_cased:
                    return False
                previous_is_cased = cased = True
            elif _is_ascii_lower(byte):
                if not previous_is_cased:
                    return False
                previous_is_cased = cased = True
            else:
                previous_is_cased = False
        return cased

    def _ch_is_space(self, point):
        return is_ascii_space_ord(point)

    def _ch_is_line_break(self, point):
        return any([point == 10, point == 13])

    def _ch_strip_targets(self, chars):
        # None means "ASCII whitespace"; otherwise chars must be a bytes-like
        # object (a plain int is rejected, matching CPython bytes.strip).
        return None if chars is None else self._ch_operand_points(chars)

    def _ch_is_stripped(self, byte, targets):
        if targets is None:
            return is_ascii_space_ord(byte)
        return any([byte == t for t in targets])

    def lstrip(self, chars=None):
        targets = self._ch_strip_targets(chars)
        for idx, byte in enumerate(self._ch_codepoints):
            if not self._ch_is_stripped(byte, targets):
                return self[idx:]
        return self[:0]

    def rstrip(self, chars=None):
        targets = self._ch_strip_targets(chars)
        if len(self) == 0:
            return self[:0]
        if self._ch_is_stripped(self[-1], targets):
            return self[:-1].rstrip(chars)
        return self._ch_make(self._ch_codepoints)

    def strip(self, chars=None):
        return self.lstrip(chars).rstrip(chars)

    def translate(self, table, delete=b""):
        # bytes/bytearray.translate drops every byte in ``delete`` then maps the
        # rest through a 256-byte table (None leaves them unchanged).  Realizes
        # like AbcString.translate (str): the table step is a 256-way index that
        # gains nothing from staying symbolic.  Overrides AbcString.translate,
        # whose table-only signature can't accept the (str-less) ``delete`` arg.
        with NoTracing():
            return realize(self).translate(realize(table), realize(delete))

    if version_info >= (3, 12):

        def __buffer__(self, flags: int):
            with NoTracing():
                return memoryview(realize(self))

    def _cmp_op(self, other, op) -> bool:
        # Surprisingly, none of (bytes, memoryview, array) are ordered-comparable with
        # the other types.
        # Even more surprisingly, bytearray is comparable with all types.
        other_type = type(other)
        if other_type == type(self) or other_type == bytearray:
            return op(tuple(self), tuple(other))
        else:
            raise TypeError

    def __lt__(self, other):
        return self._cmp_op(other, ops.lt)

    def __le__(self, other):
        return self._cmp_op(other, ops.le)

    def __gt__(self, other):
        return self._cmp_op(other, ops.gt)

    def __ge__(self, other):
        return self._cmp_op(other, ops.ge)

    def __bytes__(self) -> bytes:
        with NoTracing():
            return bytes(tracing_iter(self))

    def __radd__(self, left):
        with NoTracing():
            if isinstance(left, bytes):
                left = SymbolicBytes(left)
            elif isinstance(left, bytearray):
                left = SymbolicByteArray(left)
            else:
                return NotImplemented
            with ResumedTracing():
                return left.__add__(self)

    def __repr__(self):
        return repr(realize(self))

    def hex(self, sep=_MISSING, bytes_per_sep=1):
        if not isinstance(bytes_per_sep, Integral):
            raise TypeError
        if sep is _MISSING:
            return LazyIntSymbolicStr(
                [
                    make_hex_digit(byt // 16 if ishigh else byt)
                    for byt in self
                    for ishigh in (True, False)
                ]
            )
        if not isinstance(sep, str):
            raise TypeError
        if len(sep) != 1:
            raise ValueError("sep must be length 1.")
        if not sep.isascii():
            raise ValueError("sep must be ASCII")
        if bytes_per_sep >= 0:
            if bytes_per_sep == 0:
                sep = ""
                start_index = 0
                bytes_per_sep = 1
            else:
                start_index = len(self) % bytes_per_sep
        else:
            bytes_per_sep = -bytes_per_sep
            start_index = 0
        chars = []
        for idx, byt in enumerate(self, start=start_index):
            if idx != start_index and idx % bytes_per_sep == 0:
                chars.append(sep)
            low = make_hex_digit(byt)
            high = make_hex_digit(byt // 16)
            chars.append(chr(high))
            chars.append(chr(low))
        # TODO: optimize by creating a LazyIntSymbolicStr directly
        return "".join(chars)


def _bytes_data_prop(s):
    with NoTracing():
        return bytes(tracing_iter(s.inner))


def _bytearray_data_prop(s):
    with NoTracing():
        return bytearray(tracing_iter(s.inner))


class SymbolicBytes(BytesLike):
    def __init__(self, inner):
        with NoTracing():
            inner = buffer_to_byte_seq(inner)
        self.inner = inner

    @classmethod
    def _ch_create_from_literal(cls, val: object) -> Optional["SymbolicBytes"]:
        if isinstance(val, bytes):
            return SymbolicBytes(list(val))
        return None

    def __deepcopy__(self, memo):
        return self

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`.

        A bytes value is an int-tuple, so comparing it with a concrete value
        reduces to the inner tuple's element constraints (like SymbolicList)."""
        if type(other_value) not in (bytes, bytearray):
            return None
        return smt_for_python_eq(self.inner, other_value)

    # TODO: find all uses of str() in AbcString and check SymbolicBytes behavior for
    # those cases.

    data = property(_bytes_data_prop)

    @property
    def _ch_codepoints(self):
        return self.inner

    def _ch_make(self, codepoints):
        with NoTracing():
            return SymbolicBytes(codepoints)

    def join(self, itr):
        return _join(self, itr, self_type=bytes, item_type=Buffer)

    def __ch_realize__(self):
        return bytes(tracing_iter(self.inner))

    def __ch_pytype__(self):
        return bytes

    def __hash__(self):
        return deep_realize(self).__hash__()

    def __repr__(self):
        # TODO: implement this preserving symbolics. These are the cases:
        # [9]: "\t"
        # [10]: "\n"
        # [13]: "\r"
        # [32-91]: chr(i)
        # [92]: "\\"
        # [93-126]: chr(i)
        # [else]: ["\x00"-"\xff"]
        with NoTracing():
            return repr(self.__ch_realize__())

    def __len__(self):
        return self.inner.__len__()

    def __getitem__(self, i: Union[int, slice]):
        if isinstance(i, slice):
            retseq = self.inner.__getitem__(i)
            with NoTracing():
                return SymbolicBytes(retseq)
        else:
            return self.inner.__getitem__(i)

    def __iter__(self):
        return self.inner.__iter__()

    def __copy__(self):
        return self

    def __add__(self, other):
        with NoTracing():
            byte_seq = buffer_to_byte_seq(other)
            if byte_seq is other:
                # plain numeric sequences can't be added to byte-like objects
                raise TypeError
            if byte_seq is None:
                return self.__ch_realize__().__add__(realize(other))
        retseq = self.inner + byte_seq
        with NoTracing():
            return SymbolicBytes(self.inner + byte_seq)

    def decode(self, encoding="utf-8", errors="strict"):
        return codecs.decode(self, encoding, errors=errors)

    maketrans = bytes.maketrans  # type: ignore[assignment]

    @classmethod
    def fromhex(cls, hexstr):
        accumulated = []
        high = None
        if not isinstance(hexstr, str):
            if is_bytes_like(hexstr) and version_info >= (3, 14):
                hexstr = LazyIntSymbolicStr(tuple(hexstr))
            else:
                raise TypeError
        for idx, ch in enumerate(hexstr):
            if not ch.isascii():
                raise ValueError(
                    f"non-hexadecimal number found in fromhex() arg at position {idx}"
                )
            chnum = ord(ch)
            if high is None and is_ascii_space_ord(chnum):
                continue
            hexdigit = parse_hex_digit(chnum)
            if hexdigit is None:
                raise ValueError(
                    f"non-hexadecimal number found in fromhex() arg at position {idx}"
                )
            if high is None:
                high = hexdigit * 16
            else:
                accumulated.append(high + hexdigit)
                high = None
        if high is not None:
            raise ValueError(
                f"non-hexadecimal number found in fromhex() arg at position {len(hexstr)}"
            )
        return SymbolicBytes(accumulated)


def _out_of_byte_range(value) -> bool:
    # any() folds the two bounds into one symbolic expression, so a symbolic
    # value forks once here rather than once per `or` operand.
    return any((value < 0, value > 255))


def _as_byte_value(value):
    """Validate a value being stored into a bytearray, matching CPython: it must
    be an integer in range(0, 256).  Keeps the (possibly symbolic) integer so a
    symbolic value forks into its in-range and ValueError paths."""
    if not isinstance(value, Integral):
        raise TypeError("an integer is required")
    if _out_of_byte_range(value):
        raise ValueError("byte must be in range(0, 256)")
    return value


def _validated_byte_values(seq):
    """Values destined for a bytearray's storage.  A bytes-like source yields its
    byte sequence as-is (its elements are already constrained to 0..255, and a
    symbolic length stays symbolic); any other iterable is validated
    element-by-element."""
    with NoTracing():
        byte_seq = buffer_to_byte_seq(seq)
        if byte_seq is not None and byte_seq is not seq:
            return byte_seq
    values = list(seq)
    if any(not isinstance(x, Integral) for x in values):
        raise TypeError("an integer is required")
    # Nesting any() over the per-element checks collapses the whole sequence's
    # range test into a single path fork instead of one per element.
    if any([_out_of_byte_range(x) for x in values]):
        raise ValueError("byte must be in range(0, 256)")
    return values


def make_byte_string(creator: SymbolicFactory):
    return SymbolicBytes(SymbolicBoundedIntTuple([(0, 255)], creator.varname))


class SymbolicByteArray(BytesLike, ShellMutableSequence):  # type: ignore
    _index_error_message = "bytearray index out of range"
    _empty_pop_message = "pop from empty bytearray"

    def __init__(self, byte_seq):
        assert not is_tracing()
        byte_seq = buffer_to_byte_seq(byte_seq)
        if byte_seq is None:
            raise TypeError
        super().__init__(byte_seq)

    __hash__ = None  # type: ignore
    data = property(_bytearray_data_prop)

    @classmethod
    def _ch_create_from_literal(cls, val: object) -> Optional["SymbolicByteArray"]:
        if isinstance(val, bytearray):
            return SymbolicByteArray(list(val))
        return None

    @property
    def _ch_codepoints(self):
        return self.inner

    def _ch_make(self, codepoints):
        with NoTracing():
            return SymbolicByteArray(codepoints)

    def _ch_copy_if_mutable(self) -> "SymbolicByteArray":
        return self._ch_make(self._ch_codepoints)

    def join(self, itr):
        return _join(self, itr, self_type=bytearray, item_type=Buffer)

    def __ch_realize__(self):
        return bytearray(tracing_iter(self.inner))

    def __ch_pytype__(self):
        return bytearray

    def __len__(self):
        return self.inner.__len__()

    def __getitem__(self, key):
        return ShellMutableSequence.__getitem__(self, key)

    def _cmp_op(self, other, op) -> bool:
        if isinstance(other, _ALL_BYTES_TYPES):
            return op(tuple(self), tuple(other))
        else:
            raise TypeError

    def __add__(self, other):
        with NoTracing():
            byte_seq = buffer_to_byte_seq(other)
            if byte_seq is other:
                # plain numeric sequences can't be added to byte-like objects
                raise TypeError
            if byte_seq is None:
                raise TypeError
            with ResumedTracing():
                byte_seq = self.inner + byte_seq
            return SymbolicByteArray(byte_seq)

    def _spawn(self, items: Sequence) -> ShellMutableSequence:
        with NoTracing():
            return SymbolicByteArray(items)

    def __mul__(self, count):
        return self._ch_make(self.data * count)

    def __rmul__(self, count):
        return self._ch_make(self.data * count)

    def append(self, item):
        ShellMutableSequence.append(self, _as_byte_value(item))

    def extend(self, other):
        ShellMutableSequence.extend(self, _validated_byte_values(other))

    def insert(self, index, item):
        ShellMutableSequence.insert(self, index, _as_byte_value(item))

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            if is_iterable(value):  # else let super() raise the iterable TypeError
                value = _validated_byte_values(value)
        else:
            value = _as_byte_value(value)
        ShellMutableSequence.__setitem__(self, key, value)

    def decode(self, encoding="utf-8", errors="strict"):
        return codecs.decode(self, encoding, errors=errors)

    def take_bytes(self, n=None, /):
        size = len(self.inner)
        if n is None:
            n = size
        else:
            try:
                n = ops.index(n)
            except TypeError:
                raise TypeError("n must be an integer or None")
            if n < 0:
                n += size
            if n < 0 or n > size:
                raise IndexError(f"can't take {n} bytes outside size {size}")
        taken = self.inner[:n]
        del self[:n]
        with NoTracing():
            return SymbolicBytes(taken)

    maketrans = bytearray.maketrans  # type: ignore[assignment]

    @classmethod
    def fromhex(cls, hexstr):
        return bytearray(bytes.fromhex(hexstr))


class SymbolicMemoryView(BytesLike):
    format = "B"  # type: ignore
    itemsize = 1
    ndim = 1
    strides = (1,)
    suboffsets = ()
    c_contiguous = True
    f_contiguous = True
    contiguous = True

    def __init__(self, obj):
        assert not is_tracing()
        if not isinstance(obj, (_ALL_BYTES_TYPES, BytesLike)):
            raise TypeError
        with ResumedTracing():
            objlen = len(obj)
            self.readonly = isinstance(obj, bytes)
        self.obj = obj
        self.nbytes = objlen
        self.shape = (objlen,)
        self._sliced = SliceView(obj, 0, objlen)

    def __ch_realize__(self):
        sliced = self._sliced
        obj, start, stop = self.obj, sliced.start, sliced.stop
        self.obj = obj
        ret = memoryview(realize(obj))[realize(start) : realize(stop)]
        return ret.toreadonly() if self.readonly else ret

    def __ch_deep_realize__(self, memo):
        sliced = self._sliced
        obj, start, stop = self.obj, sliced.start, sliced.stop
        self.obj = obj
        ret = memoryview(deep_realize(obj, memo))[realize(start) : realize(stop)]
        return ret.toreadonly() if self.readonly else ret

    def __ch_pytype__(self):
        return memoryview

    def _cmp_op(self, other, op) -> bool:
        # memoryview is the only bytes-like type that isn't ordered-comparable with
        # instances of its own type. But it is comparable with bytearrays!
        if isinstance(other, bytearray):
            return op(tuple(self), tuple(other))
        else:
            raise TypeError

    def __hash__(self):
        return hash(self.tobytes())

    def __setitem__(self, key, value):
        if self.readonly:
            raise TypeError
        obj, sliced = self.obj, self._sliced
        if isinstance(key, slice):
            key = compose_slices(sliced.start, len(sliced), key)
            if isinstance(value, memoryview):
                value = bytes(value)  # copy; it may overlap this view
            if len(value) != len(obj[key]):
                raise ValueError
            obj[key] = value
        elif key < 0:
            suffixlen = len(obj) - sliced.stop
            obj[key - suffixlen] = value
        else:
            obj[key + sliced.start] = value

    def __getitem__(self, key):
        if isinstance(key, slice):
            newslice = self._sliced[key]
            with NoTracing():
                if isinstance(newslice, SliceView):
                    ret = SymbolicMemoryView(self.obj)
                    ret._sliced = newslice
                    ret.readonly = self.readonly
                    return ret
            # Give up when there's a step in the slice:
            return realize(self).__getitem__(key)
        else:
            return self._sliced[key]

    def __add__(self, other):
        # Bytes and bytearrays can add a memoryview, but memoryview can't add anything.
        # Yeah, it's asymetric. Shrug!
        raise TypeError

    def __len__(self) -> int:
        return self._sliced.__len__()

    def __iter__(self):
        return self._sliced.__iter__()

    def tobytes(self):
        with NoTracing():
            return SymbolicBytes(self._sliced)

    def tolist(self):
        return list(self._sliced)

    def toreadonly(self):
        with NoTracing():
            cpy = copy.copy(self)
            cpy.readonly = True
            return cpy

    def release(self):
        # This is going to be difficult to implement faithfully.
        # The mechanism by which objects track "exports" all happens at the C level.
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.release()

    def cast(self, *a):
        return realize(self).cast(*map(realize, a))


def make_memoryview(creator: SymbolicFactory) -> SymbolicMemoryView:
    if creator.space.smt_fork(desc=f"{creator.varname}_readonly"):
        return SymbolicMemoryView(creator(bytes))
    return SymbolicMemoryView(creator(bytearray))


def _bytearray(*a, **kw):
    if len(a) > 1 or kw:
        a = (bytes(*a, **kw),)
    with NoTracing():
        if len(a) == 0:
            return SymbolicByteArray([])
        (source,) = a
        byte_seq = buffer_to_byte_seq(source)
        if byte_seq is not None:
            # We make all bytearrays symbolic when possible.
            # (concrete bytearrays are impossible to mutate symbolically)
            return SymbolicByteArray(byte_seq)
    return bytearray(realize(source))


def _bytes(*a, **kw):
    if len(a) != 1 or kw:
        with NoTracing():
            symbolic_text = a and isinstance(a[0], AnySymbolicStr)
        if symbolic_text:
            return a[0].encode(*a[1:], **kw)
        return bytes(*map(realize, a), **deep_realize(kw))
    with NoTracing():
        (source,) = a
        if isinstance(source, SymbolicByteArray):
            return SymbolicBytes(source.inner)
        elif isinstance(source, SymbolicBytes):
            return SymbolicBytes(source.inner)
        if is_iterable(source):
            source = list(tracing_iter(source))
            if any(isinstance(i, SymbolicIntable) for i in source):
                return SymbolicBytes(source)
        return bytes(source)


def _memoryview(source):
    with NoTracing():
        if isinstance(source, CrossHairValue):
            return SymbolicMemoryView(source)
    return memoryview(source)


def _int_from_bytes(
    b: bytes, byteorder: Union[str, _Missing] = _MISSING, *, signed=False
) -> int:
    if byteorder is _MISSING:
        # byteorder defaults to "big" as of 3.11
        if version_info >= (3, 11):
            byteorder = "big"
        else:
            raise TypeError
    if not isinstance(byteorder, str):
        raise TypeError
    if byteorder == "big":
        little = False
    elif byteorder == "little":
        little = True
    else:
        raise ValueError
    b = _validated_byte_values(b)
    byteitr: Iterable[int] = reversed(b) if little else b
    val = 0
    n = realize(len(b))
    for byt in byteitr:
        val = (val * 256) + byt
    if signed and n:
        modulus = 256**n
        if val >= modulus // 2:
            val -= modulus
    return val


def _make_percent_format(typ: type) -> Callable:
    """Make a ``typ.__mod__`` patch that realizes the formatting arguments."""

    def percent_format(self, other):
        if not isinstance(self, typ):
            raise TypeError(
                f"descriptor '__mod__' requires a '{typ.__name__}' object but "
                f"received a '{name_of_type(type(self))}'"
            )
        return self.__mod__(deep_realize(other))

    return percent_format


def _bytes_join(self, itr) -> bytes:
    return _join(self, itr, self_type=bytes, item_type=Buffer)


def _bytearray_join(self, itr) -> bytearray:
    return _join(self, itr, self_type=bytearray, item_type=Buffer)


def make_registrations() -> None:
    register_type(bytes, make_byte_string)
    register_type(bytearray, lambda p: SymbolicByteArray(p(bytes)))
    register_type(memoryview, make_memoryview)

    register_patch(bytearray, _bytearray)
    register_patch(bytes, _bytes)
    register_patch(memoryview, _memoryview)
    register_patch(bytes.__mod__, _make_percent_format(bytes))
    register_patch(bytearray.__mod__, _make_percent_format(bytearray))
    register_patch(int.from_bytes, _int_from_bytes)

    # Patches on bytes and bytearray
    # A receiver may only be lifted into a symbolic method that never delegates
    # to the concrete implementation; delegating would re-enter this patch.
    bytes_names_to_lift = [
        "capitalize",
        "center",
        "count",
        "endswith",
        "expandtabs",
        "find",
        "index",
        "isalnum",
        "isalpha",
        "isascii",
        "isdigit",
        "islower",
        "isspace",
        "istitle",
        "isupper",
        "ljust",
        "lower",
        "lstrip",
        "partition",
        "removeprefix",
        "removesuffix",
        "replace",
        "rfind",
        "rindex",
        "rjust",
        "rpartition",
        "rsplit",
        "rstrip",
        "split",
        "splitlines",
        "startswith",
        "strip",
        "swapcase",
        "title",
        "translate",
        "upper",
        "zfill",
    ]
    for typ, symbolic_cls in ((bytes, SymbolicBytes), (bytearray, SymbolicByteArray)):
        for name in bytes_names_to_lift:
            orig_impl = getattr(typ, name)
            register_patch(orig_impl, with_symbolic_self(symbolic_cls, orig_impl))
    register_patch(bytes.join, _bytes_join)
    register_patch(bytes.fromhex, SymbolicBytes.fromhex)
    register_patch(bytes.maketrans, with_realized_args(bytes.maketrans, deep=True))

    # Patches on bytearrays
    register_patch(bytearray.join, _bytearray_join)
    register_patch(bytearray.fromhex, SymbolicByteArray.fromhex)
    register_patch(
        bytearray.maketrans, with_realized_args(bytearray.maketrans, deep=True)
    )
