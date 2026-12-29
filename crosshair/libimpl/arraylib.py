import numbers
import sys
from array import array
from typing import Any, BinaryIO, Dict, Iterable, List, Optional, Sequence, Tuple

from crosshair import SymbolicFactory, realize, register_patch, smt
from crosshair.core import register_type
from crosshair.libimpl.builtinslib import SymbolicBool, SymbolicInt
from crosshair.libimpl.builtinslib.byteslike import BytesLike
from crosshair.libimpl.builtinslib.sequences import (
    ShellMutableSequence,
    SymbolicArrayBasedUniformTuple,
    check_idx,
)
from crosshair.statespace import StateSpace
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import CrossHairValue, assert_tracing, name_of_type


def _int_bounds(typecode: str) -> Tuple[int, int]:
    """Return the (inclusive min, exclusive max) values for an integer typecode."""
    bits = array(typecode).itemsize * 8
    if typecode.isupper():
        return (0, 1 << bits)
    return (-(1 << (bits - 1)), 1 << (bits - 1))


# Order is significant - we choose earlier codes more readily.
INT_TYPE_BOUNDS: Dict[str, Tuple[int, int]] = {
    code: _int_bounds(code) for code in "LBlbQqIiHh"
}

INT_TYPE_SIZE = {c: array(c).itemsize for c in INT_TYPE_BOUNDS.keys()}


def pick_code(space: StateSpace) -> Tuple[str, int, int]:
    last_idx = len(INT_TYPE_BOUNDS) - 1
    for idx, (code, rng) in enumerate(INT_TYPE_BOUNDS.items()):
        if idx < last_idx:
            if space.smt_fork(desc=f"not_{code}_array"):
                continue
        return (code, *rng)
    assert False, "Not Reachable"


def make_array(creator: SymbolicFactory) -> object:
    space = creator.space
    code, minval, maxval = pick_code(space)
    nums = SymbolicArrayBasedUniformTuple(creator.varname, Tuple[int, ...])
    smt_array = nums._arr()
    qvar = smt.const("arrvar" + space.uniq(), smt.int_sort)
    item = smt.select(smt_array, qvar)
    space.add(smt.forall([qvar], smt.le(smt.int_val(minval), item)))
    space.add(smt.forall([qvar], smt.lt(item, smt.int_val(maxval))))
    return SymbolicArray(code, nums)


@assert_tracing(True)
def _as_array_item(value: Any, minval: int, maxval: int) -> int:
    """Convert to the int that an integer array stores, keeping symbolics symbolic."""
    with NoTracing():
        if isinstance(value, SymbolicBool):
            value = value.__int__()
        elif type(value) is not int and not isinstance(value, SymbolicInt):
            index_method = getattr(type(value), "__index__", None)
            with ResumedTracing():
                if index_method is None:
                    raise TypeError(
                        f"'{name_of_type(type(value))}' object cannot be"
                        " interpreted as an integer"
                    )
                value = index_method(value)
    if not (minval <= value < maxval):
        raise OverflowError
    return value


@assert_tracing(True)
def _as_byte_buffer(value: Any) -> Any:
    """Return a bytes-like equivalent of any buffer with single-byte items."""
    with NoTracing():
        if isinstance(value, (bytes, bytearray, BytesLike)):
            return value
        value = realize(value)
    try:
        view = memoryview(value)
    except TypeError:
        raise TypeError(
            f"a bytes-like object is required, not '{name_of_type(type(value))}'"
        ) from None
    if view.itemsize != 1:
        raise TypeError("a bytes-like object is required")
    if not view.c_contiguous:
        raise BufferError("memoryview: underlying buffer is not C-contiguous")
    return view.cast("B")


def _array(typecode: str, initializer: Iterable = (), /) -> Any:
    typecode = realize(typecode)
    if typecode not in INT_TYPE_BOUNDS:
        return array(typecode, realize(initializer))
    unusable_kind = None
    if isinstance(initializer, str):
        unusable_kind = "str"
    elif isinstance(initializer, array) and initializer.typecode in ("u", "w"):
        unusable_kind = "unicode array"
    if unusable_kind is not None:
        raise TypeError(
            f"cannot use a {unusable_kind} to initialize an array"
            f" with typecode '{typecode}'"
        )
    ret = SymbolicArray(typecode)
    if isinstance(initializer, (bytes, bytearray)):
        ret.frombytes(initializer)
    else:
        ret.extend(iter(initializer))
    return ret


class _AbsentAttribute:
    """Hide an attribute that a superclass provides."""

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, instance: object, owner: Optional[type] = None) -> Any:
        raise AttributeError(f"'array.array' object has no attribute '{self._name}'")


class SymbolicArray(
    ShellMutableSequence,
    CrossHairValue,
):
    _index_error_message = "array index out of range"
    _empty_pop_message = "pop from empty array"

    def __init__(self, typecode: str, items: Sequence = ()):
        # All arguments are presumed valid here
        self.typecode = typecode
        self.itemsize = INT_TYPE_SIZE[typecode]
        self._snapshots: List[array] = []
        super().__init__(items)

    def _realized_inner(self) -> array:
        with NoTracing():
            realized = self.__ch_realize__()
            self.inner = realized
            return realized

    def _as_item(self, value: Any) -> int:
        return _as_array_item(value, *INT_TYPE_BOUNDS[self.typecode])

    __hash__ = None  # type: ignore

    def __ch_realize__(self):
        return array(self.typecode, self.inner)

    def __ch_pytype__(self):
        return array

    def __repr__(self):
        return repr(realize(self))

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        if getattr(other_value, "typecode", None) != self.typecode:
            return None
        return super()._smt_for_python_eq(other_value)

    def __add__(self, other):
        if not isinstance(other, array):
            raise TypeError(
                f'can only append array (not "{name_of_type(type(other))}") to array'
            )
        if self.typecode != other.typecode:
            raise TypeError("bad argument type for built-in operation")
        return super().__add__(other)

    def __radd__(self, other):
        if isinstance(other, array) and self.typecode != other.typecode:
            raise TypeError("bad argument type for built-in operation")
        return super().__radd__(other)

    def __iadd__(self, other):
        if not isinstance(other, array):
            raise TypeError(
                f'can only extend array with array (not "{name_of_type(type(other))}")'
            )
        self.extend(other)
        return self

    def __setitem__(self, k, v):
        if isinstance(k, slice):
            if not isinstance(v, array):
                raise TypeError(
                    f'can only assign array (not "{name_of_type(type(v))}")'
                    " to array slice"
                )
            if self.typecode != v.typecode:
                raise TypeError("bad argument type for built-in operation")
        elif isinstance(k, numbers.Integral):
            k = check_idx(k, len(self))
            v = self._as_item(v)
        super().__setitem__(k, v)

    def _spawn(self, items: Sequence) -> ShellMutableSequence:
        return SymbolicArray(self.typecode, items)

    def append(self, value) -> None:
        super().append(self._as_item(value))

    def buffer_info(self) -> Tuple[int, int]:
        return self._realized_inner().buffer_info()

    def byteswap(self) -> None:
        self._realized_inner().byteswap()

    if sys.version_info < (3, 13):
        clear = _AbsentAttribute()  # type: ignore[assignment]

    copy = _AbsentAttribute()  # type: ignore[assignment]

    # count() handled by superclass

    def extend(self, nums: Iterable) -> None:
        if isinstance(nums, array) and nums.typecode != self.typecode:
            raise TypeError("can only extend with array of same kind")
        checked: List[int] = []
        try:
            checked.extend(map(self._as_item, nums))
        finally:
            super().extend(checked)

    def frombytes(self, b: Any) -> None:
        b = _as_byte_buffer(b)
        itemsize = self.itemsize
        if len(b) % itemsize != 0:
            raise ValueError("bytes length not a multiple of item size")
        signed = INT_TYPE_BOUNDS[self.typecode][0] < 0
        super().extend(
            [
                int.from_bytes(b[i : i + itemsize], sys.byteorder, signed=signed)
                for i in range(0, len(b), itemsize)
            ]
        )

    def fromfile(self, fd: BinaryIO, num_bytes: int) -> None:
        self._realized_inner().fromfile(fd, num_bytes)

    def fromlist(self, nums: List) -> None:
        if not isinstance(nums, list):
            raise TypeError("arg must be list")
        super().extend(list(map(self._as_item, nums)))

    def fromunicode(self, s: str) -> None:
        self._realized_inner().fromunicode(s)

    # index() handled by superclass

    def insert(self, index: int, value: int) -> None:
        super().insert(index, self._as_item(value))

    # pop() handled by superclass
    # remove() handled by superclass
    # reverse() handled by superclass

    sort = _AbsentAttribute()  # type: ignore[assignment]

    def tobytes(self) -> bytes:
        return self._realized_inner().tobytes()

    def tofile(self, fh: BinaryIO) -> None:
        self._realized_inner().tofile(fh)

    def tolist(self) -> List:
        return list(self.inner)

    def tounicode(self) -> str:
        return self._realized_inner().tounicode()

    # TODO: test repr


def make_registrations():
    register_type(array, make_array)
    register_patch(array, _array)
