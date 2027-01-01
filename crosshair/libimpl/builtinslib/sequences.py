import collections
import itertools
import operator as ops
import sys
from numbers import Integral
from typing import (
    TYPE_CHECKING,
    Any,
    Iterable,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

from crosshair import smt
from crosshair.core import (
    SymbolicFactory,
    normalize_pytype,
    proxy_for_type,
    python_type,
    realize,
    register_patch,
    register_type,
    smt_for_python_eq,
    with_checked_self,
    with_symbolic_self,
)
from crosshair.libimpl.builtinslib import (
    _SMT_INT_ZERO,
    AtomicSymbolicValue,
    ModelingDirector,
    SymbolicBool,
    SymbolicBoundedInt,
    SymbolicInt,
    SymbolicIntable,
    SymbolicValue,
    _Missing,
    force_to_smt_sort,
    make_concrete_or_symbolic,
    origin_of,
    smt_eq_agrees_with_python_eq,
    smt_to_ch_value,
    symbolic_python_eq,
)
from crosshair.libimpl.builtinslib.mappings import _MISSING
from crosshair.libimpl.builtinslib.text import AbcString
from crosshair.statespace import HeapRef, context_statespace
from crosshair.tracers import NoTracing, ResumedTracing, is_tracing, tracing_iter
from crosshair.util import (
    CrossHairInternal,
    CrossHairValue,
    EmulatesTypeAttributes,
    assert_tracing,
    fully_qualified_name,
    is_hashable,
    is_iterable,
    name_of_type,
    type_arg_of,
)

_LIST_INDEX_START_DEFAULT = 0
_LIST_INDEX_STOP_DEFAULT = 9223372036854775807


def as_index(value: object, not_indexable_message: Optional[str] = None) -> int:
    with NoTracing():
        if isinstance(value, (int, SymbolicIntable)):
            return value  # type: ignore
        index_method = getattr(type(value), "__index__", None)
        if index_method is None and not_indexable_message is None:
            rejected = name_of_type(python_type(value))
            not_indexable_message = (
                f"'{rejected}' object cannot be interpreted as an integer"
            )
    if index_method is None:
        raise TypeError(not_indexable_message)
    with ResumedTracing():
        indexed = index_method(value)
    with NoTracing():
        if isinstance(indexed, (int, SymbolicIntable)):
            return indexed  # type: ignore
        returned_type = python_type(indexed)
        if sys.version_info >= (3, 15):
            message = (
                f"{fully_qualified_name(python_type(value))}.__index__() must return"
                f" an int, not {fully_qualified_name(returned_type)}"
            )
        else:
            message = f"__index__ returned non-int (type {name_of_type(returned_type)})"
    raise TypeError(message)


@assert_tracing(True)
def sequence_index(seq: Sequence, value: object, start: object, stop: object) -> int:
    """Implement ``list.index`` for any sequence, without realizing the bounds."""
    message = "slice indices must be integers or have an __index__ method"
    start, stop = as_index(start, message), as_index(stop, message)
    mylen = len(seq)
    if start < 0:
        start = max(start + mylen, 0)
    if stop is _LIST_INDEX_STOP_DEFAULT:
        stop = mylen
    else:
        if stop < 0:
            stop += mylen
        stop = min(stop, mylen)
    for idx in range(start, stop):
        if seq[idx] == value:
            return idx
    raise ValueError


def normalize_idx(idx: Any, container_len: int) -> int:
    if (idx is not None) and (not hasattr(idx, "__index__")):
        raise TypeError("indices must be integers or slices")
    if idx < 0:
        return idx + container_len
    return idx


def check_idx(idx: Any, container_len: int) -> int:
    if not hasattr(idx, "__index__"):
        raise TypeError("indices must be integers or slices, not str")
    normalized_idx = normalize_idx(idx, container_len)
    if 0 <= normalized_idx < container_len:
        return normalized_idx
    raise IndexError


def clamp_slice(s: slice, container_len: int) -> slice:
    if s.step < 0:
        if s.start < 0 or s.stop >= container_len - 1:
            return slice(0, 0, s.step)

        def clamper(i):
            if i < 0:
                return None
            if i >= container_len:
                return container_len - 1
            return i

    else:

        def clamper(i):
            if i < 0:
                return 0
            if i > container_len:
                return container_len
            return i

    return slice(clamper(s.start), clamper(s.stop), s.step)


def offset_slice(s: slice, offset: int) -> slice:
    return slice(s.start + offset, s.stop + offset, s.step)


def compose_slices(prelen: int, postlen: int, s: slice):
    """Transform a slice to apply to a larger sequence."""
    start, stop = s.start, s.stop
    if start >= 0:
        start += prelen
    else:
        start -= prelen
    if stop >= 0:
        stop += prelen
    else:
        stop -= postlen
    return slice(start, stop, s.step)


def cut_slice(start: int, stop: int, step: int, cut: int) -> Tuple[slice, slice]:
    backwards = step < 0
    if backwards:
        start, stop, step, cut = -start, -stop, -step, -cut
    # Modulous with negatives is super hard to reason about, shift everything >= 0:
    delta = -min(start, stop, cut)
    start, stop, cut = start + delta, stop + delta, cut + delta
    if cut < start:
        lstart, lstop = cut, cut
        rstart, rstop = start, stop
    elif cut > stop:
        lstart, lstop = start, stop
        rstart, rstop = cut, cut
    else:
        mid = min(cut, stop)
        lstart, lstop = start, mid
        empties_at_tail = mid % step
        if empties_at_tail > 0:
            mid += step - empties_at_tail
        rstart = mid
        rstop = stop
    lstart, lstop = lstart - delta, lstop - delta
    rstart, rstop = rstart - delta, rstop - delta
    if backwards:
        lstart, lstop = -lstart, -lstop
        rstart, rstop = -rstart, -rstop
        step = -step
    return (slice(lstart, lstop, step), slice(rstart, rstop, step))


def indices(s: slice, container_len: int) -> Tuple[int, int, int]:
    """
    (Mostly) mimic ``slice.indices``.

    This is a pure Python version of ``slice.indices()`` that doesn't force integers
    into existence.
    Note that, unlike `slice.indices`, this function does not "clamp" the index to the
    range [0, container_len).
    """
    start, stop, step = s.start, s.stop, s.step
    if (step is not None) and (not hasattr(step, "__index__")):
        raise TypeError(
            "slice indices must be integers or None or have an __index__ method"
        )
    if step is None:
        step = 1
    elif step <= 0:
        # fallback to python implementation (this will realize values)
        return s.indices(container_len)
    return (
        0 if start is None else normalize_idx(start, container_len),
        container_len if stop is None else normalize_idx(stop, container_len),
        step,
    )


def sequences_equal(a: Sequence, b: Sequence) -> bool:
    """
    Compare two sequences by their contents, disregarding their container types.

    (``[1]`` and ``array("h", [1])`` are equal here, but unequal under ``==``.)
    """
    with NoTracing():
        if isinstance(a, ShellSequence):
            a = a.inner
        if isinstance(b, ShellSequence):
            b = b.inner
        if not isinstance(a, CrossHairValue) and isinstance(b, CrossHairValue):
            # A symbolic operand can compare many items at once; keep it on the left.
            a, b = b, a
        compare_itemwise = not isinstance(a, CrossHairValue) and type(a) is not type(b)
    if compare_itemwise:
        return a.__len__() == b.__len__() and all([x == y for x, y in zip(a, b)])
    return a == b


class SeqBase(CrossHairValue):
    def __hash__(self):
        # TODO: test
        return hash(tuple(self))

    def __eq__(self, other):
        if self is other:
            return True
        if not is_iterable(other):
            return False
        if len(self) != len(other):
            return False
        for myval, otherval in zip(self, other):
            if myval is otherval:
                continue
            if myval != otherval:
                return False
        return True

    # NOTE: We define each of the ordering operators explicitly rather than
    # relying on functools.total_ordering. total_ordering's generated methods
    # invoke `type(self).__lt__(...)`, but under CrossHair tracing `type(self)`
    # is patched to return the python type being modeled (e.g. `list`/`tuple`),
    # so the generated comparisons would dispatch to `list.__lt__` and fail.
    def _lexicographic_compare(self, other, on_first_diff, on_prefix):
        # `on_first_diff` decides the result from the first differing element;
        # `on_prefix` decides it from the lengths when one is a prefix of the
        # other (or they're equal).
        for v1, v2 in zip(self, other):
            if v1 == v2:
                continue
            return on_first_diff(v1, v2)
        return on_prefix(len(self), len(other))

    def __lt__(self, other):
        # NOTE: subclasses will need further type restrictions.
        # For example, `[1,2] <= (1,2)` raises a TypeError.
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.lt, ops.lt)

    def __le__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.lt, ops.le)

    def __gt__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.gt, ops.gt)

    def __ge__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.gt, ops.ge)

    def __bool__(self):
        return bool(self.__len__() > 0)

    def __add__(self, other):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(self, other)
        raise TypeError(f"unsupported operand type(s) for +")

    def __radd__(self, other):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(other, self)
        raise TypeError(f"unsupported operand type(s) for +")

    def __mul__(self, other):
        if not isinstance(other, int):
            raise TypeError("can't multiply by non-int xx")
        if other <= 0:
            # A trick to get an empty thing of the same type!:
            return self[0:0]
        ret = self
        for idx in range(1, other):
            ret = self.__add__(ret)
        return ret

    def __rmul__(self, other):
        return self.__mul__(other)


class SequenceConcatenation(collections.abc.Sequence, SeqBase):
    def __init__(self, first: Sequence, second: Sequence):
        self._first = first
        self._second = second
        self._len: Optional[int] = None

    def __ch_pytype__(self):
        return tuple

    def __getitem__(self, i: Union[int, slice]):
        """Get the item from the concatenation."""
        first, second = self._first, self._second
        firstlen, secondlen = len(first), len(second)
        totallen = firstlen + secondlen
        if isinstance(i, int):
            i = check_idx(i, totallen)
            return first[i] if i < firstlen else second[i - firstlen]
        else:
            if i.step is None or i.step > 0:
                # This block is functionally redundant with the more general
                # logic afterwards. It exists for additional efficency when
                # we can easily slice using one side or the other.
                if i.stop is not None and 0 <= i.stop <= firstlen:
                    if i.start is None or i.start >= 0:
                        return first.__getitem__(i)
                    if i.start < -secondlen:
                        return first.__getitem__(
                            slice(i.start + secondlen, i.stop, i.step)
                        )
                if i.start is not None and i.start >= firstlen:
                    return second.__getitem__(
                        slice(
                            i.start - firstlen,
                            (
                                i.stop
                                if i.stop is None or i.stop < 0
                                else i.stop - firstlen
                            ),
                            i.step,
                        )
                    )
            start, stop, step = i.indices(totallen)
            cutpoint = firstlen if step > 0 else firstlen - 1
            slice1, slice2 = cut_slice(start, stop, step, cutpoint)
            if step > 0:
                slice1 = clamp_slice(slice1, firstlen)
                slice2 = clamp_slice(offset_slice(slice2, -firstlen), secondlen)
                return concatenate_sequences(first[slice1], second[slice2])
            else:
                slice1 = clamp_slice(offset_slice(slice1, -firstlen), secondlen)
                slice2 = clamp_slice(slice2, firstlen)
                return concatenate_sequences(second[slice1], first[slice2])

    def __eq__(self, other):
        with NoTracing():
            if not hasattr(other, "__len__"):
                return False
            first, second = self._first, self._second
        if self.__len__() != other.__len__():
            return False
        firstlen = first.__len__()
        return sequences_equal(first, other[:firstlen]) and sequences_equal(
            second, other[firstlen:]
        )

    def __contains__(self, item):
        return self._first.__contains__(item) or self._second.__contains__(item)

    def __iter__(self):
        return itertools.chain(self._first, self._second)

    def __len__(self):
        if self._len is None:
            self._len = len(self._first) + len(self._second)
        return self._len


class SliceView(collections.abc.Sequence, SeqBase):
    def __init__(self, seq: Sequence, start: int, stop: int):
        self.seq = seq
        self.start = start
        self.stop = stop

    def __ch_pytype__(self):
        return tuple

    @staticmethod
    def slice(seq: Sequence, start: int, stop: int) -> Sequence:
        seqlen = seq.__len__()
        left_at_end = start <= 0
        right_at_end = stop >= seqlen
        if left_at_end:
            if right_at_end:
                return seq
            start = 0
        if right_at_end:
            stop = seqlen
        if stop <= start:
            stop = start
        return SliceView(seq, start, stop)

    def __getitem__(self, key):
        mystart = self.start
        mylen = self.stop - mystart
        if type(key) is slice:
            start, stop, step = indices(key, mylen)
            if step == 1:
                clamped = clamp_slice(slice(start, stop, step), mylen)
                slice_start = mystart + clamped.start
                slice_stop = mystart + clamped.stop
                if slice_stop <= slice_start:
                    return SliceView((), 0, 0)
                return SliceView(self.seq, slice_start, slice_stop)
            else:
                return list(self)[key]
        else:
            key = self.start + check_idx(key, mylen)
            return self.seq[key]

    def __len__(self) -> int:
        return self.stop - self.start

    def __iter__(self):
        for i in range(self.start, self.stop):
            yield self.seq[i]


def concatenate_sequences(a: Sequence, b: Sequence) -> Sequence:
    with NoTracing():
        if isinstance(a, list):
            if isinstance(b, list):
                return a + b
            elif isinstance(b, SequenceConcatenation) and isinstance(b._first, list):
                return SequenceConcatenation(a + b._first, b._second)
        elif (
            isinstance(a, SequenceConcatenation)
            and isinstance(b, list)
            and isinstance(a._second, list)
        ):
            return SequenceConcatenation(a._first, a._second + b)
        return SequenceConcatenation(a, b)


def sequence_evaluation(seq: Iterable):
    with NoTracing():
        if isinstance(seq, ShellSequence):
            return seq.inner
        elif (
            isinstance(seq, collections.abc.Sequence)
            and is_hashable(seq)
            and not isinstance(seq, (str, bytes, AbcString))
        ):
            return seq  # immutable datastructures are fine
        return list(tracing_iter(seq))


class ShellSequence(collections.abc.Sequence, SeqBase):
    """
    Present the contents of another sequence as a sequence of a builtin type.

    Operations that interact with other sequences (comparisons, concatenation)
    accept only operands of that builtin type, as the builtin does.
    Operations that produce a new sequence wrap it in a shell of the same kind.
    """

    _index_error_message = "tuple index out of range"

    def __init__(self, inner: Sequence):
        self.inner = inner

    def __ch_pytype__(self):
        return tuple

    def __ch_realize__(self):
        return tuple(tracing_iter(self.inner))

    __hash__ = SeqBase.__hash__

    def _spawn(self, items: Sequence) -> "ShellSequence":
        with NoTracing():
            shell_type = type(self)
        return shell_type(items)

    def _is_operand_type(self, other: object) -> bool:
        with NoTracing():
            return issubclass(python_type(other), python_type(self))

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        if type(other_value) is not python_type(self):
            return None
        return smt_for_python_eq(self.inner, other_value)

    def __eq__(self, other):
        if not self._is_operand_type(other):
            return False
        return sequences_equal(self.inner, other)

    def __lt__(self, other):
        if not self._is_operand_type(other):
            raise TypeError
        return super().__lt__(other)

    def __le__(self, other):
        if not self._is_operand_type(other):
            raise TypeError
        return super().__le__(other)

    def __gt__(self, other):
        if not self._is_operand_type(other):
            raise TypeError
        return super().__gt__(other)

    def __ge__(self, other):
        if not self._is_operand_type(other):
            raise TypeError
        return super().__ge__(other)

    def __add__(self, other):
        if not self._is_operand_type(other):
            with NoTracing():
                mine, theirs = python_type(self), python_type(other)
            raise TypeError(
                f"can only concatenate {name_of_type(mine)}"
                f' (not "{name_of_type(theirs)}") to {name_of_type(mine)}'
            )
        return self._spawn(
            concatenate_sequences(self.inner, sequence_evaluation(other))
        )

    def __radd__(self, other):
        if not self._is_operand_type(other):
            with NoTracing():
                mine, theirs = python_type(self), python_type(other)
            raise TypeError(
                "unsupported operand type(s) for +:"
                f" '{name_of_type(theirs)}' and '{name_of_type(mine)}'"
            )
        return self._spawn(
            concatenate_sequences(sequence_evaluation(other), self.inner)
        )

    def __len__(self):
        return self.inner.__len__()

    def __getitem__(self, key):
        if isinstance(key, slice):
            return self._spawn(self.inner.__getitem__(key))
        try:
            return self.inner.__getitem__(key)
        except IndexError:
            raise IndexError(self._index_error_message) from None

    def __contains__(self, other):
        return self.inner.__contains__(other)

    def __iter__(self):
        return self.inner.__iter__()

    def index(self, *a) -> int:
        return self.inner.index(*a)

    def __repr__(self):
        return repr(tuple(self))


class ShellMutableSequence(ShellSequence, collections.abc.MutableSequence):
    """
    Present the contents of another sequence as a list, and support mutation.

    Mutations replace the shell's contents without modifying the original sequence,
    reusing portions of it as best they can.
    """

    _index_error_message = "list index out of range"
    _empty_pop_message = "pop from empty list"

    __hash__ = None  # type: ignore

    def __ch_pytype__(self):
        return list

    def __ch_realize__(self):
        return list(tracing_iter(self.inner))

    def __iter__(self) -> Iterator:
        return self._items_from(self.inner)

    def _items_from(self, inner: Sequence) -> Iterator:
        """
        Yield the current item at each position, stopping at the first position
        past the end.

        While ``inner`` is still the contents of this list, items come from the
        iterator of ``inner``.
        """
        items = iter(inner)
        index = 0
        while self.inner is inner:
            try:
                item = next(items)
            except StopIteration:
                return
            yield item
            index += 1
        while index < len(self.inner):
            yield self.inner[index]
            index += 1

    def __reversed__(self) -> Iterator:
        inner = self.inner
        return self._items_before(inner, len(inner))

    def _items_before(self, inner: Sequence, stop: int) -> Iterator:
        """
        Yield the current item at each position below ``stop``, from the last,
        stopping at the first position past the end.

        While ``inner`` is still the contents of this list, positions are not
        checked against the current length.
        """
        for index in reversed(range(stop)):
            if self.inner is not inner and index >= len(self.inner):
                return
            yield self.inner[index]

    def __setitem__(self, k, v):
        inner = self.inner
        old_len = len(inner)
        if isinstance(k, slice):
            if not isinstance(v, collections.abc.Iterable):
                raise TypeError("can only assign an iterable")
            # Make a copy if the argument is a mutable container:
            v = sequence_evaluation(v)
            start, stop, step = indices(k, old_len)
            if step != 1:
                # abort cleverness:
                newinner = list(inner)
                newinner[k] = v
                self.inner = newinner
                return
            else:
                newinner = v
        elif isinstance(k, Integral):
            k = check_idx(k, old_len)
            start, stop = k, k + 1
            newinner = [v]
        else:
            raise TypeError(
                f'indices must be integers or slices, not "{name_of_type(k)}"'
            )

        if stop < start:
            stop = start
        # At this point, `stop` >= `start`
        if start > 0:
            newinner = concatenate_sequences(inner[:start], newinner)
        elif stop <= 0:
            stop = 0
        # At this point, `stop` must be >= 0
        if stop < old_len:
            newinner = concatenate_sequences(newinner, inner[stop:])
        self.inner = newinner

    def __delitem__(self, k):
        if isinstance(k, slice):
            if k.step in (None, 1):
                self.__setitem__(k, self._spawn([]))
            else:
                self.inner = list(self.inner)
                self.inner.__delitem__(k)
        else:
            mylen = self.inner.__len__()
            idx = check_idx(k, mylen)
            self.__setitem__(slice(idx, idx + 1, 1), self._spawn([]))

    def pop(self, index=-1):
        try:
            item = self[index]
        except IndexError:
            message = "pop index out of range" if self else self._empty_pop_message
            raise IndexError(message) from None
        del self[index]
        return item

    def __mul__(self, other):
        product = super().__mul__(other)
        return self._spawn(self.inner) if product is self else product

    def __imul__(self, other):
        self.inner = (self * other).inner
        return self

    def append(self, item):
        inner = self.inner
        self.inner = concatenate_sequences(inner, [item])

    def extend(self, other):
        if not isinstance(other, collections.abc.Iterable):
            raise TypeError("object is not iterable")
        self.inner = concatenate_sequences(self.inner, sequence_evaluation(other))

    def sort(self, key=None, reverse=False):
        self.inner = sorted(self.inner, key=key, reverse=reverse)

    def copy(self):
        return self[:]

    def insert(self, index, item):
        self.__setitem__(slice(index, index, 1), self._spawn([item]))

    def __repr__(self):
        contents = ", ".join(map(repr, self))
        return f"[{contents}]"

    def reverse(self):
        self.inner = list(reversed(self.inner))


def flip_slice_vs_bounded_len(
    i: Union[int, slice],
    bounded_len: SymbolicBoundedInt,
) -> Union[int, Tuple[int, int]]:
    def normalize_symbolic_index(idx: int) -> int:
        return idx if idx >= 0 else (bounded_len + idx)

    if isinstance(i, Integral):
        if any([i >= bounded_len, i < -bounded_len]):
            raise IndexError
        return normalize_symbolic_index(i)
    elif isinstance(i, slice):
        start, stop, step = (i.start, i.stop, i.step)
        for x in (start, stop, step):
            if (x is not None) and (not hasattr(x, "__index__")):
                raise TypeError(
                    "slice indices must be integers or None or have an __index__ method"
                )
        if i.start is None:
            start = 0
        else:
            start = normalize_symbolic_index(start)
        if i.stop is None:
            stop = bounded_len
        else:
            stop = normalize_symbolic_index(stop)
        return (start, stop)
    else:
        raise TypeError("indices must be integers or slices, not " + str(type(i)))


def clip_range_to_bounded_len(
    start: int,
    stop: int,
    bounded_len: SymbolicBoundedInt,
) -> Tuple[int, int]:
    if start < 0:
        start = 0
    elif bounded_len < start:
        start = bounded_len  # type: ignore
    if stop < 0:
        stop = 0
    elif bounded_len < stop:
        stop = bounded_len  # type: ignore
    return (start, stop)


def process_slice_vs_bounded_len(
    i: Union[int, slice],
    bounded_len: SymbolicBoundedInt,
) -> Union[int, Tuple[int, int]]:
    ret = flip_slice_vs_bounded_len(i, bounded_len)
    if isinstance(ret, tuple):
        start, stop = ret
        return clip_range_to_bounded_len(start, stop, bounded_len)
    return ret


class SymbolicSequence(SymbolicValue, collections.abc.Sequence):
    def __ch_realize__(self):
        return origin_of(self.python_type)(self)

    def __iter__(self):
        idx = 0
        while len(self) > idx:
            yield self[idx]
            idx += 1

    def __len__(self):
        with NoTracing():
            return SymbolicInt(smt.seq_len(self.var))

    def __bool__(self):
        with NoTracing():
            return SymbolicBool(smt.gt(smt.seq_len(self.var), _SMT_INT_ZERO)).__bool__()

    def __mul__(self, other):
        if not isinstance(other, int):
            raise TypeError("can't multiply by non-int")
        if other <= 0:
            return self[0:0]
        ret = self
        for idx in range(1, other):
            ret = self.__add__(ret)
        return ret

    def __rmul__(self, other):
        return self.__mul__(other)


class SymbolicArrayBasedUniformTuple(SymbolicSequence):
    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Any):
        if type(smtvar) == str:
            pass
        else:
            assert type(smtvar) is tuple, f"incorrect type {type(smtvar)}"
            assert len(smtvar) == 2

        self.val_pytype = normalize_pytype(type_arg_of(typ, 0))
        space = context_statespace()
        val_ch_type = space.extra(ModelingDirector).get(self.val_pytype)
        if val_ch_type:
            self.ch_item_type: Optional[Type[AtomicSymbolicValue]] = val_ch_type
            self.item_smt_sort = self.ch_item_type._ch_smt_sort()
        else:
            self.ch_item_type = None
            self.item_smt_sort = HeapRef
            self.heap = space.heap

        SymbolicValue.__init__(self, smtvar, typ)
        self._len_int = SymbolicBoundedInt(self._len(), int, minimum=0)

    def __init_var__(self, typ, varname):
        assert typ == self.python_type
        arr_smt_type = smt.array_sort(smt.int_sort, self.item_smt_sort)
        space = context_statespace()
        return (
            smt.const(varname + "_map" + space.uniq(), arr_smt_type),
            smt.const(varname + "_len" + space.uniq(), smt.int_sort),
        )

    def __deepcopy__(self, memo):
        if self.val_pytype in (str, bytes):
            return self
        return super().__deepcopy__(memo)

    def _arr(self):
        return self.var[0]

    def _len(self):
        return self.var[1]

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """
        See :func:`~crosshair.core.smt_for_python_eq`.

        Compares contents only: the operand may be any sequence type.
        """
        ch_item_type = self.ch_item_type
        if ch_item_type is None or not smt_eq_agrees_with_python_eq(ch_item_type):
            return None
        if isinstance(other_value, SymbolicArrayBasedUniformTuple):
            if other_value.ch_item_type is not ch_item_type:
                return None
            self_len = self._len()
            idx = smt.const("eq_idx" + context_statespace().uniq(), smt.int_sort)
            in_range = smt.and_(smt.le(_SMT_INT_ZERO, idx), smt.lt(idx, self_len))
            items_equal = smt.eq(
                smt.select(self._arr(), idx), smt.select(other_value._arr(), idx)
            )
            return smt.and_(
                smt.eq(self_len, other_value._len()),
                smt.forall([idx], smt.or_(smt.not_(in_range), items_equal)),
            )
        if isinstance(other_value, CrossHairValue) or not isinstance(
            other_value, collections.abc.Sequence
        ):
            return None
        otherlen = len(other_value)
        requirements = [smt.eq(self._len(), smt.int_val(otherlen))]
        if otherlen == 0:
            return requirements[0]
        arr = self._arr()
        for idx, other_item in enumerate(other_value):
            other_item_smt = ch_item_type._coerce_to_smt_sort(other_item)
            if other_item_smt is None:
                return None
            requirements.append(
                smt.eq(smt.select(arr, smt.int_val(idx)), other_item_smt)
            )
        return smt.and_(*requirements)

    def __len__(self):
        return self._len_int

    def __bool__(self) -> bool:
        return bool(self._len_int > 0)

    def __eq__(self, other):
        with NoTracing():
            if self is other:
                return True
            if isinstance(other, (list, tuple, SymbolicArrayBasedUniformTuple)):
                symbolic_eq = symbolic_python_eq(self, other)
                if symbolic_eq is not None:
                    return symbolic_eq
            if not is_iterable(other):
                return False
        if len(self) != len(other):
            return False
        for idx, otherval in enumerate(other):
            myval = self[idx]
            if myval is otherval:
                continue
            if myval != otherval:
                return False
        return True

    def _lexicographic_compare(self, other, on_first_diff, on_prefix):
        # `on_first_diff` decides the result from the first differing element;
        # `on_prefix` decides it from the lengths when one is a prefix of the
        # other (or they're equal).
        for v1, v2 in zip(self, other):
            if v1 == v2:
                continue
            return on_first_diff(v1, v2)
        return on_prefix(len(self), len(other))

    def __lt__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.lt, ops.lt)

    def __le__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.lt, ops.le)

    def __gt__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.gt, ops.gt)

    def __ge__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.gt, ops.ge)

    def __repr__(self):
        return str(list(self))

    def __iter__(self):
        with NoTracing():
            space = context_statespace()
            arr_var, _ = self.var
            len_int = self._len_int
        idx = 0
        while idx < len_int:
            with NoTracing():
                val = smt_to_ch_value(
                    space,
                    self.heap,
                    smt.select(arr_var, smt.int_val(idx)),
                    self.val_pytype,
                )
            yield val
            idx += 1

    def __add__(self, other: object):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(self, other)
        return NotImplemented

    def __radd__(self, other: object):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(other, self)
        return NotImplemented

    def __contains__(self, other):
        space = context_statespace()
        with NoTracing():
            if self.item_smt_sort != HeapRef:
                smt_other = self.ch_item_type._coerce_to_smt_sort(other)
                if smt_other is not None:
                    # OK to perform a symbolic comparison
                    idx = smt.const("possible_idx" + space.uniq(), smt.int_sort)
                    idx_in_range = smt.exists(
                        [idx],
                        smt.and_(
                            smt.le(_SMT_INT_ZERO, idx),
                            smt.lt(idx, self._len()),
                            smt.eq(smt.select(self._arr(), idx), smt_other),
                        ),
                    )
                    return SymbolicBool(idx_in_range)
        # Fall back to standard equality and iteration
        for self_item in self:
            if self_item == other:
                return True
        return False

    def __getitem__(self, i):
        space = context_statespace()
        with NoTracing():
            if isinstance(i, slice):
                if i.start is None and i.stop is None and i.step is None:
                    return self
                if i.step is not None:
                    with ResumedTracing():
                        if i.step != 1:
                            return list(self)[i]
            with ResumedTracing():
                idx_or_pair = process_slice_vs_bounded_len(i, self._len_int)
            if isinstance(idx_or_pair, tuple):
                start, stop = idx_or_pair
                with ResumedTracing():
                    return SliceView.slice(self, start, stop)
            else:
                smt_result = smt.select(
                    self._arr(), force_to_smt_sort(idx_or_pair, SymbolicInt)
                )
                return smt_to_ch_value(space, self.heap, smt_result, self.val_pytype)

    def index(
        self,
        value: object,
        start: int = _LIST_INDEX_START_DEFAULT,
        stop: int = _LIST_INDEX_STOP_DEFAULT,
    ) -> int:
        return sequence_index(self, value, start, stop)


class SymbolicRange(EmulatesTypeAttributes):
    if TYPE_CHECKING:
        start: Union[int, SymbolicIntable]
        stop: Union[int, SymbolicIntable]
        step: Union[int, SymbolicIntable]

    def __init__(
        self,
        a: object,
        b: object = _MISSING,
        c: object = _MISSING,
    ) -> None:
        with NoTracing():
            start = as_index(a)
            if b is _MISSING:
                self.start, self.stop, self.step = 0, start, 1
                return
            stop = as_index(b)
            if c is _MISSING:
                step: Union[int, SymbolicIntable] = 1
            else:
                step = as_index(c)
                with ResumedTracing():
                    if step == 0:
                        raise ValueError
            self.start, self.stop, self.step = start, stop, step

    @classmethod
    def _ch_create_from_literal(cls, val: object) -> Optional["SymbolicRange"]:
        if not isinstance(val, range):
            return None
        ret = cls.__new__(cls)
        ret.start = val.start
        ret.stop = val.stop
        ret.step = val.step
        return ret

    def __ch_realize__(self):
        start, stop, step = self.start, self.stop, self.step
        return range(realize(start), realize(stop), realize(step))

    def __ch_pytype__(self):
        return range

    def __getitem__(self, idx_or_slice):
        # TODO: compose ranges (Python does this; e.g. `range(10)[:5] == range(5)`)
        with NoTracing():
            if isinstance(idx_or_slice, slice):
                return realize(self).__getitem__(idx_or_slice)
            i = idx_or_slice
            if not isinstance(i, (int, SymbolicIntable)):
                index_method = getattr(type(i), "__index__", None)
                if index_method is None:
                    raise TypeError(
                        "range indices must be integers or slices, not "
                        + name_of_type(type(i))
                    )
                with ResumedTracing():
                    i = index_method(i)
        length = self.__len__()
        i = i + (i < 0) * length
        if any([i < 0, i >= length]):
            raise IndexError("range object index out of range")
        return self.start + self.step * i

    def __contains__(self, value):
        if not isinstance(value, int):
            return any([item == value for item in self])
        start, stop, step = self.start, self.stop, self.step
        if step > 0:
            return all([start <= value, value < stop, (value - start) % step == 0])
        else:
            return all([stop < value, value <= start, (value - start) % step == 0])

    def count(self, value):
        if isinstance(value, int):
            return self.__contains__(value).__int__()
        return sum([item == value for item in self])

    def index(self, value):
        if isinstance(value, int):
            if value in self:
                return (value - self.start) // self.step
        else:
            idx = 0
            for item in self:
                if item == value:
                    return idx
                idx += 1
        raise ValueError("value is not in range")

    def __iter__(self):
        start, stop, step = self.start, self.stop, self.step
        if step < 0:
            while start > stop:
                yield start
                start += step
        else:
            while start < stop:
                yield start
                start += step

    def __hash__(self):
        with NoTracing():
            start = realize(self.start)
            stop = realize(self.stop)
            step = realize(self.step)
            return hash(range(start, stop, step))

    def __eq__(self, other):
        if not isinstance(other, range):
            return False
        if len(self) != len(other):
            return False
        for v1, v2 in zip(self, other):
            if v1 != v2:
                return False
        return True

    def __bool__(self) -> bool:
        return bool(self.__len__() > 0)

    def __len__(self):
        start, stop, step = self.start, self.stop, self.step
        if (step > 0) != (stop > start):
            return 0
        width = abs(stop - start)
        if step != 1:
            step = abs(step)
            return (width // step) + min(1, width % step)
        else:
            return width

    def __repr__(self):
        start, stop, step = self.start, self.stop, self.step
        if step == 1:
            return f"range({start}, {stop})"
        else:
            return f"range({start}, {stop}, {step})"

    def __reversed__(self):
        start, stop, step = self.start, self.stop, self.step
        if step < 1:
            width = start - stop
            if width <= 0:
                return iter(())
            revstep = -step
            ll = (width // revstep) + min(1, width % revstep)
            tail_space = width - ((ll - 1) * revstep)
            return iter(SymbolicRange(stop + tail_space, start + tail_space, revstep))
        else:
            width = stop - start
            if width <= 0:
                return iter(())
            ll = (width // step) + min(1, width % step)
            tail_space = width - ((ll - 1) * step)
            return iter(SymbolicRange(stop - tail_space, start - tail_space, -step))


class SymbolicList(ShellMutableSequence):
    def __init__(self, arg: Union[Sequence, str], typ=list):
        if isinstance(arg, str):
            ShellMutableSequence.__init__(
                self, SymbolicArrayBasedUniformTuple(arg, typ)
            )
        else:
            ShellMutableSequence.__init__(self, arg)

    def __mod__(self, *a):
        raise TypeError


class SymbolicTuple(ShellSequence):
    def __init__(self, arg: Union[Sequence, str], typ=tuple):
        if isinstance(arg, str):
            ShellSequence.__init__(self, SymbolicArrayBasedUniformTuple(arg, typ))
        else:
            ShellSequence.__init__(self, arg)


class SymbolicBoundedIntTuple(collections.abc.Sequence):
    def __init__(self, ranges: List[Tuple[int, int]], varname: str):
        assert not is_tracing()
        assert ranges
        self._ranges = ranges
        self._varname = varname
        self._len = SymbolicBoundedInt(varname + "len", int, 0, None)
        self._created_vars: List[SymbolicInt] = []
        self._new_var_queue: List[SymbolicInt] = []

    def __ch_deep_realize__(self, memo):
        # Right now, SymbolicBoundedIntTuple falls short of being a CrossHairValue,
        # but it happens to be handy to have it realize like one would.
        concrete_size = realize(self._len)
        self._create_up_to(concrete_size)
        return tuple(realize(v) for v in self._created_vars[:concrete_size])

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        if isinstance(other_value, CrossHairValue):
            return None
        try:
            otherlen = len(other_value)
        except TypeError:
            return None
        assert isinstance(otherlen, int)
        requirements = [smt.eq(self._len.var, smt.int_val(otherlen))]
        if otherlen == 0:
            return requirements[0]

        for my_value, other_value in zip(
            self._get_smt_component_prefix(otherlen), other_value
        ):
            other_value_smt = SymbolicInt._coerce_to_smt_sort(other_value)
            if other_value_smt is None:
                return None
            requirements.append(smt.eq(my_value.var, other_value_smt))
        return smt.and_(*requirements)

    @assert_tracing(False)
    def _create_up_to(self, size: int) -> None:
        new_var_queue = self._new_var_queue
        num_to_add = size - len(self._created_vars)
        if num_to_add <= 0:
            return
        if len(new_var_queue) < num_to_add:
            self._queue_up_to(size)
        self._new_var_queue = new_var_queue[num_to_add:]
        self._created_vars.extend(new_var_queue[:num_to_add])

    def _get_smt_component_prefix(self, num_components: int) -> List[smt.ExprRef]:
        if num_components < len(self._created_vars):
            return self._created_vars[:num_components]
        else:
            self._queue_up_to(num_components)
            num_from_queue = num_components - len(self._created_vars)
            return self._created_vars + self._new_var_queue[:num_from_queue]

    def _queue_up_to(self, size: int) -> None:
        space = context_statespace()
        new_var_queue = self._new_var_queue
        starting_idx = len(self._created_vars) + len(new_var_queue)
        num_to_add = size - starting_idx
        ranges = self._ranges
        for idx in range(num_to_add):
            varname = self._varname + "@" + str(starting_idx + idx)
            if len(ranges) <= 1:
                new_var_queue.append(SymbolicBoundedInt(varname, int, *ranges[0]))
            else:
                smtval = smt.const(varname, smt.int_sort)
                constraints = [
                    smt.and_(
                        smt.le(smt.int_val(minval), smtval),
                        smt.le(smtval, smt.int_val(maxval)),
                    )
                    for minval, maxval in ranges
                ]
                space.add(smt.or_(*constraints))
                global_min = min(start for start, _ in ranges)
                global_max = max(end for _, end in ranges)
                new_var_queue.append(
                    SymbolicBoundedInt(smtval, int, global_min, global_max)
                )
            if idx % 1_000 == 999:
                space.check_timeout()

    def __len__(self):
        return self._len

    def __bool__(self) -> bool:
        with NoTracing():
            return SymbolicBool(smt.gt(self._len.var, _SMT_INT_ZERO)).__bool__()

    def __eq__(self, other):
        if self is other:
            return True
        if not is_iterable(other):
            return False
        otherlen = len(other)
        with NoTracing():
            otherlen = realize(otherlen)
            constraints = [smt.eq(self._len.var, smt.int_val(otherlen))]
            for int1, int2 in zip(
                self._get_smt_component_prefix(otherlen), tracing_iter(other)
            ):
                smtint2 = force_to_smt_sort(int2, SymbolicInt)
                constraints.append(smt.eq(int1.var, smtint2))
            return SymbolicBool(smt.and_(*constraints))

    def __hash__(self):
        return hash(tuple(self))

    def __repr__(self):
        return str(tuple(self))

    def __iter__(self):
        with NoTracing():
            my_len = self._len
            created_vars = self._created_vars
        idx = 0
        while True:
            if not (idx < my_len):
                return
            with NoTracing():
                self._create_up_to(idx + 1)
                val = created_vars[idx]
            yield val
            idx += 1

    def __add__(self, other: object):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(self, other)
        return NotImplemented

    def __radd__(self, other: object):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(other, self)
        return NotImplemented

    def __getitem__(self, argument):
        with NoTracing():
            space = context_statespace()
            if isinstance(argument, slice):
                start, stop, step = argument.start, argument.stop, argument.step
                if start is None and stop is None and step is None:
                    return self
                start, stop, step = realize(start), realize(stop), realize(step)
                mylen = self._len
                if (
                    # Can we use a prefix of my created vars?:
                    (stop is not None and stop >= 0)  # a non-negative stop is given
                    and (step is None or step > 0)  # we slice forward
                    and (
                        start is None or 0 <= start
                    )  # start is not negative (handling this would require realizing my length)
                    and space.smt_fork(
                        smt.ge(mylen.var, smt.int_val(stop))
                    )  # stop doesn't exceed mny length
                ):
                    self._create_up_to(stop)
                elif (
                    # Is it ok to return a (lazy) suffix of myself?:
                    stop is None
                    and step is None
                    and (
                        start is None
                        or (
                            0 <= start
                            and space.smt_fork(smt.ge(mylen.var, smt.int_val(start)))
                        )
                    )
                ):
                    return SliceView(self, start, mylen)
                else:
                    # fallback: realize my exact length
                    actual_len = realize(mylen)
                    self._create_up_to(actual_len)
                    if len(self._created_vars) > actual_len:
                        raise CrossHairInternal(
                            f"SymbolicBoundedIntTuple._created_vars exceeded actual length: {len(self._created_vars)} > {actual_len}"
                        )
                return self._created_vars[start:stop:step]
            else:
                argument = realize(argument)
                if argument >= 0 and space.smt_fork(
                    smt.gt(self._len.var, smt.int_val(argument))
                ):
                    self._create_up_to(realize(argument) + 1)
                else:
                    self._create_up_to(realize(self._len))
                try:
                    return self._created_vars[argument]
                except IndexError:
                    raise IndexError("string index out of range")

    def index(
        self,
        value: object,
        start: int = _LIST_INDEX_START_DEFAULT,
        stop: int = _LIST_INDEX_STOP_DEFAULT,
    ) -> int:
        return sequence_index(self, value, start, stop)


def make_tuple(creator: SymbolicFactory, *type_args):
    if not type_args and getattr(creator.pytype, "__args__", None) != ():
        type_args = (object, ...)  # type: ignore
    if len(type_args) == 2 and type_args[1] == ...:
        return SymbolicTuple(creator.varname, creator.pytype)
    elif type_args in ((), ((),)):
        # In python, the type for the empty tuple is written like Tuple[()]
        return ()
    else:
        return tuple(
            proxy_for_type(t, creator.varname + "_at_" + str(idx), allow_subtypes=True)
            for (idx, t) in enumerate(type_args)
        )


def make_range(creator: SymbolicFactory) -> SymbolicRange:
    step = SymbolicInt(creator.varname + "_step")
    creator.space.add(smt.distinct(step.var, _SMT_INT_ZERO))
    return SymbolicRange(creator(int, "_start"), creator(int, "_stop"), step)


def _range(*a):
    return SymbolicRange(*a)


def _list_index(
    self, value, start=_LIST_INDEX_START_DEFAULT, stop=_LIST_INDEX_STOP_DEFAULT
):
    if not isinstance(self, list):
        raise TypeError
    return sequence_index(self, value, start, stop)


def _list_repr(self):
    # de-optimize
    if not isinstance(self, list):
        raise TypeError
    contents = ", ".join([repr(x) for x in self])
    return "[" + contents + "]"


def _tuple_repr(self):
    if not isinstance(self, tuple):
        raise TypeError
    if len(self) == 1:
        return "(" + repr(self[0]) + ",)"
    contents = ", ".join(map(repr, self))
    return "(" + contents + ")"


def make_registrations() -> None:
    register_type(list, make_concrete_or_symbolic(SymbolicList))
    register_type(range, make_range)
    register_type(tuple, make_tuple)
    register_type(NamedTuple, lambda p, *t: p(Tuple.__getitem__(tuple(t))))

    register_patch(range, _range)

    # Patches on list
    register_patch(list.__len__, with_checked_self(list, "__len__"))
    register_patch(list.__repr__, _list_repr)
    register_patch(list.copy, with_checked_self(list, "copy"))
    register_patch(list.index, _list_index)
    register_patch(list.pop, with_checked_self(list, "pop"))

    # Patches on range
    register_patch(
        range.__contains__, with_symbolic_self(SymbolicRange, range.__contains__)
    )
    register_patch(
        range.__getitem__, with_symbolic_self(SymbolicRange, range.__getitem__)
    )
    register_patch(range.count, with_symbolic_self(SymbolicRange, range.count))
    register_patch(range.index, with_symbolic_self(SymbolicRange, range.index))

    # Patches on tuples
    register_patch(tuple.__repr__, _tuple_repr)
