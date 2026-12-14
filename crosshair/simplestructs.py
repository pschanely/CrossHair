import collections.abc
import copy
import itertools
import numbers
import operator
import sys
from abc import abstractmethod
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    Iterable,
    Mapping,
    MutableMapping,
    MutableSequence,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from crosshair import smt
from crosshair.core import deep_realize, python_type, realize, smt_for_python_eq
from crosshair.tracers import NoTracing, ResumedTracing, tracing_iter
from crosshair.util import (
    CrossHairInternal,
    CrossHairValue,
    EmulatesTypeAttributes,
    assert_tracing,
    is_hashable,
    is_iterable,
    name_of_type,
)


class DictViewBase(EmulatesTypeAttributes):
    """Shared behavior for views over a mapping that emulate the native dict views."""

    _mapping: Mapping

    @abstractmethod
    def _native_view(self, native_dict: dict) -> Any:
        """The native view of ``native_dict`` that this view emulates."""

    def __ch_pytype__(self):
        return type(self._native_view({}))

    def __ch_realize__(self):
        return self._native_view(realize(self._mapping))

    def __ch_deep_realize__(self, memo):
        return self._native_view(deep_realize(self._mapping, memo))

    def __reversed__(self):
        return reversed(list(self))

    def __repr__(self):
        return f"{self.__class__.__name__}({list(self)!r})"

    if sys.version_info >= (3, 10):

        @property
        def mapping(self) -> MappingProxyType:
            return MappingProxyType(self._mapping)


class dict_values(DictViewBase, collections.abc.ValuesView):
    def _native_view(self, native_dict: dict) -> Any:
        return native_dict.values()


class dict_keys(DictViewBase, collections.abc.KeysView):
    def _native_view(self, native_dict: dict) -> Any:
        return native_dict.keys()


class dict_items(DictViewBase, collections.abc.ItemsView):
    def _native_view(self, native_dict: dict) -> Any:
        return native_dict.items()

    def __contains__(self, item):
        if not isinstance(item, tuple) or len(item) != 2:
            return False
        key, value = item
        try:
            found = self._mapping[key]
        except KeyError:
            return False
        return found is value or found == value


class MapBase(collections.abc.MutableMapping, EmulatesTypeAttributes):
    def __eq__(self, other):
        # Make our own __eq__ because the one in abc will hash all of our keys.
        if not isinstance(other, collections.abc.Mapping):
            return NotImplemented
        if len(self) != len(other):
            return False
        for k, self_value in self.items():
            found = False
            # We do a slow nested loop search because we don't want to hash the key.
            for other_key, other_value in other.items():
                if other_key != k:
                    continue
                if self_value == other_value:
                    found = True
                    break
                else:
                    return False
            if not found:
                return False
        return True

    @abstractmethod
    def copy(self):
        # MapBase is an ABC (via MutableMapping), so a concrete subclass that
        # forgets to override copy() fails to instantiate. Reaching this body
        # means that enforcement was bypassed, which is a CrossHair bug.
        raise CrossHairInternal("abstract MapBase.copy() reached")

    def __ch_pytype__(self):
        return dict

    def __ch_realize__(self):
        memo = {}
        return {deep_realize(k, memo): v for k, v in tracing_iter(self.items())}

    def __ch_deep_realize__(self, memo):
        return {
            deep_realize(k, memo): deep_realize(v, memo)
            for k, v in tracing_iter(self.items())
        }

    def __repr__(self):
        contents = ", ".join(f"{repr(k)}: {repr(v)}" for (k, v) in self.items())
        return "{" + contents + "}"

    def __or__(self, other: object) -> Mapping:
        if not isinstance(other, dict):
            return NotImplemented
        union_map = self.copy()
        union_map.update(other)
        return union_map

    def __ror__(self, other: object) -> Mapping:
        if not isinstance(other, dict):
            return NotImplemented
        union_map = ShellMutableMap(SimpleDict(list(other.items())))
        union_map.update(self)
        return union_map

    def __ior__(self, other: object) -> "MapBase":
        self.update(other)  # type: ignore
        return self

    def values(self):
        return dict_values(self)

    def keys(self):
        return dict_keys(self)

    def items(self):
        return dict_items(self)


_MISSING = object()


class SimpleDict(MapBase):
    """
    A pure Python implementation of a dictionary.
    Intentionally does no hashing (linear searches).

    #inv: set(self.keys()) == set(dict(self.items()).keys())

    >>> d = SimpleDict([(1, 'one'), (2, 'two')])
    >>> d
    {1: 'one', 2: 'two'}
    >>> d[3] = 'three'
    >>> len(d)
    3
    >>> d[2] = 'cat'
    >>> d[2]
    'cat'
    >>> del d[1]
    >>> list(d.keys())
    [2, 3]
    """

    contents_: MutableSequence

    def __init__(self, contents: MutableSequence):
        """
        Initialize with (key, value) pairs.

        ``contents`` is assumed to not have duplicate keys.
        """
        self.contents_ = contents

    def _index_of(self, key) -> Optional[int]:
        if not is_hashable(key):
            raise TypeError("unhashable type")
        for i, (k, _) in enumerate(self.contents_):
            # The identity check is required to implement the semantics of NaN keys.
            if k is key or k == key:
                return i
        return None

    def __getitem__(self, key, default=_MISSING):
        idx = self._index_of(key)
        if idx is not None:
            return self.contents_[idx][1]
        if default is _MISSING:
            raise KeyError
        return default

    def __setitem__(self, key, value):
        idx = self._index_of(key)
        if idx is None:
            self.contents_.append((key, value))
        else:
            self.contents_[idx] = (self.contents_[idx][0], value)

    def __delitem__(self, key):
        idx = self._index_of(key)
        if idx is None:
            raise KeyError
        del self.contents_[idx]

    def __iter__(self):
        return (k for (k, v) in self.contents_)

    def __reversed__(self):
        return (k for (k, v) in reversed(self.contents_))

    def __bool__(self):
        return (len(self.contents_) > 0).__bool__()

    def __len__(self):
        return self.contents_.__len__()

    def popitem(self):
        if not self.contents_:
            raise KeyError
        k, v = self.contents_.pop()
        return (k, v)

    def copy(self):
        return SimpleDict(self.contents_[:])


_DELETED = object()
_NOT_FOUND = object()


class ShellMutableMap(MapBase, collections.abc.MutableMapping):
    """
    A mutable mapping layered over an immutable (and possibly symbolic) one.

    Keys of ``_inner`` keep their position; ``_patches`` maps them to a
    replacement value or ``_DELETED``. ``_appended`` holds keys that iterate
    after the ``_inner`` keys: new keys, and ``_inner`` keys that were deleted
    and then re-added.
    """

    def __init__(self, inner: Mapping):
        self._inner = inner
        self._patches: MutableMapping = SimpleDict([])
        self._appended: MutableMapping = SimpleDict([])
        self._len = inner.__len__()

    def _is_unmodified(self) -> bool:
        return not self._patches and not self._appended

    def _deleted_keys(self) -> list:
        return [k for k, v in self._patches.items() if v is _DELETED]

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        if self._is_unmodified():
            return smt_for_python_eq(self._inner, other_value)
        return None

    def __getitem__(self, key):
        ret = self._appended.get(key, _NOT_FOUND)
        if ret is not _NOT_FOUND:
            return ret
        ret = self._patches.get(key, _NOT_FOUND)
        if ret is _DELETED:
            raise KeyError
        elif ret is _NOT_FOUND:
            return self._inner.__getitem__(key)
        else:
            return ret

    def __reversed__(self):
        return self._reversed()

    def _reversed(self):
        yield from reversed(self._appended)
        deleted = self._deleted_keys()  # check against list to avoid hash
        for k in reversed(self._inner):
            if k not in deleted:
                yield k

    def __iter__(self):
        deleted = self._deleted_keys()  # check against list to avoid hash
        for k in self._inner:
            if k not in deleted:
                yield k
        yield from self._appended

    def __eq__(self, other):
        if self._is_unmodified():
            with NoTracing():
                if isinstance(other, ShellMutableMap) and other._is_unmodified():
                    other = other._inner
            return self._inner.__eq__(other)
        if not isinstance(other, collections.abc.Mapping):
            return False
        if len(self) != len(other):
            return False
        for k, v in other.items():
            if k not in self or self[k] != v:
                return False
        return True

    def __bool__(self):
        return bool(self._len > 0)

    def __len__(self):
        return self._len

    def __setitem__(self, key, val):
        appended = self._appended
        if key in appended:
            appended[key] = val
            return
        patch = self._patches.get(key, _NOT_FOUND)
        if patch is _NOT_FOUND:
            if key in self._inner:
                self._patches[key] = val
                return
        elif patch is not _DELETED:
            self._patches[key] = val
            return
        appended[key] = val
        self._len += 1

    def __delitem__(self, key):
        appended = self._appended
        if key in appended:
            del appended[key]
        else:
            patch = self._patches.get(key, _NOT_FOUND)
            if patch is _DELETED:
                raise KeyError
            if patch is _NOT_FOUND and key not in self._inner:
                raise KeyError
            self._patches[key] = _DELETED
        self._len -= 1

    def pop(self, key, default=_MISSING):
        # CPython checks the empty case before attempting to hash the key.
        # So this must happen before the hash-ability check:
        if self._len > 0:
            try:
                value = self[key]
            except KeyError:
                pass
            else:
                del self[key]
                return value
        # Not found:
        if default is _MISSING:
            raise KeyError(key)
        return default

    def popitem(self):
        for key in self._reversed():
            val = self.__getitem__(key)
            self.__delitem__(key)
            return (key, val)
        raise KeyError

    def copy(self):
        m = ShellMutableMap(self._inner)
        m._patches = self._patches.copy()
        m._appended = self._appended.copy()
        m._len = self._len
        return m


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
        return a.__len__() == b.__len__() and all(map(operator.eq, a, b))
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
        return self._lexicographic_compare(other, operator.lt, operator.lt)

    def __le__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, operator.lt, operator.le)

    def __gt__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, operator.gt, operator.gt)

    def __ge__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, operator.gt, operator.ge)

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
        elif isinstance(seq, collections.abc.Sequence) and is_hashable(seq):
            return seq  # immutable datastructures are fine
        return list(tracing_iter(seq))


class ShellSequence(collections.abc.Sequence, SeqBase):
    """
    Present the contents of another sequence as a sequence of a builtin type.

    Operations that interact with other sequences (comparisons, concatenation)
    accept only operands of that builtin type, as the builtin does.
    Operations that produce a new sequence wrap it in a shell of the same kind.
    """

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
        else:
            return self.inner.__getitem__(key)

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

    __hash__ = None  # type: ignore

    def __ch_pytype__(self):
        return list

    def __ch_realize__(self):
        return list(tracing_iter(self.inner))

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
        elif isinstance(k, numbers.Integral):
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
                self.__setitem__(k, [])
            else:
                self.inner = list(self.inner)
                self.inner.__delitem__(k)
        else:
            mylen = self.inner.__len__()
            idx = check_idx(k, mylen)
            self.__setitem__(slice(idx, idx + 1, 1), [])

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
        self.__setitem__(slice(index, index, 1), [item])

    def __repr__(self):
        contents = ", ".join(map(repr, self))
        return f"[{contents}]"

    def reverse(self):
        self.inner = list(reversed(self.inner))


AbcSet = collections.abc.Set
AbcMutableSet = collections.abc.MutableSet


def _force_arg_to_set(x: object) -> AbcSet:
    with NoTracing():
        if isinstance(x, AbcSet):
            while isinstance(x, ShellMutableSet):
                x = x._inner
            if isinstance(x, AbcMutableSet):
                # Already known to have unique elements:
                return LinearSet(list(tracing_iter(x)))
            elif isinstance(x, (frozenset, FrozenSetBase)):
                return x  # Immutable set
        if is_iterable(x):
            with ResumedTracing():
                return LinearSet.check_unique_and_create(x)
        raise TypeError


class SetBase(CrossHairValue):
    def __bool__(self):
        itr = iter(self)
        try:
            next(itr)
            return True
        except StopIteration:
            return False

    def __repr__(self):
        return deep_realize(self).__repr__()

    def __and__(self, x):
        if not isinstance(x, AbcSet):
            return NotImplemented
        return AbcSet.__and__(self, x)

    def __or__(self, x):
        if not isinstance(x, AbcSet):
            return NotImplemented
        return AbcSet.__or__(self, x)

    def __xor__(self, x):
        if not isinstance(x, AbcSet):
            return NotImplemented
        return AbcSet.__xor__(self, x)

    __rxor__ = __xor__
    __ror__ = __or__
    __rand__ = __and__

    def __sub__(self, x):
        if not isinstance(x, AbcSet):
            return NotImplemented
        return AbcSet.__sub__(self, x)

    def __rsub__(self, x):
        if not isinstance(x, AbcSet):
            return NotImplemented
        return AbcSet.__rsub__(self, x)

    def copy(self):
        return copy.copy(self)

    def difference(self, *itrs):
        for itr in itrs:
            self = self.__sub__(_force_arg_to_set(itr))
        return self

    def intersection(self, *itrs):
        for itr in itrs:
            self = self.__and__(_force_arg_to_set(itr))
        return self

    def isdisjoint(self, x):
        return not (self.intersection(x))

    def issubset(self, x):
        return self <= _force_arg_to_set(x)

    def issuperset(self, x):
        return self >= _force_arg_to_set(x)

    def symmetric_difference(self, x):
        return self.__xor__(_force_arg_to_set(x))

    def union(self, *itrs):
        for itr in itrs:
            self = self.__or__(_force_arg_to_set(itr))
        return self


class FrozenSetBase(SetBase, AbcSet):
    def __ch_realize__(self):
        # We are going to have to hash all of our contents,
        # so just realize everything.
        return self.__ch_deep_realize__({})

    @assert_tracing(False)
    def __ch_deep_realize__(self, memo):
        contents = []
        for item in tracing_iter(self):
            contents.append(deep_realize(item, memo))
        # TODO: This fails to preserve the iteration order;
        # should we do something about that?:
        return frozenset(contents)

    def __ch_pytype__(self):
        return frozenset

    @classmethod
    def _from_iterable(cls, it):
        # overrides collections.abc.Set's version
        return LinearSet.check_unique_and_create(it)

    def __hash__(self):
        return hash(deep_realize(self))


class SingletonSet(FrozenSetBase):
    # Primarily this exists to avoid hashing values.
    # TODO: should we fold uses of this into LinearSet, below?

    def __init__(self, item):
        self._item = item

    def __contains__(self, x):
        return x == self._item

    def __iter__(self):
        yield self._item

    def __len__(self):
        return 1


class EmptySet(FrozenSetBase):
    def __contains__(self, x):
        if not is_hashable(x):
            raise TypeError
        return False

    def __iter__(self):
        return
        yield

    def __len__(self):
        return 0


class LinearSet(FrozenSetBase):
    # Primarily this exists to avoid hashing values.
    # Presumes that its arguments are already unique.

    def __init__(self, items: Iterable):
        self._items = items

    @staticmethod
    def check_unique_and_create(seq):
        accepted = []
        # duplicate detection:
        # (alternatively, we could defer using LazySetCombination)
        for item in seq:
            if not is_hashable(item):
                raise TypeError
            if item not in accepted:
                accepted.append(item)
        return LinearSet(accepted)

    def __contains__(self, x):
        if not is_hashable(x):
            raise TypeError
        for item in self._items:
            if x == item:
                return True
        return False

    def __iter__(self):
        for item in self._items:
            yield item

    def __len__(self):
        return len(self._items)


class LazySetCombination(FrozenSetBase):
    """
    Provide a view over two sets and a logical operation in-between.

    The view itself is an immutable set.

    >>> a = {2, 4,    6   }
    >>> b = {   4, 5, 6, 7}
    >>> s = LazySetCombination(lambda a,b: (a and b), a, b)
    >>> sorted(s)
    [4, 6]
    >>> a.add(5)
    >>> sorted(s)
    [4, 5, 6]
    """

    def __init__(self, op: Callable[[bool, bool], bool], a: Set, b: Set):
        self._op = op
        self._a = a
        self._b = b

    def __contains__(self, x):
        ina = self._a.__contains__(x)
        inb = self._b.__contains__(x)
        return self._op(ina, inb)

    def __iter__(self):
        op, a, b = self._op, self._a, self._b

        def afilter(a_item):
            return op(True, a_item in b)

        def bfilter(b_item):
            ina = b_item in a
            if ina:
                # We've already seen this item and would have returned it
                # while traversing a, if we were supposed to.
                return False
            return op(ina, True)

        return itertools.chain(filter(afilter, a), filter(bfilter, b))

    def __len__(self):
        return sum(1 for i in self.__iter__())


class ShellMutableSet(SetBase, AbcMutableSet):
    """
    Provide a mutable view over an immutable set.

    The mutating operations simply replace the underlying
    data structure entirely.
    This set also attempts to preserve insertion order of the set,
    assuming the underlying set(s) do so as well.
    """

    @assert_tracing(False)
    def __init__(self, inner: Iterable = EmptySet()):
        self._inner: Union[frozenset, FrozenSetBase]
        if isinstance(inner, FrozenSetBase):
            self._inner = inner
        elif isinstance(inner, frozenset):
            self._inner = LinearSet(inner)
        elif isinstance(inner, set):
            self._inner = LinearSet(frozenset(inner))
        elif is_iterable(inner):
            with ResumedTracing():
                self._inner = LinearSet.check_unique_and_create(inner)
        else:
            raise TypeError

    def __ch_realize__(self):
        # Deep realize contents because the real set will want to hash them:
        return set(map(deep_realize, tracing_iter(self)))

    def __ch_pytype__(self):
        return set

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        return smt_for_python_eq(self._inner, other_value)

    # methods that just defer to _inner
    def __contains__(self, x):
        return self._inner.__contains__(x)

    def __iter__(self):
        # TODO: replace _inner after iteration (to avoid recalculation of lazy sub-sets)
        return self._inner.__iter__()

    def __len__(self):
        return self._inner.__len__()

    def __le__(self, x):
        return self._inner.__le__(x)

    def __lt__(self, x):
        return self._inner.__lt__(x)

    def __eq__(self, x):
        with NoTracing():
            if isinstance(x, ShellMutableSet):
                x = x._inner
        return self._inner.__eq__(x)

    def __ne__(self, x):
        with NoTracing():
            if isinstance(x, ShellMutableSet):
                x = x._inner
        return self._inner.__ne__(x)

    def __gt__(self, x):
        return self._inner.__gt__(x)

    def __ge__(self, x):
        return self._inner.__ge__(x)

    def isdisjoint(self, x):
        return self._inner.isdisjoint(x)

    # mutation operations
    def add(self, x):
        if not is_hashable(x):
            raise TypeError(f"unhashable type: '{name_of_type(type(x))}'")
        self.__ior__(SingletonSet(x))

    def clear(self):
        self._inner = frozenset()

    def difference_update(self, x):
        self._inner = self._inner.difference(x)

    def discard(self, x):
        if not is_hashable(x):
            raise TypeError(f"unhashable type: '{name_of_type(type(x))}'")
        self.__isub__(SingletonSet(x))

    def intersection_update(self, x):
        self._inner = self._inner.intersection(x)

    def pop(self):
        if self:
            x = next(iter(self))
            self.remove(x)
            return x
        else:
            raise KeyError

    def remove(self, x):
        if x not in self:
            raise KeyError
        self.discard(x)

    def symmetric_difference_update(self, x):
        self._inner = self._inner.symmetric_difference(x)

    def update(self, *iterables):
        for itr in iterables:
            additions = _force_arg_to_set(itr)
            self._inner = LazySetCombination(operator.or_, self._inner, additions)

    def __or__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            return ShellMutableSet(
                LazySetCombination(operator.or_, self._inner, _force_arg_to_set(x))
            )

    __ror__ = __or__

    def __and__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            return ShellMutableSet(
                LazySetCombination(operator.and_, self._inner, _force_arg_to_set(x))
            )

    __rand__ = __and__

    def __xor__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            return ShellMutableSet(
                LazySetCombination(operator.xor, self._inner, _force_arg_to_set(x))
            )

    __rxor__ = __xor__

    def __sub__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            return ShellMutableSet(
                LazySetCombination(lambda x, y: x and not y, self._inner, x)
            )

    def __rsub__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            return ShellMutableSet(
                LazySetCombination(lambda x, y: y and not x, self._inner, x)
            )

    def __ior__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            self._inner = LazySetCombination(
                operator.or_, self._inner, _force_arg_to_set(x)
            )
            return self

    def __iand__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            self._inner = LazySetCombination(
                operator.and_, self._inner, _force_arg_to_set(x)
            )
            return self

    def __ixor__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            self._inner = LazySetCombination(
                operator.xor, self._inner, _force_arg_to_set(x)
            )
            return self

    def __isub__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            self._inner = LazySetCombination(
                lambda x, y: x and not y, self._inner, _force_arg_to_set(x)
            )
            return self
