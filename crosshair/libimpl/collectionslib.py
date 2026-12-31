import collections
import itertools
import sys
from typing import (
    Any,
    Callable,
    Dict,
    Generic,
    Iterable,
    Iterator,
    KeysView,
    List,
    Optional,
    Set,
    Tuple,
    TypeVar,
    Union,
    ValuesView,
)

from crosshair import register_type
from crosshair.core import realize
from crosshair.libimpl.builtinslib.mappings import ShellMutableMap, SimpleDict
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import CrossHairValue, is_iterable, name_of_type

T = TypeVar("T")


def _deque_contents(value: object) -> Optional[list]:
    """The items of a (symbolic or concrete) deque, or None for a non-deque."""
    with NoTracing():
        if isinstance(value, ListBasedDeque):
            return value._contents
        if not isinstance(value, collections.deque):
            return None
    return list(value)


class ListBasedDeque(collections.abc.MutableSequence, CrossHairValue, Generic[T]):
    def __init__(self, contents: List[T], maxlen: Optional[int] = None):
        self._contents = contents
        self._maxlen = maxlen
        self._resize_count = 0

    def __ch_pytype__(self):
        return collections.deque

    def __ch_realize__(self):
        with ResumedTracing():
            return collections.deque(self._contents, maxlen=realize(self._maxlen))

    def __add__(self, other):
        if not isinstance(other, collections.deque):
            with NoTracing():
                reflected = None
                if not isinstance(other, CrossHairValue):
                    reflected = getattr(type(other), "__radd__", None)
            if reflected is not None:
                result = reflected(other, self)
                if result is not NotImplemented:
                    return result
            raise TypeError(
                f'can only concatenate deque (not "{name_of_type(type(other))}")'
                " to deque"
            )
        ret = self.copy()
        ret.extend(other)
        return ret

    def __eq__(self, other: object) -> bool:
        other_contents = _deque_contents(other)
        if other_contents is None:
            return NotImplemented
        return self._contents == other_contents

    def __lt__(self, other: object) -> bool:
        other_contents = _deque_contents(other)
        if other_contents is None:
            return NotImplemented
        return self._contents < other_contents

    def __le__(self, other: object) -> bool:
        other_contents = _deque_contents(other)
        if other_contents is None:
            return NotImplemented
        return self._contents <= other_contents

    def __gt__(self, other: object) -> bool:
        other_contents = _deque_contents(other)
        if other_contents is None:
            return NotImplemented
        return self._contents > other_contents

    def __ge__(self, other: object) -> bool:
        other_contents = _deque_contents(other)
        if other_contents is None:
            return NotImplemented
        return self._contents >= other_contents

    def __len__(self) -> int:
        return len(self._contents)

    def __iter__(self) -> Iterator[T]:
        return self._items_at(itertools.count(), self._resize_count)

    def __reversed__(self) -> Iterator[T]:
        indices = range(len(self._contents) - 1, -1, -1)
        return self._items_at(indices, self._resize_count)

    def _items_at(self, indices: Iterable[int], resize_count: int) -> Iterator[T]:
        """
        Yield the current item at each index, stopping at the first invalid index.

        Raises ``RuntimeError`` if ``_resize_count`` is not ``resize_count`` when the
        next item is requested.
        """
        for index in indices:
            if self._resize_count != resize_count:
                raise RuntimeError("deque mutated during iteration")
            try:
                item = self._contents[index]
            except IndexError:
                return
            yield item

    def __mul__(self, count: int) -> "ListBasedDeque[T]":
        if not isinstance(count, int):
            raise TypeError(
                "can't multiply sequence by non-int of type"
                f" '{name_of_type(type(count))}'"
            )
        ret: ListBasedDeque[T] = ListBasedDeque([], self._maxlen)
        for _ in range(count):
            ret.extend(self._contents)
        return ret

    __rmul__ = __mul__

    def __imul__(self, count: int) -> "ListBasedDeque[T]":
        product = self * count
        if count != 1 and self._contents:
            self._resize_count += 1
        self._contents = product._contents
        return self

    def __repr__(self) -> str:
        return repr(realize(self))

    def __getitem__(self, k):
        if isinstance(k, slice):  # slicing isn't supported on deque
            raise TypeError
        try:
            return self._contents.__getitem__(k)
        except IndexError:
            raise IndexError("deque index out of range") from None

    def __setitem__(self, k, v):
        if isinstance(k, slice):  # slicing isn't supported on deque
            raise TypeError
        return self._contents.__setitem__(k, v)

    def __delitem__(self, k):
        if isinstance(k, slice):  # slicing isn't supported on deque
            raise TypeError
        self._contents.__delitem__(k)
        self._resize_count += 1

    def _has_room(self) -> bool:
        maxlen = self._maxlen
        return maxlen is None or len(self._contents) < maxlen

    def appendleft(self, item: T) -> None:
        self._resize_count += 1
        if self._has_room():
            self._contents = [item] + self._contents
        else:
            del self._contents[-1]
            self._contents = [item] + self._contents

    def append(self, item: T) -> None:
        self._resize_count += 1
        if self._has_room():
            self._contents = self._contents + [item]
        else:
            del self._contents[0]
            self._contents = self._contents + [item]

    def clear(self) -> None:
        if self._contents:
            self._resize_count += 1
        self._contents = []

    def copy(self):
        return ListBasedDeque(self._contents[:], self._maxlen)

    def __copy__(self) -> "ListBasedDeque[T]":
        with ResumedTracing():
            return self.copy()

    def count(self, item: T) -> int:
        c = 0
        for i in self._contents:
            if i == item:
                c += 1
        return c

    def extend(self, items: Iterable[T]) -> None:
        if not is_iterable(items):
            raise TypeError
        new_items = list(items)
        if new_items:
            self._resize_count += 1
        self._contents += new_items

    def extendleft(self, items: Iterable[T]) -> None:
        if not is_iterable(items):
            raise TypeError
        prefix = list(items)
        prefix.reverse()
        if prefix:
            self._resize_count += 1
        self._contents = prefix + self._contents

    def index(self, item: T, *bounds) -> int:
        try:
            return self._contents.index(item, *bounds)
        except ValueError as exc:
            if sys.version_info >= (3, 14):
                exc.args = ("deque.index(x): x not in deque",)
            elif exc.args:
                exc.args = (exc.args[0].replace(" in list", " in deque"),)
            raise

    def insert(self, index: int, item: T) -> None:
        self._contents.insert(index, item)
        self._resize_count += 1

    def pop(self) -> T:  # type: ignore
        try:
            x = self._contents[-1]
        except IndexError:
            raise IndexError("pop from an empty deque") from None
        del self._contents[-1]
        self._resize_count += 1
        return x

    def popleft(self) -> T:
        try:
            x = self._contents[0]
        except IndexError:
            raise IndexError("pop from an empty deque") from None
        del self._contents[0]
        self._resize_count += 1
        return x

    def remove(self, item: T) -> None:
        self._contents.remove(item)
        self._resize_count += 1

    def reverse(self) -> None:
        self._contents.reverse()

    def rotate(self, n: int = 1) -> None:
        if len(self._contents) <= 1:
            return
        self._resize_count += 1
        if n % len(self._contents) == 0:
            return
        self._contents = (
            self._contents[-n % len(self._contents) :]
            + self._contents[: -n % len(self._contents)]
        )

    @property
    def maxlen(self) -> Optional[int]:
        return self._maxlen


class PureDefaultDict(collections.abc.MutableMapping, CrossHairValue):
    def __init__(self, factory, internal):
        self.default_factory = factory
        self._internal = internal

    def __ch_pytype__(self):
        return collections.defaultdict

    def __ch_realize__(self):
        with ResumedTracing():
            return collections.defaultdict(self.default_factory, self._internal)

    def __getitem__(self, k):
        try:
            return self._internal.__getitem__(k)
        except KeyError:
            return self.__missing__(k)

    def __setitem__(self, k, v):
        return self._internal.__setitem__(k, v)

    def __delitem__(self, k):
        return self._internal.__delitem__(k)

    def __iter__(self):
        return self._internal.__iter__()

    def __reversed__(self) -> Iterator:
        return reversed(self._internal)

    def __or__(self, other: object) -> "PureDefaultDict":
        if not isinstance(other, dict):
            return NotImplemented
        ret = self.copy()
        ret.update(other)
        return ret

    def __ror__(self, other: object) -> "PureDefaultDict":
        if not isinstance(other, dict):
            return NotImplemented
        if isinstance(other, collections.defaultdict):
            factory = other.default_factory
        else:
            factory = self.default_factory
        items = ShellMutableMap(SimpleDict(list(other.items())))
        ret = PureDefaultDict(factory, items)
        ret.update(self)
        return ret

    def __ior__(self, other: object) -> "PureDefaultDict":
        self.update(other)  # type: ignore
        return self

    def __len__(self):
        return self._internal.__len__()

    def __contains__(self, k):
        return self._internal.__contains__(k)

    def copy(self) -> "PureDefaultDict":
        return PureDefaultDict(self.default_factory, self._internal.copy())

    def __copy__(self) -> "PureDefaultDict":
        with ResumedTracing():
            return self.copy()

    @staticmethod
    def fromkeys(iterable: Iterable, value: Any = None, /) -> dict:
        return collections.defaultdict.fromkeys(iterable, value)

    def get(self, k, default=None):
        return self._internal.get(k, default)

    def pop(self, k, *default):
        return self._internal.pop(k, *default)

    def popitem(self):
        return self._internal.popitem()

    def setdefault(self, k, default=None):
        return self._internal.setdefault(k, default)

    def __repr__(self):
        return "defaultdict({!r}, {!r})".format(self.default_factory, self._internal)

    def __missing__(self, k):
        if self.default_factory is None:
            raise KeyError(k)
        value = self.default_factory()
        self._internal[k] = value
        return value


def make_registrations():
    register_type(
        collections.defaultdict,
        lambda p, kt=Any, vt=Any: PureDefaultDict(
            p(Optional[Callable[[], vt]], "_initalizer"), p(Dict[kt, vt])
        ),
    )  # type: ignore
    register_type(
        collections.ChainMap,
        lambda p, kt=Any, vt=Any: collections.ChainMap(*p(Tuple[Dict[kt, vt], ...])),
    )  # type: ignore
    register_type(collections.abc.Mapping, lambda p, kt=Any, vt=Any: p(Dict[kt, vt]))  # type: ignore
    register_type(
        collections.abc.MutableMapping, lambda p, kt=Any, vt=Any: p(Dict[kt, vt])
    )  # type: ignore

    def _make_ordered_dict(p, kt=Any, vt=Any):
        d = p(Dict[kt, vt])
        with ResumedTracing():
            return collections.OrderedDict(d)

    def _make_counter(p, t=Any):
        d = p(Dict[t, int])
        with ResumedTracing():
            return collections.Counter(d)

    register_type(
        collections.OrderedDict,
        _make_ordered_dict,
    )  # type: ignore
    # TODO: This implementation of Counter probably over-realizes the symbolic map it is given:
    register_type(collections.Counter, _make_counter)  # type: ignore
    # TODO: MappingView is missing
    register_type(
        collections.abc.ItemsView,
        lambda p, k=Any, v=Any: p(Dict.__getitem__((k, v))).items(),
    )
    register_type(
        collections.abc.MappingView,
        lambda p, t=Any: p(
            Union[
                KeysView.__getitem__((t,)),
                ValuesView.__getitem__((t,)),
            ]
        ),
    )
    register_type(
        collections.abc.KeysView, lambda p, t=Any: p(Dict.__getitem__((t, Any))).keys()
    )
    register_type(
        collections.abc.ValuesView,
        lambda p, t=Any: p(Dict.__getitem__((Any, t))).values(),
    )

    register_type(collections.abc.Container, lambda p, t=Any: p(Tuple[t, ...]))
    register_type(collections.abc.Collection, lambda p, t=Any: p(Tuple[t, ...]))

    register_type(collections.deque, lambda p, t=Any: ListBasedDeque(p(List[t])))  # type: ignore

    register_type(collections.abc.Iterable, lambda p, t=Any: p(Tuple[t, ...]))
    register_type(collections.abc.Iterator, lambda p, t=Any: iter(p(Iterable[t])))  # type: ignore

    register_type(collections.abc.MutableSequence, lambda p, t=Any: p(List[t]))  # type: ignore
    register_type(collections.abc.Reversible, lambda p, t=Any: p(Tuple[t, ...]))
    register_type(collections.abc.Sequence, lambda p, t=Any: p(Tuple[t, ...]))
    register_type(collections.abc.Sized, lambda p, t=Any: p(Tuple[t, ...]))

    register_type(collections.abc.MutableSet, lambda p, t=Any: p(Set[t]))  # type: ignore

    if sys.version_info < (3, 14):
        register_type(collections.abc.ByteString, lambda p: p(bytes))
    if sys.version_info >= (3, 12):
        register_type(collections.abc.Buffer, lambda p: p(bytes))
    register_type(collections.abc.Hashable, lambda p: p(int))
