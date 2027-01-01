import collections.abc
from abc import abstractmethod
from collections.abc import Mapping
from reprlib import recursive_repr
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Iterator,
    List,
    MutableMapping,
    MutableSequence,
    Optional,
    Tuple,
    Type,
    Union,
)

from crosshair import smt
from crosshair.core import (
    SymbolicFactory,
    check_hashable,
    deep_realize,
    normalize_pytype,
    proxy_for_type,
    realize,
    register_patch,
    register_type,
    smt_for_python_eq,
    with_checked_self,
)
from crosshair.libimpl.builtinslib import (
    _MISSING,
    _SMT_INT_ZERO,
    ArraySplit,
    ArraySplits,
    AtomicSymbolicValue,
    ModelingDirector,
    SymbolicBool,
    SymbolicDictOrSet,
    possibly_missing,
    pytype_uses_heap,
    smt_eq_agrees_with_python_eq,
    smt_to_ch_value,
    symbolic_python_eq,
)
from crosshair.statespace import HeapRef, context_statespace
from crosshair.tracers import NoTracing, ResumedTracing, tracing_iter
from crosshair.util import (
    CrossHairInternal,
    EmulatesTypeAttributes,
    IgnoreAttempt,
    ResizeCheckingIterator,
    is_iterable,
    type_arg_of,
)


class DictViewBase(EmulatesTypeAttributes):
    """Shared behavior for views over a mapping that emulate the native dict views."""

    if TYPE_CHECKING:
        _mapping: Mapping

    @abstractmethod
    def _native_view(self, native_dict: dict) -> Any:
        """The native view of ``native_dict`` that this view emulates."""

    @abstractmethod
    def _element_for_key(self, key: Any) -> Any:
        """The element of this view that corresponds to ``key`` in the mapping."""

    def __ch_pytype__(self):
        return type(self._native_view({}))

    def __ch_realize__(self):
        return self._native_view(realize(self._mapping))

    def __ch_deep_realize__(self, memo):
        return self._native_view(deep_realize(self._mapping, memo))

    def __iter__(self) -> Iterator:
        return map(self._element_for_key, iter(self._mapping))

    def __reversed__(self) -> Iterator:
        return map(self._element_for_key, reversed(self._mapping))

    def __repr__(self):
        return f"{self.__class__.__name__}({list(self)!r})"

    @property
    def mapping(self) -> MappingProxyType:
        return MappingProxyType(self._mapping)


class dict_values(DictViewBase, collections.abc.ValuesView):
    def _native_view(self, native_dict: dict) -> Any:
        return native_dict.values()

    def _element_for_key(self, key: Any) -> Any:
        return self._mapping[key]


class dict_keys(DictViewBase, collections.abc.KeysView):
    def _native_view(self, native_dict: dict) -> Any:
        return native_dict.keys()

    def _element_for_key(self, key: Any) -> Any:
        return key


class dict_items(DictViewBase, collections.abc.ItemsView):
    def _native_view(self, native_dict: dict) -> Any:
        return native_dict.items()

    def _element_for_key(self, key: Any) -> Any:
        return (key, self._mapping[key])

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
    if TYPE_CHECKING:
        _size_delta: int

    def _resize_checked(self, keys: Iterator) -> Iterator:
        """
        Wrap ``keys``, an iterator over this mapping's keys, to raise ``RuntimeError``
        once the size of this mapping differs from its current size.
        """
        size_delta = self._size_delta
        return ResizeCheckingIterator(
            keys,
            lambda: self._size_delta != size_delta,
            "dictionary changed size during iteration",
        )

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
                if not (other_key is k or other_key == k):
                    continue
                if self_value is other_value or self_value == other_value:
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

    if TYPE_CHECKING:
        contents_: MutableSequence

    def __init__(self, contents: MutableSequence):
        """
        Initialize with (key, value) pairs.

        ``contents`` is assumed to not have duplicate keys.
        """
        self.contents_ = contents
        self._size_delta = 0

    def _index_of(self, key) -> Optional[int]:
        check_hashable(key)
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
            self._size_delta += 1
        else:
            self.contents_[idx] = (self.contents_[idx][0], value)

    def __delitem__(self, key):
        idx = self._index_of(key)
        if idx is None:
            raise KeyError
        del self.contents_[idx]
        self._size_delta -= 1

    def __iter__(self):
        return self._resize_checked(k for (k, v) in self.contents_)

    def __reversed__(self):
        return self._resize_checked(k for (k, v) in reversed(self.contents_))

    def __bool__(self):
        return (len(self.contents_) > 0).__bool__()

    def __len__(self):
        return self.contents_.__len__()

    def popitem(self):
        if not self.contents_:
            raise KeyError
        k, v = self.contents_.pop()
        self._size_delta -= 1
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
        self._appended = SimpleDict([])
        self._len = inner.__len__()
        self._size_delta = 0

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
        return self._resize_checked(self._reversed())

    def _reversed(self):
        yield from (k for k, _ in reversed(self._appended.contents_))
        deleted = self._deleted_keys()  # check against list to avoid hash
        for k in reversed(self._inner):
            if k not in deleted:
                yield k

    def __iter__(self):
        return self._resize_checked(self._keys())

    def _keys(self) -> Iterator:
        deleted = self._deleted_keys()  # check against list to avoid hash
        for k in self._inner:
            if k not in deleted:
                yield k
        yield from (k for k, _ in self._appended.contents_)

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
            self_v = self.get(k, _MISSING)
            if self_v is _MISSING or (self_v is not v and self_v != v):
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
        self._size_delta += 1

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
        self._size_delta -= 1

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


# TODO: rename to SymbolicImmutableMap (ShellMutableMap is the real symbolic `dict` class)
class SymbolicDict(SymbolicDictOrSet, collections.abc.Mapping):
    """An immutable symbolic dictionary."""

    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type):
        space = context_statespace()
        self.val_pytype = normalize_pytype(type_arg_of(typ, 1))
        val_ch_type = space.extra(ModelingDirector).get(self.val_pytype)
        if val_ch_type:
            self.ch_val_type: Optional[Type[AtomicSymbolicValue]] = val_ch_type
            self.smt_val_sort = self.ch_val_type._ch_smt_sort()
        else:
            self.ch_val_type = None
            self.smt_val_sort = HeapRef
            self.heap = space.heap
        SymbolicDictOrSet.__init__(self, smtvar, typ)
        arr_var = self._arr()
        len_var = self._len()
        maybe_val = possibly_missing(self.smt_val_sort)
        self.val_missing_checker = maybe_val.recognizers["missing"]
        self.val_constructor = maybe_val.constructors["present"]
        self.val_accessor = maybe_val.accessors["valueat"]
        self.empty = smt.const_array(
            self.smt_key_sort, smt.apply(maybe_val.constructors["missing"])
        )
        space.add(smt.eq(smt.eq(arr_var, self.empty), smt.eq(len_var, _SMT_INT_ZERO)))

        def dict_can_be_iterated():
            list(self.__iter__())
            return True

        space.defer_assumption(
            "dict iteration is consistent with items", dict_can_be_iterated
        )

    def __init_var__(self, typ, varname):
        assert typ == self.python_type
        arr_smt_sort = smt.array_sort(
            self.smt_key_sort, possibly_missing(self.smt_val_sort).sort
        )
        space = context_statespace()
        return (
            smt.const(varname + "_map" + space.uniq(), arr_smt_sort),
            smt.const(varname + "_len" + space.uniq(), smt.int_sort),
        )

    def _smt_for_python_eq(self, other_dict: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        ch_key_type, ch_val_type = self.ch_key_type, self.ch_val_type
        if (
            ch_key_type is None
            or ch_val_type is None
            or not smt_eq_agrees_with_python_eq(ch_key_type, ch_val_type)
        ):
            return None
        if isinstance(other_dict, SymbolicDict):
            if (other_dict.ch_key_type, other_dict.ch_val_type) != (
                ch_key_type,
                ch_val_type,
            ):
                return None
            (self_arr, self_len), (other_arr, other_len) = self.var, other_dict.var
            return smt.and_(smt.eq(self_len, other_len), smt.eq(self_arr, other_arr))
        if type(other_dict) is not dict:
            return None
        otherlen = len(other_dict)
        comparison_smt_array = self.empty
        for other_key, other_value in other_dict.items():
            other_key_smt = ch_key_type._coerce_to_smt_sort(other_key)
            other_value_smt = ch_val_type._coerce_to_smt_sort(other_value)
            if other_key_smt is None or other_value_smt is None:
                return None
            comparison_smt_array = smt.store(
                comparison_smt_array,
                other_key_smt,
                smt.apply(self.val_constructor, other_value_smt),
            )
        return smt.and_(
            smt.eq(self._len(), smt.int_val(otherlen)),
            smt.eq(comparison_smt_array, self._arr()),
        )

    def __eq__(self, other):
        with NoTracing():
            symbolic_eq = symbolic_python_eq(self, other)
        if symbolic_eq is not None:
            return symbolic_eq
        # Manually check equality. Drive the loop from the (likely) concrete value 'other':
        if not isinstance(other, collections.abc.Mapping):
            return False
        if len(self) != len(other):
            return False
        for k, v in other.items():
            self_v = self.get(k, _MISSING)
            if self_v is _MISSING or (self_v is not v and self_v != v):
                return False
        return True

    def __repr__(self):
        return str(dict(self.items()))
        # TODO: symbolic repr; something like this?:
        # itemiter = self.items()
        # with NoTracing():
        #     return "{" + ", ".join(f"{repr(deep_realize(k))}: {repr(deep_realize(v))}" for k, v in tracing_iter(itemiter)) + "}"

    # TODO: __contains__ could be implemented without any path forks

    def __getitem__(self, k):
        with NoTracing():
            smt_key = None
            if self.ch_key_type:
                smt_key = self.ch_key_type._coerce_to_smt_sort(k)
            if smt_key is None:
                # TODO: this class isn't used with heap-able keys any more I think.
                # So, remove?
                with ResumedTracing():
                    check_hashable(k)
                    for self_k in iter(self):
                        if self_k is k or self_k == k:
                            return self[self_k]
                raise KeyError
            possibly_missing = smt.select(self._arr(), smt_key)
            is_missing = smt.apply(self.val_missing_checker, possibly_missing)
            if SymbolicBool(is_missing).__bool__():
                raise KeyError
            if SymbolicBool(smt.eq(self._len(), _SMT_INT_ZERO)).__bool__():
                raise IgnoreAttempt("SymbolicDict in inconsistent state")
            return smt_to_ch_value(
                context_statespace(),
                self.heap,
                smt.apply(self.val_accessor, possibly_missing),
                self.val_pytype,
            )

    def __reversed__(self):
        return reversed(list(self))

    def __iter__(self):
        with NoTracing():
            arr_var, len_var = self.var
            space = context_statespace()
            splits = space.extra(ArraySplits)
            idx = 0
            key_sort = self.smt_key_sort
            arr_sort = smt.array_sort(
                key_sort, possibly_missing(self.smt_val_sort).sort
            )
            val_constructor = self.val_constructor
            val_sort = self.smt_val_sort
            is_missing = self.val_missing_checker
        while True:
            with NoTracing():
                split = splits.get(arr_var)
                if split is None:
                    if not SymbolicBool(smt.gt(len_var, smt.int_val(idx))).__bool__():
                        break
                    if space.choose_possible(
                        smt.eq(arr_var, self.empty), probability_true=0.0
                    ):
                        raise IgnoreAttempt("SymbolicDict in inconsistent state")
                    k = smt.const("k" + str(idx) + space.uniq(), key_sort)
                    v = smt.const("v" + str(idx) + space.uniq(), val_sort)
                    remaining = smt.const(
                        "remaining" + str(idx) + space.uniq(), arr_sort
                    )
                    space.add(
                        smt.eq(
                            arr_var,
                            smt.store(remaining, k, smt.apply(val_constructor, v)),
                        )
                    )
                    space.add(smt.apply(is_missing, smt.select(remaining, k)))
                    split = ArraySplit(k, remaining)
                    splits.record(arr_var, split)
                idx += 1
                yieldval = smt_to_ch_value(space, self.heap, split.key, self.key_pytype)
            yield yieldval
            arr_var = split.remaining
        with NoTracing():
            # In this conditional, we reconcile the parallel symbolic variables for
            # length and contents:
            if space.choose_possible(
                smt.distinct(arr_var, self.empty), probability_true=0.0
            ):
                raise IgnoreAttempt("SymbolicDict in inconsistent state")

    def copy(self):
        with NoTracing():
            return SymbolicDict(self.var, self.python_type)


def make_dictionary(creator: SymbolicFactory, key_type=Any, value_type=Any):
    space, varname = creator.space, creator.varname
    if pytype_uses_heap(key_type):
        kv = proxy_for_type(
            List[Tuple[key_type, value_type]],  # type: ignore
            varname + "items",
            allow_subtypes=False,
        )
        orig_kv = kv[:]

        def ensure_keys_are_unique() -> bool:
            return len(set(deep_realize(k) for k, _ in orig_kv)) == len(orig_kv)

        space.defer_assumption("dict keys are unique", ensure_keys_are_unique)
        return SimpleDict(kv)
    return ShellMutableMap(SymbolicDict(varname, creator.pytype))


def _dict(arg=_MISSING, /, **kwargs) -> ShellMutableMap:
    if isinstance(arg, Mapping):
        newdict = ShellMutableMap(SimpleDict(list(arg.items())))
    elif arg is _MISSING:
        newdict = ShellMutableMap(SimpleDict([]))
    elif is_iterable(arg):
        keys: List = []
        key_compares: List = []
        all_items: List = []
        for pair in arg:  # NOTE: `arg` can be an iterator; scan only once
            if len(pair) != 2:
                raise ValueError
            key, val = pair = tuple(pair)
            check_hashable(key)
            all_items.append(pair)
            key_compares.extend(key is k or key == k for k in keys)
            keys.append(key)
        if not any(key_compares):
            simpledict = SimpleDict(all_items)
        else:  # we have one or more key conflicts:
            simpledict = SimpleDict([])
            for key, val in all_items:
                simpledict[key] = val
        newdict = ShellMutableMap(simpledict)
    else:
        raise TypeError
    newdict.update(kwargs)
    return newdict


def to_builtin_dict(mapping: Mapping) -> dict:
    """Return a new builtin dict with the items of `mapping`, realizing its keys."""
    with NoTracing():
        is_dict = isinstance(mapping, dict)
        if is_dict:
            items: List[Tuple[Any, Any]] = list(dict.items(mapping))  # type: ignore
    if not is_dict:
        items = list(mapping.items())
    with NoTracing():
        return {realize(key): value for key, value in items}


@recursive_repr("{...}")
def _dict_repr(self):  # de-optimize
    if not isinstance(self, dict):
        raise TypeError
    contents = ", ".join([repr(k) + ": " + repr(v) for k, v in self.items()])
    return "{" + contents + "}"


def _dict_get(self: dict, key, default=None):
    # Special handling for when concrete dict might be indexed by a symbolic key:
    with NoTracing():
        # We might check for CrossHairValue, but we also want to cover cases where the
        # key is, for instance, a tuple with symbolic contents. Err on the side of
        # assuming the key is symbolic.
        if not isinstance(key, (int, float, str)):
            if not isinstance(self, dict):
                raise TypeError
            symbolic_self = SimpleDict(list(self.items()))
            with ResumedTracing():
                return symbolic_self.get(key, default)
    return dict.get(self, key, default)


def make_registrations() -> None:
    register_type(dict, make_dictionary)
    register_patch(dict, _dict)

    # Patches on dict
    register_patch(dict.__len__, with_checked_self(dict, "__len__"))
    register_patch(dict.__repr__, _dict_repr)
    register_patch(dict.copy, with_checked_self(dict, "copy"))
    register_patch(dict.items, with_checked_self(dict, "items"))
    register_patch(dict.keys, with_checked_self(dict, "keys"))
    # TODO: dict.update (concrete w/ symbolic argument), __getitem__, & more?
    register_patch(dict.get, with_checked_self(dict, "get", _dict_get))
    register_patch(dict.values, with_checked_self(dict, "values"))
    for method_name in ("clear", "pop", "popitem", "setdefault", "update"):
        register_patch(getattr(dict, method_name), with_checked_self(dict, method_name))
