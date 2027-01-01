import collections.abc
import copy
import functools
import itertools
import operator
from typing import (
    AbstractSet,
    Any,
    Callable,
    FrozenSet,
    Iterable,
    Iterator,
    Optional,
    Set,
    Type,
    Union,
)

from crosshair import smt
from crosshair.core import (
    SymbolicFactory,
    check_hashable,
    deep_realize,
    python_type,
    realize,
    register_patch,
    register_type,
    smt_for_python_eq,
    with_checked_self,
)
from crosshair.libimpl.builtinslib import (
    _SMT_INT_ZERO,
    ArraySplit,
    ArraySplits,
    SymbolicBool,
    SymbolicDictOrSet,
    make_concrete_or_symbolic,
    origin_of,
    smt_eq_agrees_with_python_eq,
    smt_to_ch_value,
    symbolic_python_eq,
)
from crosshair.libimpl.builtinslib.mappings import _MISSING
from crosshair.statespace import HeapRef, context_statespace, prefer_true
from crosshair.tracers import NoTracing, ResumedTracing, tracing_iter
from crosshair.util import (
    CrossHairInternal,
    CrossHairValue,
    IgnoreAttempt,
    ResizeCheckingIterator,
    assert_tracing,
    is_iterable,
    name_of_type,
)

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


def _reflected_result(left: object, result: Any) -> Any:
    """Give the result of a reflected operator the type of its left operand."""
    with NoTracing():
        left_type = python_type(left)
        if isinstance(result, ShellMutableSet):
            return result._inner if issubclass(left_type, frozenset) else result
        if isinstance(result, FrozenSetBase) and issubclass(left_type, set):
            return ShellMutableSet(result)
        return result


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

    def __rand__(self, x):
        return _reflected_result(x, self.__and__(x))

    def __ror__(self, x):
        return _reflected_result(x, self.__or__(x))

    def __rxor__(self, x):
        return _reflected_result(x, self.__xor__(x))

    def __sub__(self, x):
        if not isinstance(x, AbcSet):
            return NotImplemented
        return AbcSet.__sub__(self, x)

    def __rsub__(self, x):
        if not isinstance(x, AbcSet):
            return NotImplemented
        return _reflected_result(x, AbcSet.__rsub__(self, x))

    def copy(self):
        return copy.copy(self)

    def difference(self, *itrs):
        if not itrs:
            with NoTracing():
                return copy.copy(self)
        for itr in itrs:
            self = self.__sub__(_force_arg_to_set(itr))
        return self

    def intersection(self, *itrs):
        if not itrs:
            with NoTracing():
                return copy.copy(self)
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
        if not itrs:
            with NoTracing():
                return copy.copy(self)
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
        return x is self._item or x == self._item

    def __iter__(self):
        yield self._item

    def __len__(self):
        return 1


class EmptySet(FrozenSetBase):
    def __contains__(self, x):
        check_hashable(x)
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
            check_hashable(item)
            if item not in accepted:
                accepted.append(item)
        return LinearSet(accepted)

    def __contains__(self, x):
        check_hashable(x)
        for item in self._items:
            if x is item or x == item:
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


class LazySetUnion(FrozenSetBase):
    """An immutable view over a flat sequence of sets."""

    def __init__(self, a: AbcSet, b: AbcSet) -> None:
        left = a._parts if isinstance(a, LazySetUnion) else (a,)
        right = b._parts if isinstance(b, LazySetUnion) else (b,)
        self._parts: tuple[AbcSet, ...] = left if a is b else left + right

    def __contains__(self, x: Any) -> bool:
        return functools.reduce(
            operator.or_, (part.__contains__(x) for part in self._parts)
        )

    def __iter__(self) -> Iterator[Any]:
        previous: list[AbcSet] = []
        for part in self._parts:
            for item in part:
                if not any(item in other for other in previous):
                    yield item
            previous.append(part)

    def __len__(self) -> int:
        return sum(1 for _ in self)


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

    def __iter__(self) -> Iterator:
        # TODO: replace _inner after iteration (to avoid recalculation of lazy sub-sets)
        original = self._inner
        original_len: Optional[int] = None
        same_size = original

        def resized() -> bool:
            nonlocal original_len, same_size
            current = self._inner
            if current is same_size:
                return False
            if original_len is None:
                original_len = len(original)
            if len(current) != original_len:
                return True
            same_size = current
            return False

        return ResizeCheckingIterator(
            original.__iter__(), resized, "Set changed size during iteration"
        )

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
        check_hashable(x)
        self.__ior__(SingletonSet(x))

    def clear(self):
        self._inner = frozenset()

    def difference_update(self, x):
        self._inner = self._inner.difference(x)

    def discard(self, x):
        check_hashable(x)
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
            self._inner = LazySetUnion(self._inner, additions)

    def __or__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            return ShellMutableSet(LazySetUnion(self._inner, _force_arg_to_set(x)))

    def __and__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            return ShellMutableSet(
                LazySetCombination(operator.and_, self._inner, _force_arg_to_set(x))
            )

    def __xor__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            return ShellMutableSet(
                LazySetCombination(operator.xor, self._inner, _force_arg_to_set(x))
            )

    def __sub__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            return ShellMutableSet(
                LazySetCombination(
                    lambda x, y: x and not y, self._inner, _force_arg_to_set(x)
                )
            )

    def __rsub__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            difference = LazySetCombination(
                lambda x, y: y and not x, self._inner, _force_arg_to_set(x)
            )
            return _reflected_result(x, ShellMutableSet(difference))

    def __ior__(self, x):
        with NoTracing():
            if not isinstance(x, AbcSet):
                return NotImplemented
            self._inner = LazySetUnion(self._inner, _force_arg_to_set(x))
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


class SymbolicFrozenSet(SymbolicDictOrSet, FrozenSetBase):
    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type):
        if origin_of(typ) != frozenset:
            raise CrossHairInternal
        SymbolicDictOrSet.__init__(self, smtvar, typ)
        self.empty = smt.const_array(self.smt_key_sort, smt.false)
        space = context_statespace()
        space.add(
            smt.eq(smt.eq(self._arr(), self.empty), smt.eq(self._len(), _SMT_INT_ZERO))
        )
        space.defer_assumption("symbolic set is consistent", self._is_consistent)

    @assert_tracing(True)
    def _is_consistent(self) -> SymbolicBool:
        """
        Checks whether the set size is consistent with the SMT array size

        Realizes the size. (but not the values)
        """
        my_len = len(self)
        with NoTracing():
            target_len = 0
            space = context_statespace()
            comparison_smt_array = self.empty
            items = []
            while True:
                with ResumedTracing():
                    if target_len == my_len:
                        break
                item = smt.const(f"set_{target_len}_{space.uniq()}", self.smt_key_sort)
                items.append(item)
                comparison_smt_array = smt.store(comparison_smt_array, item, smt.true)
                target_len += 1
            if len(items) >= 2:
                space.add(smt.distinct(*items))
            return SymbolicBool(smt.eq(comparison_smt_array, self._arr()))

    def __ch_is_deeply_immutable__(self) -> bool:
        return True

    def __ch_realize__(self):
        return python_type(self)(map(realize, self))

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        ch_key_type = self.ch_key_type
        if ch_key_type is None or not smt_eq_agrees_with_python_eq(ch_key_type):
            return None
        if isinstance(other_value, SymbolicFrozenSet):
            if other_value.ch_key_type is not ch_key_type:
                return None
            (self_arr, self_len), (other_arr, other_len) = self.var, other_value.var
            return smt.and_(smt.eq(self_len, other_len), smt.eq(self_arr, other_arr))
        if type(other_value) not in (set, frozenset):
            return None
        otherlen = len(other_value)
        comparison_smt_array = self.empty
        for other_item in other_value:
            other_item_smt = ch_key_type._coerce_to_smt_sort(other_item)
            if other_item_smt is None:
                return None
            comparison_smt_array = smt.store(
                comparison_smt_array, other_item_smt, smt.true
            )
        return smt.and_(
            smt.eq(self._len(), smt.int_val(otherlen)),
            smt.eq(comparison_smt_array, self._arr()),
        )

    def __repr__(self):
        if self:
            return "frozenset({" + ", ".join(map(repr, self)) + "})"
        else:
            return "frozenset()"

    def __hash__(self):
        return deep_realize(self).__hash__()

    def __eq__(self, other):
        with NoTracing():
            symbolic_eq = symbolic_python_eq(self, other)
        if symbolic_eq is not None:
            return symbolic_eq
        if not isinstance(
            other, (set, frozenset, SymbolicFrozenSet, collections.abc.Set)
        ):
            return False
        # Manually check equality. Drive size from the (likely) concrete value 'other':
        if len(self) != len(other):
            return False
        # Then iterate on self (iteration will create a lot of good symbolic constraints):
        for item in self:
            # We iterate over other instead of just checking "if item in other:" because we
            # don't want to hash our symbolic item, which would materialize it.
            found = False
            for oitem in other:
                if item is oitem or item == oitem:
                    found = True
                    break
            if not found:
                return False
        return True

    def __init_var__(self, typ, varname):
        assert typ == self.python_type
        space = context_statespace()
        return (
            smt.const(
                varname + "_map" + space.uniq(),
                smt.array_sort(self.smt_key_sort, smt.bool_sort),
            ),
            smt.const(varname + "_len" + space.uniq(), smt.int_sort),
        )

    def __contains__(self, key):
        check_hashable(key)
        with NoTracing():
            if self.ch_key_type:
                k = self.ch_key_type._coerce_to_smt_sort(key)
            else:
                k = None
            if k is not None:
                present = smt.select(self._arr(), k)
                return SymbolicBool(present)
        # Fall back to standard equality and iteration
        for self_item in self:
            if self_item is key or self_item == key:
                return True
        return False

    def __iter__(self):
        with NoTracing():
            arr_var, len_var = self.var
            space = context_statespace()
            splits = space.extra(ArraySplits)
            idx = 0
            key_sort = self.smt_key_sort
            arr_sort = smt.array_sort(key_sort, smt.bool_sort)
            keys_on_heap = key_sort == HeapRef
            already_yielded = []
        while True:
            with NoTracing():
                split = splits.get(arr_var)
                if split is None:
                    if not SymbolicBool(smt.gt(len_var, smt.int_val(idx))).__bool__():
                        break
                    if space.choose_possible(
                        smt.eq(arr_var, self.empty), probability_true=0.0
                    ):
                        raise IgnoreAttempt("SymbolicFrozenSet in inconsistent state")
                    k = smt.const("k" + str(idx) + space.uniq(), key_sort)
                    remaining = smt.const(
                        "remaining" + str(idx) + space.uniq(), arr_sort
                    )
                    space.add(smt.eq(arr_var, smt.store(remaining, k, smt.true)))
                    # TODO: this seems like it won't work the same for heaprefs which can be distinct but equal:
                    space.add(smt.not_(smt.select(remaining, k)))
                    split = ArraySplit(k, remaining)
                    splits.record(arr_var, split)
                idx += 1
                ch_value = smt_to_ch_value(space, self.heap, split.key, self.key_pytype)
            if keys_on_heap:
                # need to confirm that we do not yield two keys that are __eq__
                for previous_value in already_yielded:
                    unequal = ch_value != previous_value
                    with NoTracing():
                        if not prefer_true(unequal):
                            raise IgnoreAttempt("Duplicate items in set")
                already_yielded.append(ch_value)
            yield ch_value
            arr_var = split.remaining
        with NoTracing():
            # In this conditional, we reconcile the parallel symbolic variables for length
            # and contents:
            if space.choose_possible(
                smt.distinct(arr_var, self.empty), probability_true=0.0
            ):
                raise IgnoreAttempt("SymbolicFrozenSet in inconsistent state")

    def _set_op(self, attr, other):
        # We need to check the type of other here, because builtin sets
        # do not accept iterable args (but the abc Set does)
        if isinstance(other, collections.abc.Set):
            return getattr(collections.abc.Set, attr)(self, other)
        else:
            raise TypeError

    # Hardwire some operations into abc methods
    # (SymbolicValue defaults these operations into
    # TypeErrors, but must appear first in the mro)
    def __ge__(self, other):
        return self._set_op("__ge__", other)

    def __gt__(self, other):
        return self._set_op("__gt__", other)

    def __le__(self, other):
        return self._set_op("__le__", other)

    def __lt__(self, other):
        return self._set_op("__lt__", other)

    def __and__(self, other):
        return self._set_op("__and__", other)

    def __or__(self, other):
        return self._set_op("__or__", other)

    def __xor__(self, other):
        return self._set_op("__xor__", other)

    def __sub__(self, other):
        return self._set_op("__sub__", other)


def make_set(creator: SymbolicFactory, *type_args) -> ShellMutableSet:
    if type_args:
        return ShellMutableSet(creator(FrozenSet.__getitem__(*type_args)))  # type: ignore
    else:
        return ShellMutableSet(creator(FrozenSet))


def _frozenset(itr=()) -> Union[set, LinearSet]:
    if isinstance(itr, set):
        return LinearSet(_force_arg_to_set(itr))
    else:
        return LinearSet.check_unique_and_create(itr)


def _set(itr=_MISSING) -> Union[set, ShellMutableSet]:
    with NoTracing():
        return ShellMutableSet() if itr is _MISSING else ShellMutableSet(itr)


def _frozenset_repr(self):
    if not isinstance(self, frozenset):
        raise TypeError
    if not self:
        return "frozenset()"
    contents = ", ".join(map(repr, self))
    return "frozenset({" + contents + "})"


def _set_repr(self):
    if not isinstance(self, set):
        raise TypeError
    if not self:
        return "set()"
    contents = ", ".join(map(repr, self))
    return "{" + contents + "}"


def _isdisjoint_without_hashing(self_type: Type[AbstractSet]) -> Callable:
    native_isdisjoint = self_type.isdisjoint

    def isdisjoint(self, other):
        with NoTracing():
            self_pytype = python_type(self)
            if not issubclass(self_pytype, self_type):
                raise TypeError(
                    f"descriptor 'isdisjoint' for '{self_type.__name__}' objects "
                    f"doesn't apply to a '{name_of_type(self_pytype)}' object"
                )
            both_native = type(self) is self_type and type(other) in (set, frozenset)
        if both_native:
            return native_isdisjoint(self, other)
        for item in other:
            if item in self:
                return False
        return True

    functools.update_wrapper(isdisjoint, native_isdisjoint)
    return isdisjoint


def make_registrations() -> None:
    register_type(set, make_set)
    register_type(frozenset, make_concrete_or_symbolic(SymbolicFrozenSet))
    register_patch(frozenset, _frozenset)
    register_patch(set, _set)

    # Patches on set/frozenset
    register_patch(set.__repr__, _set_repr)
    register_patch(frozenset.__repr__, _frozenset_repr)
    register_patch(set.copy, with_checked_self(set, "copy"))
    register_patch(frozenset.copy, with_checked_self(frozenset, "copy"))
    register_patch(set.pop, with_checked_self(set, "pop"))
    shared_method_names = (
        "difference",
        "intersection",
        "issubset",
        "issuperset",
        "symmetric_difference",
        "union",
    )
    set_method_names = (
        "add",
        "clear",
        "difference_update",
        "discard",
        "intersection_update",
        "remove",
        "symmetric_difference_update",
        "update",
    )
    for method_name in shared_method_names:
        register_patch(
            getattr(frozenset, method_name),
            with_checked_self(frozenset, method_name),
        )
        register_patch(getattr(set, method_name), with_checked_self(set, method_name))
    for method_name in set_method_names:
        register_patch(getattr(set, method_name), with_checked_self(set, method_name))
    set_like_type: Any
    for set_like_type in (set, frozenset, type({}.keys()), type({}.items())):
        register_patch(
            set_like_type.isdisjoint, _isdisjoint_without_hashing(set_like_type)
        )
