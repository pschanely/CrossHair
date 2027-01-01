import copy
import functools
import operator
from abc import ABC, abstractmethod
from typing import Dict, FrozenSet, Set, Union

import pytest

from crosshair import type_repo
from crosshair.core import (
    analyze_function,
    deep_realize,
    pin_to,
    proxy_for_type,
    realize,
    run_checkables,
    standalone_statespace,
)
from crosshair.libimpl.builtinslib import smt_not
from crosshair.libimpl.builtinslib.sets import (
    LazySetCombination,
    ShellMutableSet,
    SingletonSet,
)
from crosshair.options import AnalysisOptionSet
from crosshair.statespace import (
    CANNOT_CONFIRM,
    CONFIRMED,
    POST_FAIL,
    MessageType,
    StateSpace,
)
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing


class AbstractBase(ABC):
    @abstractmethod
    def do(self):
        pass


class ConcreteSubclass(AbstractBase):
    def do(self):
        pass


# Type repo doesn't load crosshair classes by default; load manually:
type_repo._add_class(AbstractBase)
type_repo._add_class(ConcreteSubclass)


def test_LazySetCombination_xor() -> None:
    a = {2, 4, 6}
    b = {4, 5, 6, 7}
    s = LazySetCombination(operator.xor, a, b)
    assert s == {2, 5, 7}
    assert 4 not in s
    assert 5 in s


def test_ShellMutableSet_deepcopy() -> None:
    ls = ["0", "1", "2", "3"]
    shell = ShellMutableSet(ls)
    # deep_realize(shell)
    copy.deepcopy(shell)


def test_SingletonSet_arg_types() -> None:
    s = SingletonSet(42)
    with pytest.raises(TypeError):
        s | [3, 5]
    with pytest.raises(TypeError):
        [3, 5] ^ s  # type: ignore
    with pytest.raises(TypeError):
        s - [3, 5]


def test_ShellMutableSet_members() -> None:
    shell = ShellMutableSet([6, 4, 8, 2])
    assert shell == shell
    assert shell == {2, 4, 6, 8}
    shell.pop()
    assert list(shell) == [4, 8, 2]
    shell.add(0)
    assert list(shell) == [4, 8, 2, 0]
    shell.clear()
    assert list(shell) == []


def test_ShellMutableSet_many_adds():
    shell = ShellMutableSet([0])
    snapshot = shell.copy()
    for i in range(1, 1201):
        shell.add(i)
    shell.add(300)
    assert 1200 in shell
    assert -1 not in shell
    assert len(shell) == 1201
    assert list(shell) == list(range(1201))
    assert list(snapshot) == [0]


def test_ShellMutableSet_union_snapshots():
    shell = ShellMutableSet([1, 2])
    shell.add(3)
    snapshot = shell.copy()
    shell.update([2, 4], [4, 5])
    combined = shell | snapshot
    shell.add(6)
    assert list(snapshot) == [1, 2, 3]
    assert list(combined) == [1, 2, 3, 4, 5]
    assert list(shell) == [1, 2, 3, 4, 5, 6]
    for _ in range(30):
        shell |= shell
    assert list(shell) == [1, 2, 3, 4, 5, 6]


def test_set_adds_symbolic_membership(space):
    x = proxy_for_type(int, "x")
    y = proxy_for_type(int, "y")
    shell = ShellMutableSet([0])
    with ResumedTracing():
        shell.add(x)
        shell.add(y)
        assert space.is_possible(x == y)
        assert space.is_possible(x != y)
        assert not space.is_possible(smt_not(shell.__contains__(x)))
        assert not space.is_possible(smt_not(shell.__contains__(y)))


def test_ShellMutableSet_comparisons() -> None:
    # Truths
    assert ShellMutableSet([2, 4]) >= {2, 4}
    assert ShellMutableSet([2, 4]) < {2, 3, 4}
    assert ShellMutableSet([2, 4]) == {4, 2}
    assert ShellMutableSet([2, 4]) != {}
    assert ShellMutableSet([2, 4]).isdisjoint({1, 3, 5})
    # Falsehoods
    assert not (ShellMutableSet([2, 4]) > {2, 4})
    assert not (ShellMutableSet([2, 4]) <= {4, 5})
    assert not (ShellMutableSet([2, 4]).isdisjoint({1, 4, 5}))


def test_ShellMutableSet_operators() -> None:
    shell = ShellMutableSet([2, 4])
    shell = shell | {6}
    assert len(shell) == 3
    assert list(shell) == [2, 4, 6]
    shell = shell & {2, 6, 8}
    assert list(shell) == [2, 6]
    shell = shell ^ {0, 2, 4, 6}
    assert list(shell) == [0, 4]
    shell = shell - {0, 1}
    assert list(shell) == [4]
    shell = {3, 4, 5} - shell  # type: ignore
    assert isinstance(shell, ShellMutableSet)
    assert list(shell) == [3, 5]


def test_ShellMutableSet_mutating_operators() -> None:
    shell = ShellMutableSet([2, 4])
    shell |= {6}
    assert list(shell) == [2, 4, 6]
    shell &= {2, 6, 8}
    assert list(shell) == [2, 6]
    shell ^= {0, 2, 4, 6}
    assert list(shell) == [0, 4]
    shell -= {0, 1}
    assert list(shell) == [4]


def test_ShellMutableSet_errors() -> None:
    with pytest.raises(KeyError):
        ShellMutableSet([2]).remove(3)
    with pytest.raises(KeyError):
        ShellMutableSet([]).pop()
    with pytest.raises(TypeError):
        ShellMutableSet(4)  # type: ignore


@pytest.mark.smoke
def test_set_basic_fail() -> None:
    def f(a: Set[int], k: int) -> None:
        """
        pre: len(a) <= 2
        post[a]: k+1 in a
        """
        a.add(k)

    check_states(f, POST_FAIL)


def test_set_basic_ok(space) -> None:
    a = proxy_for_type(Set[int], "a")
    k = proxy_for_type(int, "k")
    with ResumedTracing():
        a.add(k)
        assert not space.is_possible(smt_not(k in a))


def test_set_union_fail() -> None:
    def f(a: Set[str], b: Set[str]) -> Set[str]:
        """
        pre: len(a) == len(b) == 1  # (just for test performance)
        post: all(((i in a) and (i in b)) for i in _)
        """
        return a | b

    check_states(f, POST_FAIL)


def test_set_union_ok() -> None:
    def f(a: Set[str], b: Set[str]) -> Set[str]:
        """
        post: all(((i in a) or (i in b)) for i in _)
        """
        return a | b

    check_states(f, CANNOT_CONFIRM)


def test_set_methods_via_type(space):
    a = proxy_for_type(Set[int], "a")
    b = proxy_for_type(Set[int], "b")
    c = proxy_for_type(Set[int], "c")
    with ResumedTracing():
        space.add(len(a) == 0)
        space.add(len(b) == 0)
        space.add(len(c) == 0)
        set.add(a, 1)
        set.update(a, {4})
        b.add(2)
        c.add(3)
        assert realize(set.union(a, b)) == {1, 2, 4}
        assert realize(functools.reduce(set.union, [a, b, c])) == {1, 2, 3, 4}
        assert realize(set.difference(a, {1})) == {4}
        assert realize(set.issubset(b, {2, 9})) is True
        set.discard(a, 4)
        set.remove(a, 1)
        assert realize(a) == set()
        set.add(a, 5)
        set.clear(a)
        assert realize(a) == set()
        assert set.union({1}, b) == {1, 2}
        assert functools.reduce(set.union, [{1}, {2}, {3}]) == {1, 2, 3}


def test_frozenset_union_via_type(space):
    x = proxy_for_type(int, "x")
    y = proxy_for_type(int, "y")
    a = proxy_for_type(FrozenSet[int], "a")
    with ResumedTracing():
        space.add(x == 1)
        space.add(y == 2)
        space.add(len(a) == 0)
        left = frozenset([x])
        right = frozenset([y])
        assert realize(frozenset.union(left, right)) == frozenset({1, 2})
        assert realize(frozenset.intersection(left, right)) == frozenset()
        assert realize(frozenset.union(a, left)) == frozenset({1})
        assert realize(frozenset.difference(left, right)) == frozenset({1})
        assert frozenset.union(frozenset({1}), frozenset({2})) == frozenset({1, 2})


def test_set_contains_different_but_equivalent() -> None:
    def f(s: Set[Union[int, str]]) -> str:
        """
        pre: "foobar" in s
        post: (_ + "bar") in s
        """
        return "foo"

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.parametrize(
    "concrete",
    [{12345, 67890}, frozenset([12345, 67890]), {12345: 0, 67890: 0}.keys()],
)
def test_concrete_set_isdisjoint_with_symbolic(concrete) -> None:
    def f(s: Set[int]) -> bool:
        """
        post: _
        """
        return concrete.isdisjoint(s)

    check_states(f, POST_FAIL)


def test_concrete_dict_items_isdisjoint_with_symbolic() -> None:
    items = {12345: 6, 67890: 8}.items()

    def f(d: Dict[int, int]) -> bool:
        """
        post: _
        """
        return items.isdisjoint(d.items())

    check_states(f, POST_FAIL)


def test_concrete_set_isdisjoint_errors_like_native(space):
    with ResumedTracing():
        with pytest.raises(TypeError):
            {1}.isdisjoint([[]])
        with pytest.raises(TypeError):
            {1}.isdisjoint(42)


def test_set_subset_compare_ok(space) -> None:
    s1 = proxy_for_type(Set[int], "s1")
    s2 = proxy_for_type(Set[int], "s2")
    with ResumedTracing():
        pin_to(s1, {0, 1})
        pin_to(s2, {2})
        assert not (s1 >= s2)


@pytest.mark.parametrize("right_type", [Set[int], FrozenSet[int]])
@pytest.mark.parametrize("left", [{1, 5}, frozenset({1, 5})], ids=["set", "frozenset"])
@pytest.mark.parametrize(
    "op", [operator.and_, operator.or_, operator.sub, operator.xor]
)
def test_set_operator_result_has_type_of_real_left_operand(
    space, op, left, right_type
) -> None:
    right = proxy_for_type(right_type, "right")
    with ResumedTracing():
        space.add(right == {1, 2})
        result = op(left, right)
        result_type = type(result)
    expected = op(left, {1, 2})
    assert result_type is type(expected)
    assert realize(result) == expected


def test_set_sub_copies_real_right_operand(space) -> None:
    left = proxy_for_type(Set[int], "left")
    right = {1, 2, 3}
    with ResumedTracing():
        space.add(left == {2, 4})
        result = left - right
    right.discard(2)
    right.add(4)
    assert realize(result) == {4}


def test_set_rsub_copies_real_left_operand(space) -> None:
    left = {1, 2, 3}
    right = proxy_for_type(Set[int], "right")
    with ResumedTracing():
        space.add(right == {2, 4})
        result = left - right
    left.add(99)
    assert realize(result) == {1, 3}


def test_set_numeric_promotion(space: StateSpace) -> None:
    b = proxy_for_type(bool, "b")
    s = proxy_for_type(Set[int], "s")
    with ResumedTracing():
        space.add(b)
        space.add(len(s) == 1)
        space.add(s.__contains__(1))
        assert b in s


def test_set_isinstance_check(space: StateSpace) -> None:
    s = proxy_for_type(Set[object], "s")
    with ResumedTracing():
        assert isinstance(s, set)


def test_frozenset___eq__(space):
    fs = proxy_for_type(Set[FrozenSet[int]], "fs")
    with ResumedTracing():
        space.add(len(fs) == 1)
        space.add(len(next(iter(fs))) == 0)
        linearset = set([frozenset()])
        iseq = realize(fs == linearset)
    assert iseq is True


def test_set___eq__() -> None:
    def f(a: Set[FrozenSet[int]]) -> object:
        """
        pre: a == {frozenset({7}), frozenset({42})}
        post: _ in ('{frozenset({7}), frozenset({42})}', '{frozenset({42}), frozenset({7})}')
        """
        return repr(a)

    check_states(
        f,
        MessageType.CONFIRMED,
        AnalysisOptionSet(per_path_timeout=10, per_condition_timeout=10),
    )


def test_frozenset___repr__symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = frozenset([x])
        assert repr(container) == "frozenset({4})"


def test_set___repr__symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = {x}
        assert repr(container) == "{4}"


def test_set_copy(space):
    x = proxy_for_type(Set[int], "x")
    with ResumedTracing():
        space.add(len(x) == 1)
        y, z = copy.deepcopy((x, x))
        assert not space.is_possible(len(y) != 1)
        assert not space.is_possible(list(x)[0] != list(y)[0])


def test_set_no_duplicates(space) -> None:
    s = proxy_for_type(Set[int], "s")
    with ResumedTracing():
        space.add(len(s) == 2)
        i = iter(s)
        x = next(i)
        y = next(i)
        assert not space.is_possible(x == y)


def test_set_additions_to_concrete() -> None:
    class F:
        set_type = set

    def f(self: F, x: int) -> Set[int]:
        """
        post: _ != set([1234])
        """
        return self.set_type([x, x])

    check_states(f, POST_FAIL)


def test_frozenset_realize():
    with standalone_statespace as space:
        with NoTracing():
            x = proxy_for_type(FrozenSet[int], "x")
            y = realize(x)
            assert type(y) is frozenset
        assert type(x) is frozenset


def test_frozenset_covariance():
    with standalone_statespace as space:
        frozen_set = proxy_for_type(FrozenSet[AbstractBase], "x")
        space.add(frozen_set.__len__() == 1)
        with NoTracing():
            assert isinstance(next(iter(frozen_set)), ConcreteSubclass)


def test_set_invariance():
    # `set` is invariant, but that doesn't mean it cannot contain subclasses -
    # it just means that something *typed* as a subclass container cannot be
    # assigned to a superclass container.
    # Therefore, CrossHair should happily create set contents using subclasses:
    with standalone_statespace as space:
        mutable_set = proxy_for_type(Set[AbstractBase], "x")
        space.add(mutable_set.__len__() == 1)
        with NoTracing():
            assert isinstance(next(iter(mutable_set)), ConcreteSubclass)


def test_set_realize():
    with standalone_statespace as space:
        with NoTracing():
            x = proxy_for_type(Set[str], "x")
            assert type(x) is not set
            y = realize(x)
            assert type(y) is set
        assert type(x) is set


def test_set_iter_partial():
    with standalone_statespace as space:
        with NoTracing():
            x = proxy_for_type(Set[int], "x")
        space.add(x.__len__() == 2)
        itr = iter(x)
        first = next(itr)


def test_set_containment_check_without_iteration():
    with standalone_statespace as space:
        x = proxy_for_type(FrozenSet[int], "x")
        with ResumedTracing():
            space.add(len(x) == 1)
            assert space.is_possible(x._is_consistent())
            space.add(x.__contains__(42))
            assert space.is_possible(x._is_consistent())
            space.add(x.__contains__(10))
            assert not space.is_possible(x._is_consistent())


def test_set_independence(space):
    with ResumedTracing():
        s = set()
        copy = set(s)
        s |= s
        assert not (s != copy)


def test_frozenset___or__(space):
    x = proxy_for_type(int, "x")
    y = proxy_for_type(int, "y")
    with ResumedTracing():
        space.add(x != y)
        s1 = frozenset([x])
        s2 = frozenset([y])
        assert len(s1 | s2) == 2


@pytest.mark.parametrize("typ", [Set[int], FrozenSet[int]])
@pytest.mark.parametrize("method", ["union", "intersection", "difference"])
def test_set_methods_without_arguments_return_new_object(space, method, typ):
    s = proxy_for_type(typ, "s")
    with ResumedTracing():
        space.add(s == {1, 2})
        result = getattr(s, method)()
        assert result is not s
        assert result == {1, 2}


@pytest.mark.parametrize(
    "operation",
    [
        frozenset,
        lambda s: s - {9},
        lambda s: s.union(),
        lambda s: s.intersection(),
        lambda s: s.difference(),
    ],
    ids=["frozenset", "sub", "union", "intersection", "difference"],
)
def test_set_result_ignores_later_changes(space, operation):
    s = proxy_for_type(Set[int], "s")
    with ResumedTracing():
        space.add(s == {1, 2})
        result = operation(s)
        s.add(3)
        s.discard(1)
        assert result == {1, 2}
        assert s == {2, 3}


def test_frozenset_of_real_set_ignores_later_changes(space):
    s = {1, 2}
    with ResumedTracing():
        result = frozenset(s)
        s.add(3)
        assert result == {1, 2}


def test_set_union_without_arguments_is_a_copy(space):
    s = proxy_for_type(Set[int], "s")
    with ResumedTracing():
        space.add(s == {1, 2})
        s.union().add(3)
        assert s == {1, 2}


@pytest.mark.parametrize("make_other", [set, lambda s: s], ids=["symbolic", "real"])
def test_set_difference_ignores_later_operand_changes(space, make_other):
    s = proxy_for_type(Set[int], "s")
    real = {2, 3}
    with ResumedTracing():
        space.add(s == {1, 2})
        other = make_other(real)
        left_result = s - other
        right_result = other - s
        other.discard(2)
        other.add(4)
        s.add(3)
        assert left_result == {1}
        assert right_result == {3}


def test_set_difference_before_operand_update():
    def f(old: Set[int], new: Set[int]) -> bool:
        """
        pre: 5 in new and 5 not in old
        post: _
        """
        added = new - old
        old |= new
        return 5 not in added

    check_states(f, POST_FAIL)


def test_set_nan_membership_uses_identity(space):
    nan = float("nan")
    other_nan = float("nan")
    sym_nan = proxy_for_type(float, "sym_nan")
    with ResumedTracing():
        s_added = set()
        s_added.add(nan)
        assert nan in s_added
        assert other_nan not in s_added
        s_added.remove(nan)
        assert nan not in s_added

        s_from_iter = set([nan])
        assert nan in s_from_iter
        assert other_nan not in s_from_iter
        assert s_from_iter == {nan}
        assert s_from_iter != {other_nan}

        fs = frozenset([nan])
        assert nan in fs
        assert other_nan not in fs

        s_sym = set()
        s_sym.add(sym_nan)
        assert realize(sym_nan in s_sym) is True
        assert realize(other_nan in s_sym) is False


def _outcome(operation, *args):
    try:
        return operation(*args)
    except Exception as exc:
        return (type(exc), str(exc))


_SET_MUTATIONS = {
    "nothing": lambda s: None,
    "add-new": lambda s: s.add(9),
    "add-existing": lambda s: s.add(2),
    "discard": lambda s: s.discard(2),
    "discard-missing": lambda s: s.discard(42),
    "remove": lambda s: s.remove(2),
    "pop": lambda s: s.pop(),
    "clear": lambda s: s.clear(),
    "update-new": lambda s: s.update([9]),
    "update-existing": lambda s: s.update([2]),
    "difference_update": lambda s: s.difference_update([2]),
    "intersection_update": lambda s: s.intersection_update([2, 3]),
    "symmetric_difference_update": lambda s: s.symmetric_difference_update([9]),
    "ior": lambda s: s.__ior__({9}),
    "isub": lambda s: s.__isub__({2}),
}


@pytest.mark.parametrize(
    "contents, num_consumed",
    [([], 0), ([], 1), ([1, 2, 3], 0), ([1, 2, 3], 1), ([1, 2, 3], 3), ([1, 2, 3], 4)],
    ids=["empty", "empty-exhausted", "unstarted", "started", "consumed", "exhausted"],
)
@pytest.mark.parametrize("mutate", _SET_MUTATIONS.values(), ids=_SET_MUTATIONS)
def test_set_mutation_during_iteration(space, mutate, contents, num_consumed):
    def consume_and_mutate(s):
        iterator = iter(s)
        consumed = [next(iterator, None) for _ in range(num_consumed)]
        _outcome(mutate, s)
        return (consumed, _outcome(list, iterator), set(s))

    expected = consume_and_mutate(set(contents))
    symbolic = ShellMutableSet(contents)
    with ResumedTracing():
        actual = deep_realize(consume_and_mutate(symbolic))
    assert actual == expected


def test_set_discard_during_iteration_raises():
    def f(s: Set[int]) -> None:
        """
        pre: len(s) > 0
        post: True
        """
        for item in s:
            s.discard(item)

    messages = run_checkables(analyze_function(f))
    assert [m.state for m in messages] == [MessageType.EXEC_ERR]
    assert "Set changed size during iteration" in messages[0].message


def test_set_add_existing_during_iteration_does_not_raise():
    def f(s: Set[int]) -> None:
        """
        pre: len(s) <= 2
        post: True
        """
        for item in s:
            s.add(item)

    check_states(f, CONFIRMED)
