import copy
import datetime
import decimal
from typing import Callable, Dict, FrozenSet, List, Set, Tuple

import pytest

from crosshair.core import proxy_for_type
from crosshair.core_and_libs import analyze_function, run_checkables
from crosshair.libimpl.decimallib import C_DECIMAL_IS_ACTIVE
from crosshair.statespace import MessageType, StateSpace
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing

DECIMAL = pytest.param(
    decimal.Decimal,
    marks=pytest.mark.skipif(
        not C_DECIMAL_IS_ACTIVE,
        reason="decimal is unmodeled unless the C _decimal extension is active",
    ),
)


def test_date_copy(space: StateSpace) -> None:
    symbolic_date = proxy_for_type(datetime.date, "d")
    with ResumedTracing():
        copied_symbolic = copy.deepcopy(symbolic_date)
        assert not space.is_possible(copied_symbolic != symbolic_date)


class HasGetstate:
    def __init__(self, x: int):
        self.x = x

    def __getstate__(self):
        return {"x": self.x + 0}


class HasReduce:
    def __init__(self, x: int):
        self.x = x

    def __reduce__(self):
        return (HasReduce, (self.x + 0,))


class HasCopyMethods:
    def __init__(self, x: int):
        self.x = x

    def __copy__(self):
        return HasCopyMethods(self.x + 0)

    def __deepcopy__(self, memo):
        return HasCopyMethods(self.x if self.x > 0 else self.x + 0)


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
@pytest.mark.parametrize("cls", [HasGetstate, HasReduce, HasCopyMethods])
def test_copying_symbolic_object_runs_user_hooks_traced(copier, cls) -> None:
    def f(o: object) -> bool:
        """post: _"""
        if isinstance(o, cls):
            return o.x != 42 or copier(o).x != 42
        return True

    messages = run_checkables(analyze_function(f))
    assert [m.state for m in messages] == [MessageType.POST_FAIL]


def test_deepcopy_of_symbolic_container_runs_user_hooks_traced(space) -> None:
    numbers = proxy_for_type(List[int], "numbers")
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        items: list = numbers + [HasCopyMethods(x)]
        copied = copy.deepcopy(items)
        assert copied[-1] is not items[-1]
        assert not space.is_possible(copied[-1].x != x)


@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
def test_copy_of_callable_is_identical(copier) -> None:
    def f(fn: Callable[[int], int]) -> bool:
        """post: _"""
        return copier(fn) is fn and isinstance(copier(fn)(1), int)

    check_states(f, MessageType.CONFIRMED)


@pytest.mark.parametrize(
    "typ",
    [int, float, bool, str, bytes, Tuple[int, ...], Tuple[List[int], ...]]
    + [FrozenSet[int], Callable[[], int], DECIMAL],
)
def test_copy_of_immutable_is_identical(typ, space) -> None:
    value = proxy_for_type(typ, "value")
    with ResumedTracing():
        copied = copy.copy(value)
    assert copied is value


@pytest.mark.parametrize(
    "typ",
    [int, float, bool, str, bytes, Tuple[int, ...], Tuple[str, ...]]
    + [Callable[[], int], DECIMAL],
)
def test_deepcopy_of_immutable_is_identical(typ, space) -> None:
    value = proxy_for_type(typ, "value")
    with ResumedTracing():
        copied = copy.deepcopy(value)
    assert copied is value


def test_deepcopy_of_combined_tuple_is_identical(space) -> None:
    numbers = proxy_for_type(Tuple[int, ...], "numbers")
    with ResumedTracing():
        space.add(len(numbers) == 3)
        combined = numbers[1:] + (1, "a")
        copied = copy.deepcopy(combined)
    assert copied is combined


def test_copy_of_object_with_immutable_value_is_identical(space) -> None:
    value = proxy_for_type(object, "value")
    with ResumedTracing():
        assert isinstance(value, str)
        shallow = copy.copy(value)  # This settles the type of the object, too.
        deep = copy.deepcopy(value)
    assert shallow is value
    assert deep is value


def test_deepcopy_of_tuple_copies_mutable_items(space) -> None:
    lists = proxy_for_type(Tuple[List[int], ...], "lists")
    with ResumedTracing():
        space.add(len(lists) == 1)
        shallow, deep = copy.copy(lists), copy.deepcopy(lists)
        lists[0].append(42)
        assert len(shallow[0]) == len(lists[0])
        assert not space.is_possible(len(deep[0]) == len(lists[0]))


@pytest.mark.parametrize("typ", [List[int], Set[int], Dict[int, int]])
@pytest.mark.parametrize("copier", [copy.copy, copy.deepcopy])
def test_copies_of_mutable_containers_are_independent(typ, copier, space) -> None:
    container = proxy_for_type(typ, "container")
    with ResumedTracing():
        space.add(len(container) == 1)
        copied = copier(container)
        container.clear()
        assert not space.is_possible(len(copied) != 1)


def test_shallow_copy_shares_items(space) -> None:
    lists = proxy_for_type(List[List[int]], "lists")
    with ResumedTracing():
        space.add(len(lists) == 1)
        copied = copy.copy(lists)
        lists[0].append(42)
        assert not space.is_possible(len(copied[0]) != len(lists[0]))


def test_deepcopy_preserves_aliases(space) -> None:
    numbers = proxy_for_type(List[int], "numbers")
    memo: dict = {}
    with ResumedTracing():
        first, second = copy.deepcopy([numbers, numbers], memo)
        again = copy.deepcopy(numbers, memo)
    assert first is second
    assert first is again
    assert first is not numbers
