import dataclasses
import sys
from typing import Dict, NamedTuple, Set

import pytest

from crosshair.core import analyze_function, proxy_for_type, realize, run_checkables
from crosshair.libimpl.builtinslib import SymbolicInt
from crosshair.libimpl.builtinslib.hashing import tuple_hash_of_item_hashes
from crosshair.statespace import MessageType
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing


@pytest.mark.parametrize(
    "tup", [(), (1,), (1, 2), ("a", (None, 2.5)), (-1, -2, 2**70, True)]
)
def test_tuple_hash_of_item_hashes(tup):
    assert tuple_hash_of_item_hashes([hash(i) for i in tup]) == hash(tup)


@pytest.mark.parametrize(
    "value", [0, 5, -1, -2, sys.hash_info.modulus, -sys.hash_info.modulus - 1, 2**70]
)
def test_int_hash_is_exact(space, value):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        h = hash(x)
        space.add(x == value)
        assert realize(h) == hash(value)


def test_str_hash_does_not_realize(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        h = hash(s)
        assert h is hash(s)
        assert space.is_possible(s == "a")
        assert space.is_possible(s == "b")
    assert isinstance(h, SymbolicInt)


def test_tuple_hash_does_not_realize(space):
    x = proxy_for_type(int, "x")
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        hash((x, (s, 1)))
        assert space.is_possible(x == 1)
        assert space.is_possible(x == 2)


def test_tuple_with_unhashable_raises(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        with pytest.raises(TypeError):
            hash((x, []))


def test_hash_constrains_value_after_path_ends():
    def f(s: str, n: int) -> int:
        """post: _ != 1"""
        h = hash((s, n))
        if n > 1000 and s == "magic":
            return 1
        return h

    check_states(f, MessageType.POST_FAIL)


def test_branch_on_hash():
    def f(s: str) -> int:
        """post: _ != 1"""
        return hash(s) % 2

    check_states(f, MessageType.POST_FAIL)


@dataclasses.dataclass(frozen=True)
class Point:
    x: int
    name: str


class NamedPoint(NamedTuple):
    x: int
    name: str


@dataclasses.dataclass(frozen=True)
class Wrapper:
    inner: NamedPoint


class CustomHashTuple(tuple):
    def __hash__(self):
        return 42


def test_namedtuple_hash_matches_native(space):
    x = proxy_for_type(int, "x")
    name = proxy_for_type(str, "name")
    with ResumedTracing():
        assert hash(NamedPoint(1, "a")) == hash((1, "a"))
        h = hash(NamedPoint(x, name))
        space.add(x == 3)
        realized_hash = realize(h)
        assert realized_hash == hash((3, realize(name)))


@pytest.mark.parametrize(
    "make", [NamedPoint, lambda x, name: Wrapper(NamedPoint(x, name))]
)
def test_namedtuple_hash_does_not_realize(space, make):
    x = proxy_for_type(int, "x")
    name = proxy_for_type(str, "name")
    with ResumedTracing():
        hash(make(x, name))
        assert space.is_possible(x == 1)
        assert space.is_possible(x == 2)


def test_tuple_subclass_with_custom_hash(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        assert hash(CustomHashTuple((x,))) == 42


def test_dataclass_hash_via_builtin_does_not_realize(space):
    p = Point(proxy_for_type(int, "x"), proxy_for_type(str, "name"))
    with ResumedTracing():
        hash(p)
        assert space.is_possible(p.x == 1)
        assert space.is_possible(p.x == 2)


def test_dataclass_in_native_set():
    def f(x: int, name: str) -> int:
        """post: _ == 1"""
        return len({Point(x, name), Point(x, name)})

    check_states(f, MessageType.CANNOT_CONFIRM)


def test_user_hash_with_arithmetic():
    class Pair:
        def __init__(self, a, b):
            self.a, self.b = a, b

        def __hash__(self):
            return hash(self.a) * 31 + hash(self.b)

    def f(a: str, b: str) -> bool:
        """post: _"""
        return hash(Pair(a, b)) == hash(Pair(a, b))

    check_states(f, MessageType.CONFIRMED)


def test_check_hashable_on_issue_805_examples(space):
    symbolic_set = proxy_for_type(Set[int], "s")
    symbolic_dict = proxy_for_type(Dict[int, int], "d")
    with ResumedTracing():
        with pytest.raises(TypeError):
            symbolic_set.add((1, []))
        with pytest.raises(TypeError):
            (1, []) in symbolic_dict
        with pytest.raises(TypeError):
            {1: 2}.get((1, []))


def test_check_hashable_does_not_realize(space):
    p = Point(proxy_for_type(int, "x"), proxy_for_type(str, "name"))
    symbolic_set = proxy_for_type(Set[object], "s")
    with ResumedTracing():
        symbolic_set.add(p)
        symbolic_set.add(NamedPoint(p.x, p.name))
        assert space.is_possible(p.x == 1)
        assert space.is_possible(p.x == 2)
