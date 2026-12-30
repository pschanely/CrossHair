import dataclasses
import sys
from typing import Dict, NamedTuple, Set

import pytest

from crosshair.core import check_hashable, proxy_for_type, realize
from crosshair.libimpl.builtinslib.hashing import tuple_hash_of_item_hashes
from crosshair.statespace import MessageType
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing


@dataclasses.dataclass(frozen=True)
class Point:
    x: int
    name: str


class NamedPoint(NamedTuple):
    x: int
    name: object


@dataclasses.dataclass(frozen=True)
class Wrapper:
    inner: NamedPoint


class CachesHash:
    def __init__(self, value):
        self.value = value
        self.cached_hash = None

    def __hash__(self):
        if self.cached_hash is None:
            self.cached_hash = hash(self.value)
        return self.cached_hash


class CustomHashTuple(tuple):
    def __hash__(self):
        raise TypeError


@pytest.mark.parametrize(
    "tup", [(), (1,), (1, 2), ("a", (None, 2.5)), (-1, -2, 2**70, True)]
)
def test_tuple_hash_of_item_hashes(tup):
    assert tuple_hash_of_item_hashes([hash(i) for i in tup]) == hash(tup)


@pytest.mark.parametrize(
    "value", [0, 5, -1, -2, sys.hash_info.modulus, -sys.hash_info.modulus - 1, 2**70]
)
def test_probed_int_hash_is_exact(space, value):
    obj = CachesHash(proxy_for_type(int, "x"))
    with ResumedTracing():
        check_hashable(obj)
        space.add(obj.value == value)
        assert realize(obj.cached_hash) == hash(value)


@pytest.mark.parametrize(
    "make",
    [
        lambda x, name: (x, (name, 1)),
        Point,
        NamedPoint,
        lambda x, name: Wrapper(NamedPoint(x, name)),
        lambda x, name: CachesHash((x, name)),
    ],
)
def test_check_hashable_does_not_realize(space, make):
    x = proxy_for_type(int, "x")
    name = proxy_for_type(str, "name")
    with ResumedTracing():
        check_hashable(make(x, name))
        assert space.is_possible(x == 1)
        assert space.is_possible(x == 2)
        assert space.is_possible(name == "a")
        assert space.is_possible(name == "b")


@pytest.mark.parametrize(
    "value",
    [(1, []), NamedPoint(1, []), Wrapper(NamedPoint(1, [])), CustomHashTuple((1,))],
)
def test_check_hashable_raises(space, value):
    with ResumedTracing():
        with pytest.raises(TypeError):
            check_hashable(value)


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


def test_symbolic_containers_check_inside_tuples(space):
    symbolic_set = proxy_for_type(Set[int], "s")
    symbolic_dict = proxy_for_type(Dict[int, int], "d")
    with ResumedTracing():
        with pytest.raises(TypeError):
            (1, []) in symbolic_set
        with pytest.raises(TypeError):
            symbolic_dict[(1, [])]


@pytest.mark.parametrize("key", ([], (1, []), Wrapper(NamedPoint(1, []))))
def test_dict_from_pairs_rejects_unhashable_keys(space, key):
    with ResumedTracing():
        with pytest.raises(TypeError, match="unhashable type"):
            dict([(key, 2)])


def test_set_add_keeps_fields_symbolic():
    def f(s: Set[Point], x: int, name: str) -> int:
        """post: _ != 1"""
        s.add(Point(x, name))
        if x > 1000 and name == "magic":
            return 1
        return 0

    check_states(f, MessageType.POST_FAIL)


def test_native_set_of_objects_with_user_hash():
    class Wrap:
        def __init__(self, n):
            self.n = n

        def __hash__(self):
            return hash(self.n)

        def __eq__(self, other):
            return self.n == other.n

    def f(n: int) -> int:
        """post: _ == 1"""
        return len({Wrap(n), Wrap(n)})

    check_states(f, MessageType.CANNOT_CONFIRM)
