import copy

import pytest

from crosshair.core import deep_realize, realize
from crosshair.simplestructs import (
    LazySetCombination,
    ShellMutableMap,
    ShellMutableSet,
    SimpleDict,
    SingletonSet,
    operator,
)


def test_ShellMutableMap() -> None:
    m = ShellMutableMap({4: 4, 5: 5, 6: 6})
    m[3] = 3
    m[4] = None
    del m[5]
    assert len(m) == 3
    assert list(m) == [4, 6, 3]
    assert m[4] is None
    with pytest.raises(KeyError):
        m[5]
    assert m == {3: 3, 4: None, 6: 6}


def test_ShellMutableMap_reversed_is_reverse_of_iteration() -> None:
    m = ShellMutableMap({1: "a", 2: "b", 3: "c", 4: "d"})
    m[2] = "B"
    m[5] = "e"
    del m[3]
    m[3] = "C"
    del m[4]
    assert list(reversed(m)) == list(reversed(list(m)))
    assert list(reversed(m)) == [3, 5, 2, 1]


def test_SimpleDict_nan_key_identity() -> None:
    nan = float("nan")
    d = SimpleDict([])
    d[nan] = 1
    d[nan] = 2
    assert list(d.items()) == [(nan, 2)]
    del d[nan]
    assert len(d) == 0


def test_ShellMutableMap_popitem_ordering() -> None:
    assert {"c": "d", "a": "b"}.popitem() == ("a", "b")
    assert SimpleDict([("c", "d"), ("a", "b")]).popitem() == ("a", "b")


def test_ShellMutableMap_pop_with_default() -> None:
    assert {"c": "d", "a": "b"}.popitem() == ("a", "b")
    assert ShellMutableMap({}).pop("a", "x") == "x"
    assert ShellMutableMap({"a": "b"}).pop("a", "x") == "b"
    assert ShellMutableMap({"a": "b"}).pop("c", "x") == "x"


def test_ShellMutableMap_poo() -> None:
    m = ShellMutableMap({2: 0})
    assert 0 == m.setdefault(2.0, {True: "0"})


def test_LazySetCombination_xor() -> None:
    a = {2, 4, 6}
    b = {4, 5, 6, 7}
    s = LazySetCombination(operator.xor, a, b)
    assert s == {2, 5, 7}
    assert 4 not in s
    assert 5 in s


def test_ShellMutableDict_realize() -> None:
    shell = ShellMutableMap({1: ShellMutableMap({2: 3})})
    realized = realize(shell)
    assert isinstance(realized, dict)
    assert isinstance(realized[1], ShellMutableMap)


def test_ShellMutableDict_deep_realize() -> None:
    shell = ShellMutableMap({1: ShellMutableMap({2: 3})})
    realized = deep_realize(shell)
    assert isinstance(realized, dict)
    assert isinstance(realized[1], dict)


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
