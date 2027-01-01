import collections.abc
from types import FunctionType
from typing import (
    Dict,
    Hashable,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Set,
    Tuple,
    TypedDict,
    Union,
)

import pytest
import typing_extensions

from crosshair.core import (
    analyze_function,
    deep_realize,
    pin_to,
    proxy_for_type,
    realize,
    run_checkables,
    standalone_statespace,
)
from crosshair.libimpl.builtinslib.mappings import ShellMutableMap, SimpleDict
from crosshair.statespace import (
    CANNOT_CONFIRM,
    CONFIRMED,
    POST_FAIL,
    MessageType,
    StateSpace,
)
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing, is_tracing
from crosshair.util import CrossHairValue


class Movie(TypedDict):
    name: str
    year: int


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
    assert ShellMutableMap({}).pop("a", "x") == "x"
    assert ShellMutableMap({"a": "b"}).pop("a", "x") == "b"
    assert ShellMutableMap({"a": "b"}).pop("c", "x") == "x"


def test_ShellMutableMap_poo() -> None:
    m = ShellMutableMap({2: 0})
    assert 0 == m.setdefault(2.0, {True: "0"})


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


def test_int_keyed_dict_lookup_with_non_integral_float(space):
    sym = proxy_for_type(Dict[int, int], "sym")
    with ResumedTracing():
        pin_to(sym, {1: 2})
        with pytest.raises(KeyError):
            sym[1.5]


@pytest.mark.parametrize("missing", [1.5, float("nan"), float("inf")])
def test_int_keyed_dict_get_with_float(space, missing):
    sym = proxy_for_type(Dict[int, int], "sym")
    with ResumedTracing():
        pin_to(sym, {1: 2})
        assert sym.get(missing) is None


def test_symbolic_dicts_with_different_key_types_can_be_equal():
    with standalone_statespace as space:
        with NoTracing():
            int_keyed = proxy_for_type(Dict[int, int], "int_keyed")
            float_keyed = proxy_for_type(Dict[float, int], "float_keyed")
        space.add(len(int_keyed) == 0)
        space.add(len(float_keyed) == 0)
        assert int_keyed == float_keyed


def test_dict___bool___ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        a[0] = "zero"
        assert realize(bool(a))


def test_dict___iter___fail() -> None:
    def f(a: Dict[int, str]) -> List[int]:
        """
        post[a]: 5 in _
        """
        a[10] = "ten"
        return list(a.__iter__())

    check_states(f, POST_FAIL)


def test_dict___iter___ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) < 3)
        a[10] = "ten"
        keys = list(a.__iter__())
        assert realize(keys.__contains__(10))


def test_dict___or___method():
    with standalone_statespace as space:
        d = proxy_for_type(Dict[int, int], "d")
        space.add(len(d) == 0)
        with pytest.raises(TypeError):
            d | set()
        assert d | {1: 2} == {1: 2}


def test_dict___or___operand_precedence(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        pin_to(a, {1: 2, 3: 4})
        assert list(({1: 1, 5: 5} | a).items()) == [(1, 2), (5, 5), (3, 4)]
        assert list((a | {1: 1, 5: 5}).items()) == [(1, 1), (3, 4), (5, 5)]


def test_dict___or___defers_to_other_mapping_types(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        pin_to(a, {1: 2})
        assert type(a | collections.UserDict({1: 1})) is collections.UserDict
        assert type(collections.UserDict({1: 1}) | a) is collections.UserDict


def test_dict___ior___mutates_in_place(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        pin_to(a, {1: 2})
        alias = a
        a |= [(3, 4)]
        a |= {1: 5}
        assert alias is a
        assert list(alias.items()) == [(1, 5), (3, 4)]


def test_dict_overwrite_keeps_position(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        space.add(len(a) == 2)
        k1, k2 = a
        a[k1] = 5
        assert list(a) == [k1, k2]
        assert list(reversed(a)) == [k2, k1]


def test_dict_readded_key_moves_to_end(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        space.add(len(a) == 2)
        k1, k2 = a
        del a[k1]
        a.update([(k2, 0), (k1, 0)])
        assert list(a) == [k2, k1]
        assert list(reversed(a)) == [k1, k2]


def test_dict_copy_after_mutations(space):
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        pin_to(a, {1: 2, 3: 4})
        del a[1]
        a[5] = 6
        a[1] = 7
        b = a.copy()
        assert len(b) == 3
        assert list(b.items()) == [(3, 4), (5, 6), (1, 7)]


@pytest.mark.demo("yellow")
def test_dict___delitem___method() -> None:
    def f(a: Dict[str, int]) -> None:
        """
        Can deleting the key "foo" leave an empty dictionary?

        NOTE: Deleting a symbolic key from a concrete dictionary is not effectively
        reasoned about at present:

            dictionary | key      | effective?
            -----------+----------+-----------
            symbolic  | *        | yes
            *         | concrete | yes
            concrete  | symbolic | no


        raises: KeyError
        post[a]: len(a) != 0
        """
        del a["foo"]

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_dict___eq___method() -> None:
    def f(t: dict) -> dict:
        """
        Can we find a dictionary that maps 50 to 100?

        post: t != {50: 100}
        """
        return t

    check_states(f, POST_FAIL)


def test_dict___eq___deep() -> None:
    def f(a: Dict[bool, set], b: List[Set[float]]) -> object:
        """
        pre: a == {True: set()}
        pre: b == [set(), {1.0}]
        post: _
        """
        if a == {True: set()}:
            if b == [set(), {1.0}]:
                return False
        return True

    check_states(f, POST_FAIL)


def test_dict___eq___ok() -> None:
    def f(d: Dict[int, int]) -> Dict[int, int]:
        """post: _ == {**_}"""
        return d

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.demo
def test_dict___getitem___method() -> None:
    def f(m: Dict[int, int]):
        """
        Can we make a path from 0 to 2, by indexing into the dictionary twice?

        pre: len(m) == 2
        raises: KeyError
        post: _ != 2
        """
        return m[m[0]]

    check_states(f, POST_FAIL)


def test_dict___getitem___implicit_conversion_for_keys_fail() -> None:
    def f(m: Dict[complex, float], b: bool, i: int):
        """
        pre: not m
        post: len(m) != 1
        """
        m[b] = 2.0
        m[i] = 3.0

    check_states(f, POST_FAIL)


def test_dict__items__works_with_symbolic_self(space) -> None:
    x = proxy_for_type(Dict[int, int], "x")
    with ResumedTracing():
        x[42] = 42
        assert (42, 42) in list(dict.items(x))


def test_dict_get_on_concrete_dict_hashes_key_with_tracing_on(space):
    hashed_while_tracing = []

    class Key(str):
        def __hash__(self):
            hashed_while_tracing.append(is_tracing())
            return str.__hash__(self)

    key = Key("a")
    with ResumedTracing():
        assert dict.get({"a": 1}, key) == 1
    assert hashed_while_tracing == [True]


def test_dict___repr___symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = {x: x}
        assert repr(container) == "{4: 4}"


@pytest.mark.demo("yellow")
def test_dict___setitem___method() -> None:
    def f(a: Dict[int, int], k: int, v: int) -> None:
        """
        Can we make a dictionary assignment, and be left with {4: 5, 10: 20}?

        NOTE: CrossHair cannot effectively handle the assignment of a symbolic key on a
        concrete dictionary, e.g. `d={4:5}; d[k] = 20`

            dictionary | key      | value | effective?
            -----------+----------+-------+-----------
            symbolic  | *        | *     | yes
            *         | concrete | *     | yes
            concrete  | symbolic | *     | no


        post[a]: a != {4: 5, 10: 20}
        """
        a[k] = v

    check_states(f, POST_FAIL)


def test_dict___setitem___ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, int], "a")
    k = proxy_for_type(int, "k")
    v = proxy_for_type(int, "v")
    with ResumedTracing():
        a[k] = v
        assert not space.is_possible(a[k] != v)


def test_dict___setitem___on_copy() -> None:
    def f(d: Dict[int, int]) -> Dict[int, int]:
        """post: _ != d"""
        d = d.copy()
        d[42] = 100
        return d

    check_states(f, POST_FAIL)


def test_dict___str__(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 0)
        out = str(a)
    assert realize(out == "{}")


@pytest.mark.demo
def test_dict_get_method():
    def f(x: int) -> int:
        """
        Can we find the key that is mapped to 5?

        post: _ != 5
        """
        a = {2: 3, 4: 5, 6: 7}
        return a.get(x, 9)

    check_states(f, POST_FAIL)


def test_dict_get_finds_symbolic_key_in_concrete_dict():
    def f(k: int):
        """post: _ is None"""
        return dict.get({(1234567,): 1}, (k,))

    check_states(f, POST_FAIL)


def test_symbolic_dict_views_realize_to_native_views(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 1)
        a[10] = "ten"
        keys, items, values = a.keys(), a.items(), a.values()
    assert type(realize(keys)) is type({}.keys())
    assert type(deep_realize(items)) is type({}.items())
    assert type(realize(values)) is type({}.values())
    assert list(deep_realize(items)) == [(10, "ten")]


@pytest.mark.parametrize("item", [1, (10,), (10, "ten", 3), [10, "ten"], (11, "ten")])
def test_symbolic_dict_items_contains_non_member(space: StateSpace, item) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 0)
        a[10] = "ten"
        assert not realize(item in a.items())


def test_symbolic_dict_items_contains_unhashable_key(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        with pytest.raises(TypeError):
            ([], "ten") in a.items()


def test_symbolic_dict_views_mapping(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 0)
        a[10] = "ten"
        for view in (a.keys(), a.items(), a.values()):
            assert realize(view.mapping[10] == "ten")
            assert realize(len(view.mapping) == 1)


def test_dict_get_with_defaults_ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        r = a.get(4, 2)
        ok = (r == 2) or (r == a[4])
    assert isinstance(ok, CrossHairValue)
    assert realize(ok) is True


def test_dict_methods_via_type(space):
    d = proxy_for_type(Dict[int, int], "d")
    k = proxy_for_type(int, "k")
    with ResumedTracing():
        space.add(len(d) == 0)
        space.add(k == 4)
        assert dict.get(d, 1, 7) == 7
        dict.update(d, {1: 5})
        dict.setdefault(d, k, 8)
        assert dict.get(d, 1) == 5
        assert dict.get(d, k) == 8
        assert dict.pop(d, 1) == 5
        assert deep_realize(dict.popitem(d)) == (4, 8)
        dict.clear(d)
        assert len(d) == 0
        assert dict.get({2: 3, 4: 5, 6: 7}, k, 9) == 5
        concrete = {1: 2}
        dict.update(concrete, {3: 4})
        assert dict.pop(concrete, 1) == 2
        dict.clear(concrete)
        assert concrete == {}


def test_plain_dict_get_via_type(space):
    d = proxy_for_type(dict, "plain")
    with ResumedTracing():
        space.add(len(d) == 0)
        dict.update(d, {1: 5})
        assert dict.get(d, 1) == 5
        assert dict.get(d, 2, 7) == 7


def test_dict_items_ok(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) < 5)
        a[10] = "ten"
        items = a.items()
        assert realize(items.__contains__((10, "ten")))


def test_symbolic_dict_views_return_dict_view_types(space):
    a = proxy_for_type(Dict[int, str], "a")
    with ResumedTracing():
        space.add(len(a) == 1)
        a[10] = "ten"
        keys, items, values = a.keys(), a.items(), a.values()
        assert type(keys) is type({}.keys())
        assert type(items) is type({}.items())
        assert type(values) is type({}.values())
        assert isinstance(keys, type({}.keys()))
        assert isinstance(items, type({}.items()))
        assert isinstance(values, type({}.values()))
        assert realize(list(keys)) == [10]
        assert realize(list(items)) == [(10, "ten")]
        assert realize(list(values)) == ["ten"]
        assert realize(keys & {10, 11}) == {10}
        assert realize(keys.isdisjoint({11}))
        assert realize(items == {(10, "ten")})
        assert realize(list(reversed(keys))) == [10]
        assert realize(10 in keys)
        assert len(items) == 1
        assert type(deep_realize(keys)) is type({}.keys())
        assert type(deep_realize(items)) is type({}.items())
        assert type(deep_realize(values)) is type({}.values())


def test_dict_setdefault_float_int_comparison(space: StateSpace) -> None:
    a = proxy_for_type(Dict[int, int], "a")
    with ResumedTracing():
        space.add(len(a) == 1)
        space.add(a[2] == 0)
        val = a.setdefault(2.0, {True: "0"})  # type: ignore
        val_ok = val == 0
    assert isinstance(val_ok, CrossHairValue)
    assert realize(val_ok)


def test_dict_construction_from_generator(space):
    with ResumedTracing():
        d = dict((k, v) for k, v in [(1, 2), (3, 4)])
        assert d == {1: 2, 3: 4}


def test_dict_construction_copies_dict(space):
    with ResumedTracing():
        source = {1: 2, 3: 4}
        copy = dict(source)
        source[5] = 6
        assert copy == {1: 2, 3: 4}


def test_dict_construction_copies_pairs(space):
    with ResumedTracing():
        pairs = [[1, 2], [3, 4]]
        copy = dict(pairs)
        pairs[0][1] = 9
        assert copy == {1: 2, 3: 4}


def test_dict_construction_with_keyword_named_arg(space):
    with ResumedTracing():
        assert dict(arg=1) == {"arg": 1}
        assert dict([(1, 2)], arg=3) == {1: 2, "arg": 3}


def test_exec_with_dict_call_as_globals(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        namespace = dict(x=x, old=1)
        exec("y = x\ndel old", namespace)
        assert namespace["y"] is x
        assert "old" not in namespace
        with pytest.raises(ZeroDivisionError):
            exec("z = 1\n1 / 0", namespace)
        assert namespace["z"] == 1


def test_exec_with_symbolic_globals():
    def f(d: Dict[str, int]) -> int:
        """
        pre: "k" in d
        post: _ != 8
        """
        exec("k = k + 1", d)
        return d["k"]

    check_states(f, POST_FAIL)


def test_exec_uses_namespaces_of_caller(space):
    local = 1
    with ResumedTracing():
        found = []
        exec("found.append((local, __name__)); local = 2")
        assert found == [(1, __name__)]
        assert local == 1


def test_function_with_dict_call_as_globals(space):
    code = (lambda: a).__code__  # noqa: F821
    with ResumedTracing():
        function = FunctionType(code, dict(a=4))
        assert function() == 4


def test_dict_construction_with_duplicate_keys(space):
    with ResumedTracing():
        d = dict([(1, 2), (3, 4), (1, 10), (5, 6), (3, 10)])
        assert list(d.items()) == [(1, 10), (3, 10), (5, 6)]


def test_dict_over_objects(space: StateSpace) -> None:
    a = proxy_for_type(Dict[object, object], "a")
    with ResumedTracing():
        len_ok = len(a) >= 0
    assert isinstance(len_ok, CrossHairValue)
    assert realize(len_ok)


def test_dict_over_heap_objects() -> None:
    def f(a: Dict[Tuple[int], int]) -> Optional[int]:
        """
        post: _ != 10
        """
        return a.get((5,))

    check_states(f, POST_FAIL)


def test_dict_complex_contents() -> None:
    def f(d: Dict[Tuple[int, bool], Tuple[float, int]]) -> int:
        """
        post: _ > 0
        """
        if (42, True) in d:
            return d[(42, True)][1]
        else:
            return 42

    check_states(f, MessageType.POST_FAIL)


def test_dict_isinstance_check(space: StateSpace) -> None:
    smtdict = proxy_for_type(Dict[int, int], "smtdict")
    heapdict = proxy_for_type(Dict[str, str], "heapdict")
    with ResumedTracing():
        assert isinstance(smtdict, dict)
        assert isinstance(heapdict, dict)


def test_dict_subtype_lookup(space: StateSpace) -> None:
    d = proxy_for_type(Dict[Tuple[int, str], int], "d")
    with ResumedTracing():
        space.add(len(d) == 0)
        d[(42, "fourty-two")] = 1
        assert realize(list(d.keys()) == [(42, "fourty-two")])


def test_dict_complex_keys(space: StateSpace) -> None:
    dx = proxy_for_type(Dict[Tuple[int, str], int], "dx")
    with ResumedTracing():
        space.add(len(dx) == 0)
        dx[(42, "fourty-two")] = 1
        len_ok = len(dx) == 1
        val_ok = dx[(42, "fourty-two")] == 1
    assert isinstance(len_ok, CrossHairValue)
    assert realize(len_ok)
    assert val_ok


def test_dict_has_unique_keys() -> None:
    def f(d: Dict[Tuple[int, str], int]) -> None:
        """
        pre: len(d) == 2 and (1, 'one') in d
        post[d]: (1, 'one') not in d
        """
        del d[(1, "one")]

    check_states(f, CONFIRMED)


def test_dict_wrong_key_type() -> None:
    def f(d: Dict[int, int], s: str, i: int) -> bool:
        """
        post: _
        raises: KeyError
        """
        if i == 0:
            del d[s]  # type: ignore
        elif i < 0:
            d[s] = 7  # type: ignore
        else:
            _val = d[s]  # type: ignore
        return True

    check_states(f, CANNOT_CONFIRM)


def test_dict_key_type_union() -> None:
    def f(d: Dict[Union[int, str], int]) -> Dict:
        """
        pre: len(d) == 2
        post: not (42 in d and '42' in d)
        """
        return d

    check_states(f, POST_FAIL)


@pytest.mark.smoke
def test_dict_nonuniform_dict_key_types() -> None:
    def f(a: Dict[Hashable, int]) -> Dict[Hashable, int]:
        """
        pre: len(a) == 1
        post: _[0] == 100
        """
        b: Dict[Hashable, int] = {0: 100}
        b.update(a)
        return b

    check_states(f, POST_FAIL)


def test_dict_inside_lists() -> None:
    def f(dicts: List[Dict[int, int]]) -> Dict[int, int]:
        """
        pre: len(dicts) <= 1  # to narrow search space (would love to make this larger)
        post: len(_) <= len(dicts)
        """
        ret = {}
        for d in dicts:
            ret.update(d)
        return ret

    check_states(f, POST_FAIL)


@pytest.mark.skip(
    reason="flakey; seems to get stuck sometimes despite timeout extensions"
)
def test_dict_inside_lists_with_identity() -> None:
    def f(dicts: List[Dict[int, int]]):
        """
        Removes duplicate keys.
        pre: len(dicts) == 2
        pre:  len(dicts[0]) == 1
        post: len(dicts[0]) == 1
        """
        # crosshair: max_uninteresting_iterations=50
        seen: Set[int] = set()
        for d in dicts:
            for k in d.keys():
                if k in seen:
                    del d[k]
                else:
                    seen.add(k)

    check_states(f, POST_FAIL)


def test_dict_consistent_ordering() -> None:
    def f(symbolic: Dict[int, int]) -> Tuple[List[int], List[int]]:
        """post: _[0] == _[1]"""
        return (list(symbolic.keys()), list(symbolic.keys()))

    check_states(f, CANNOT_CONFIRM)


def test_dict_ordering_after_mutations() -> None:
    def f(d: Dict[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """
        pre: len(d) == 3
        post[d]: _[0] == _[1]
        """
        o1, middle, o2 = d.keys()
        d[o1] = 42
        d[o2] = 42
        del d[middle]
        n1, n2 = d.keys()
        return ((o1, o2), (n1, n2))

    check_states(f, CONFIRMED)


def test_dict_alternate_mapping_types() -> None:
    def f(m1: Mapping[int, int], m2: MutableMapping[int, int]) -> int:
        """
        pre: 1 in m1 and 2 in m2
        post: _ != 10
        """
        return m1[1] + m2[2]

    check_states(f, POST_FAIL)


def test_dict_untyped_access():
    def f(d: dict, k: int) -> dict:
        """
        pre: len(d) == 2  # (just to bound the search space a little)
        pre: 42 in d
        post: 42 in __return__
        raises: KeyError
        """
        del d[k]
        return d

    check_states(f, MessageType.POST_FAIL)


def test_TypedDict_fail() -> None:
    def f(td: Movie):
        '''post: _['year'] != 2020 or _['name'] != "hi"'''
        return td

    check_states(f, POST_FAIL)


def test_typing_extensions_TypedDict_with_NotRequired_fail() -> None:
    class Rating(typing_extensions.TypedDict):
        name: str
        stars: typing_extensions.NotRequired[int]

    def f(td: Rating):
        """post: _.get("stars") != 5"""
        return td

    check_states(f, POST_FAIL)


def test_TypedDict_in_container_fail() -> None:
    def f(tdlist: List[Movie]):
        """post: _[1]['year'] != 2020"""
        return tdlist

    check_states(f, POST_FAIL)


def test_dict_nan_equality_uses_identity(space):
    nan = float("nan")
    other_nan = float("nan")
    sym_nan = proxy_for_type(float, "sym_nan")
    with ResumedTracing():
        d_val = dict([(1, nan)])
        assert d_val == {1: nan}
        assert d_val != {1: other_nan}

        d_mod = dict([(1, nan)])
        d_mod[2] = 3
        assert d_mod == {1: nan, 2: 3}
        assert d_mod != {1: other_nan, 2: 3}

        d_key = dict([(nan, 1), (nan, 2)])
        assert len(d_key) == 1
        assert d_key == {nan: 2}
        assert d_key != {other_nan: 2}

        d_sym_val = dict([(1, sym_nan)])
        assert d_sym_val == {1: sym_nan}
        assert realize(d_sym_val == {1: other_nan}) is False


def _outcome(operation, *args):
    try:
        return operation(*args)
    except Exception as exc:
        return (type(exc), str(exc))


_DICT_MUTATIONS = {
    "nothing": lambda d: None,
    "setitem-new": lambda d: d.__setitem__(9, 90),
    "setitem-existing": lambda d: d.__setitem__(2, 90),
    "delitem": lambda d: d.__delitem__(2),
    "pop": lambda d: d.pop(2),
    "pop-missing": lambda d: d.pop(42, None),
    "popitem": lambda d: d.popitem(),
    "clear": lambda d: d.clear(),
    "update-new": lambda d: d.update({9: 90}),
    "update-existing": lambda d: d.update({2: 90}),
    "setdefault-new": lambda d: d.setdefault(9, 90),
    "setdefault-existing": lambda d: d.setdefault(2, 90),
    "ior-new": lambda d: d.__ior__({9: 90}),
}

_DICT_ITERATORS = {
    "iter": iter,
    "reversed": reversed,
    "values": lambda d: iter(d.values()),
    "items": lambda d: iter(d.items()),
    "reversed-keys": lambda d: reversed(d.keys()),
}


@pytest.mark.parametrize(
    "make_dict",
    [
        lambda items: SimpleDict(items),
        lambda items: ShellMutableMap(SimpleDict(items)),
    ],
    ids=["SimpleDict", "ShellMutableMap"],
)
@pytest.mark.parametrize("make_iterator", _DICT_ITERATORS.values(), ids=_DICT_ITERATORS)
@pytest.mark.parametrize(
    "contents, num_consumed",
    [({}, 0), ({}, 1), ({1: 10, 2: 20, 3: 30}, 0), ({1: 10, 2: 20, 3: 30}, 1)]
    + [({1: 10, 2: 20, 3: 30}, 3), ({1: 10, 2: 20, 3: 30}, 4)],
    ids=["empty", "empty-exhausted", "unstarted", "started", "consumed", "exhausted"],
)
@pytest.mark.parametrize("mutate", _DICT_MUTATIONS.values(), ids=_DICT_MUTATIONS)
def test_dict_mutation_during_iteration(
    space, mutate, contents, num_consumed, make_iterator, make_dict
):
    def consume_and_mutate(d):
        iterator = make_iterator(d)
        consumed = [next(iterator, None) for _ in range(num_consumed)]
        _outcome(mutate, d)
        return (consumed, _outcome(list, iterator), dict(d))

    expected = consume_and_mutate(dict(contents))
    symbolic = make_dict(list(contents.items()))
    with ResumedTracing():
        actual = deep_realize(consume_and_mutate(symbolic))
    assert actual == expected


def test_dict_delete_during_iteration_raises():
    def f(d: Dict[int, int]) -> None:
        """
        pre: len(d) > 0
        post: True
        """
        for k in d:
            del d[k]

    messages = run_checkables(analyze_function(f))
    assert [m.state for m in messages] == [MessageType.EXEC_ERR]
    assert "dictionary changed size during iteration" in messages[0].message


def test_dict_value_change_during_iteration_does_not_raise():
    def f(d: Dict[int, int]) -> None:
        """
        pre: len(d) <= 2
        post: True
        """
        for k in d:
            d[k] += 1

    check_states(f, CONFIRMED)


def test_dict_resize_error_repeats_after_size_is_restored(space):
    def consume_resize_and_restore(d):
        iterator = iter(d)
        next(iterator)
        d[9] = 90
        first = _outcome(next, iterator)
        del d[9]
        return (first, _outcome(next, iterator))

    expected = consume_resize_and_restore({1: 10, 2: 20})
    symbolic = ShellMutableMap(SimpleDict([(1, 10), (2, 20)]))
    with ResumedTracing():
        actual = consume_resize_and_restore(symbolic)
    assert actual == expected


def test_dict_key_replaced_during_iteration_continues(space):
    def replace_key_during_iteration(d):
        seen = []
        for k in d:
            seen.append(k)
            if k == 2:
                del d[1]
                d[4] = 40
            if k == 3:
                break
        return (seen, dict(d))

    expected = replace_key_during_iteration({1: 10, 2: 20, 3: 30})
    symbolic = ShellMutableMap(SimpleDict([(1, 10)]))
    symbolic[2] = 20
    symbolic[3] = 30
    with ResumedTracing():
        actual = deep_realize(replace_key_during_iteration(symbolic))
    assert actual == expected
