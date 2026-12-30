import dataclasses
import dis
import gc
import math
import sys
import weakref
from abc import ABCMeta
from typing import Dict, FrozenSet, List, Set, Tuple
from unittest.mock import patch

import pytest

from crosshair import opcode_intercept, smt
from crosshair.core import consider_shortcircuit, deep_realize, realize
from crosshair.core_and_libs import NoTracing, proxy_for_type, standalone_statespace
from crosshair.libimpl.builtinslib import (
    ModelingDirector,
    RealBasedSymbolicFloat,
    SymbolicBool,
    SymbolicBoundedInt,
    SymbolicInt,
)
from crosshair.libimpl.builtinslib.objects import SymbolicType
from crosshair.opcode_intercept import FormatValueInterceptor, reachable_sequence_pairs
from crosshair.statespace import CANNOT_CONFIRM, POST_FAIL, MessageType
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing, supported_opcodes


def _assert_fstring_result_is_symbolic(space, result):
    assert type(result) is str
    assert space.is_possible(result == "first")
    assert space.is_possible(result == "second")


def test_fstring_preserves_symbolic_str_returned_by_dunder_str(space):
    symbolic = proxy_for_type(str, "symbolic")

    class ReturnsSymbolicString:
        def __str__(self):
            return symbolic

    with ResumedTracing():
        result = f"{ReturnsSymbolicString()}"
        _assert_fstring_result_is_symbolic(space, result)


def test_fstring_preserves_symbolic_str_returned_by_dunder_repr(space):
    symbolic = proxy_for_type(str, "symbolic")

    class ReturnsSymbolicString:
        def __repr__(self):
            return symbolic

    with ResumedTracing():
        direct_repr = repr(ReturnsSymbolicString())
        _assert_fstring_result_is_symbolic(space, direct_repr)
        result = f"{ReturnsSymbolicString()!r}"
        _assert_fstring_result_is_symbolic(space, result)


def test_fstring_ascii_conversion_escapes_symbolic_repr(space):
    symbolic = proxy_for_type(str, "symbolic")
    with ResumedTracing():
        space.add(symbolic == "é")

    class ReturnsSymbolicString:
        def __repr__(self):
            return symbolic

    with ResumedTracing():
        assert f"{ReturnsSymbolicString()!a}" == ascii("é")[1:-1]


def test_fstring_interceptor_only_registers_native_supported_opcodes():
    supported = supported_opcodes()
    if supported is None:
        pytest.skip("native opcode table requires Python 3.12+")
    supported = set(supported)
    assert FormatValueInterceptor.opcodes_wanted <= supported
    for opname in ("FORMAT_SIMPLE", "FORMAT_WITH_SPEC"):
        opcode = dis.opmap.get(opname)
        if opcode in supported:
            assert opcode in FormatValueInterceptor.opcodes_wanted


def test_fstring_symbolic_str_conversion_keeps_format_spec(space):
    symbolic = proxy_for_type(str, "symbolic")
    with ResumedTracing():
        space.add(symbolic == "a")
        result = f"{symbolic!s:>5}"
    assert realize(result) == "    a"


def test_fstring_symbolic_string_s_format_preserves_alternatives(space):
    symbolic = proxy_for_type(str, "symbolic")
    with ResumedTracing():
        space.add((symbolic == "first") | (symbolic == "second"))
        direct = f"{symbolic:s}"
        empty_format = f"{symbolic!s:}"

        class ReturnsSymbolicString:
            def __str__(self):
                return symbolic

        converted = f"{ReturnsSymbolicString()!s:s}"
        _assert_fstring_result_is_symbolic(space, direct)
        _assert_fstring_result_is_symbolic(space, empty_format)
        _assert_fstring_result_is_symbolic(space, converted)


def test_fstring_realizes_symbolic_format_spec_before_format_opcode(space):
    value = "a"
    spec = proxy_for_type(str, "format_spec")
    with ResumedTracing():
        space.add(spec == ">5")
        result = f"{value:{spec}}"
    assert result == "    a"


def test_fstring_preserves_symbolic_str_returned_by_dunder_format(space):
    symbolic = proxy_for_type(str, "symbolic")

    class ReturnsSymbolicString:
        def __format__(self, format_spec):
            return symbolic

    with ResumedTracing():
        result = f"{ReturnsSymbolicString():>10}"
        _assert_fstring_result_is_symbolic(space, result)


def test_fstring_supports_staticmethod_dunder_format(space):
    class StaticFormat:
        @staticmethod
        def __format__(format_spec):
            return f"formatted:{format_spec}"

    with ResumedTracing():
        assert f"{StaticFormat():>5}" == "formatted:>5"


def test_fstring_none_conversions_work_under_tracing(space):
    with ResumedTracing():
        assert f"{None}" == "None"
        assert f"{None!s}" == "None"
        assert f"{None!r}" == "None"
        assert f"{None!a}" == "None"


def test_fstring_none_realizes_symbolic_format_spec_before_bypassing(space):
    format_spec = proxy_for_type(str, "format_spec")
    with ResumedTracing():
        space.add(format_spec == ">6")
        with pytest.raises(TypeError, match="NoneType.__format__"):
            f"{None:{format_spec}}"


def test_fstring_custom_format_descriptor_binds_to_instance(space):
    class FormatDescriptor:
        def __get__(self, instance, owner):
            if instance is None:
                raise AssertionError("__format__ descriptor accessed unbound")

            def formatter(format_spec):
                return f"formatted:{format_spec}"

            return formatter

    class CustomFormat:
        __format__ = FormatDescriptor()

    with ResumedTracing():
        assert f"{CustomFormat():>5}" == "formatted:>5"


def test_fstring_formatting_ignores_metaclass_attribute_overrides(space):
    class GuardedMeta(type):
        def __getattribute__(cls, name):
            if name in ("__mro__", "__dict__"):
                raise AssertionError(f"unsafe metaclass access to {name}")
            return super().__getattribute__(name)

    class CustomRepr(metaclass=GuardedMeta):
        def __repr__(self):
            return "native"

    with ResumedTracing():
        assert f"{CustomRepr()!r}" == "native"


def test_fstring_preserves_static_and_classmethod_str_dunders(space):
    class CustomDunders:
        @staticmethod
        def __str__():
            return "static str"

        @classmethod
        def __repr__(cls):
            return f"{cls.__name__} repr"

    with ResumedTracing():
        assert f"{CustomDunders()!s}" == "static str"
        assert f"{CustomDunders()!r}" == "CustomDunders repr"


def test_fstring_preserves_str_subclass_formatting(space):
    class CustomString(str):
        def __format__(self, format_spec):
            return f"custom:{format_spec}"

    with ResumedTracing():
        assert f"{CustomString('value'):>5}" == "custom:>5"


def test_fstring_format_spec_on_object_proxy(space):
    value = proxy_for_type(object, "value")
    with ResumedTracing():
        space.add(type(value) == int)
        space.add(value == 3)
        assert f"{value:>5}" == "    3"


def test_fstring_symbolic_str_skips_format_wrapper(space, monkeypatch):
    def fail_on_init(*a):
        raise AssertionError("unexpected FormatStashingValue")

    monkeypatch.setattr(opcode_intercept.FormatStashingValue, "__init__", fail_on_init)
    symbolic = proxy_for_type(str, "symbolic")
    with ResumedTracing():
        result = f"{symbolic}"
        converted = f"{symbolic!s}"
    assert result is symbolic
    assert converted is symbolic


def test_fstring_non_str_dunder_results_raise_native_errors(space):
    class ReturnsInt:
        def __str__(self):
            return 42

        def __repr__(self):
            return 42

        def __format__(self, format_spec):
            return 42

    with ResumedTracing():
        with pytest.raises(
            TypeError, match=r"__str__(\(\) must return a str| returned non-string)"
        ):
            f"{ReturnsInt()!s}"
        with pytest.raises(
            TypeError, match=r"__repr__(\(\) must return a str| returned non-string)"
        ):
            f"{ReturnsInt()!r}"
        with pytest.raises(TypeError, match=r"__format__(\(\))? must return a str"):
            f"{ReturnsInt():>5}"


def test_fstring_concrete_formatting_is_unchanged(space):
    class ConcreteFormatting:
        def __str__(self):
            return "plain"

        def __repr__(self):
            return "shown"

        def __format__(self, format_spec):
            return format("value", format_spec)

    with ResumedTracing():
        assert f"{ConcreteFormatting()!s}" == "plain"
        assert f"{ConcreteFormatting()!r}" == "shown"
        assert f"{ConcreteFormatting()}" == "value"
        assert f"{ConcreteFormatting():>10}" == "     value"


def test_fstring_formatting_exceptions_are_preserved(space):
    class RaisesDuringFormatting:
        def __str__(self):
            raise ValueError("str failed")

        def __repr__(self):
            raise ValueError("repr failed")

        def __format__(self, format_spec):
            raise ValueError("format failed")

    with ResumedTracing():
        with pytest.raises(ValueError, match="str failed"):
            f"{RaisesDuringFormatting()!s}"
        with pytest.raises(ValueError, match="repr failed"):
            f"{RaisesDuringFormatting()!r}"
        with pytest.raises(ValueError, match="format failed"):
            f"{RaisesDuringFormatting():>10}"


def test_fstring_raising_format_does_not_retain_wrapper_or_frame(space):
    class RaisesDuringFormatting:
        def __format__(self, format_spec):
            raise ValueError("format failed")

    def trigger():
        value = RaisesDuringFormatting()
        ref = weakref.ref(value)
        with ResumedTracing():
            try:
                f"{value:>10}"
            except ValueError:
                pass
        return ref

    value_ref = trigger()
    gc.collect()
    assert value_ref() is None


def test_fstring_raising_nested_format_preserves_caller_callback(space):
    symbolic = proxy_for_type(str, "symbolic")
    value_ref = None

    class RaisesDuringFormatting:
        def __format__(self, format_spec):
            raise ValueError("format failed")

    def inner():
        nonlocal value_ref
        value = RaisesDuringFormatting()
        value_ref = weakref.ref(value)
        f"{value:>10}"

    def caller():
        try:
            inner()
        except ValueError:
            pass
        result = f"{symbolic}"
        return result, value_ref

    with ResumedTracing():
        space.add(symbolic == "expected")
        result, value_ref = caller()
    assert realize(result) == "expected"
    gc.collect()
    assert value_ref() is None


def test_sequence_negative_symbolic_index(space):
    a = (5, -5, -2)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i == -3)
        result = a[i]
    assert realize(result) == 5


def test_sequence_symbolic_index_finds_negative(space):
    a = (5, -5, -2)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(-3 <= i)
        space.add(i < 3)
        result = a[i]
        assert space.is_possible((result == -5) & (i == -2))


def _reachable_indices(key):
    return [i for i, _ in reachable_sequence_pairs(key, ("a", "b", "c"))]


def test_reachable_pairs_unconstrained(space):
    idx = proxy_for_type(int, "idx")
    assert _reachable_indices(idx) == [0, 1, 2, -3, -2, -1]


def test_reachable_pairs_nonnegative(space):
    idx = proxy_for_type(int, "idx")
    with ResumedTracing():
        space.add(idx >= 0)
    assert reachable_sequence_pairs(idx, ("a", "b", "c")) == [
        (0, "a"),
        (1, "b"),
        (2, "c"),
    ]


def test_reachable_pairs_negative(space):
    idx = proxy_for_type(int, "idx")
    with ResumedTracing():
        space.add(idx < 0)
    assert reachable_sequence_pairs(idx, ("a", "b", "c")) == [
        (-3, "a"),
        (-2, "b"),
        (-1, "c"),
    ]


def test_reachable_pairs_tracked_bounds(space):
    assert _reachable_indices(SymbolicBoundedInt("nonneg", int, 0, 5)) == [0, 1, 2]
    assert _reachable_indices(SymbolicBoundedInt("neg", int, -5, -1)) == [-3, -2, -1]


def test_reachable_pairs_bool_key(space):
    b = proxy_for_type(bool, "b")
    assert _reachable_indices(b) == [0, 1, 2]


def test_sequence_subscript_with_negative_only_key(space):
    a = (5, -5, -2)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i < 0)
        space.add(i >= -3)
        result = a[i]
        assert space.is_possible(result == 5)
        assert space.is_possible(result == -2)
        space.add(i == -1)
        assert not space.is_possible(result == 5)


def test_sequence_subscript_out_of_range_negative_raises(space):
    a = (2, 0, 5)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i == -4)
        with pytest.raises(IndexError):
            a[i]


def test_sequence_subscript_out_of_range_positive_raises(space):
    a = (2, 0, 5)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i == 3)
        with pytest.raises(IndexError):
            a[i]


def test_sequence_subscript_out_of_range_is_reachable():
    a = (2, 0, 5)

    def f(i: int) -> int:
        """
        pre: i < 4
        post: True
        """
        return a[i]

    check_states(f, MessageType.EXEC_ERR)


def test_dict_index(space):
    a = {"two": 2, "four": 4, "six": 6}
    x = proxy_for_type(str, "x")
    with ResumedTracing():
        space.add(any([x == k for k in a]))
        assert space.is_possible(a[x] == 4)


def test_dict_index_without_realization(space):
    class WithMeta(metaclass=ABCMeta):
        pass

    space.extra(ModelingDirector).global_representations[float] = RealBasedSymbolicFloat
    a = {
        -1: WithMeta,
        #   ^ tests regression: isinstance(WithMeta(), type) but type(WithMeta) != type
        0: list,
        1.0: 10.0,
        2: 20,
        3: 30,
        4: 40,
        ("complex", "key"): 50,
        6: math.inf,
        7: math.inf,
    }
    int_key = proxy_for_type(int, "int_key")
    int_key2 = proxy_for_type(int, "int_key2")
    int_key3 = proxy_for_type(int, "int_key3")
    float_key = RealBasedSymbolicFloat("float_key")
    float_key2 = RealBasedSymbolicFloat("float_key2")
    with ResumedTracing():
        # Try some concrete values out first:
        assert a[("complex", "key")] == 50
        assert a[6] == float("inf")
        try:
            a[42]
            assert False, "Expected KeyError for missing key 42"
        except KeyError:
            pass

        space.add(2 <= int_key)
        space.add(int_key <= 4)
        int_result = a[int_key]
        assert space.is_possible(int_result == 20)
        assert space.is_possible(int_result == 40)
        assert not space.is_possible(int_result == 10)
        space.add(float_key == 1.0)
        float_result = a[float_key]
        assert space.is_possible(float_result == 10.0)
        assert not space.is_possible(float_result == 42.0)
        space.add(float_key2 == 2.0)
        float_result2 = a[float_key2]
        assert space.is_possible(float_result2 == 20)
        space.add(int_key2 == 0)
        int_result2 = a[int_key2]
        assert int_result2 == list
        space.add(any([int_key3 == 6, int_key3 == 7]))
        inf_result = a[int_key3]
        assert inf_result is math.inf
    assert type(float_result) is not float
    assert type(float_result2) is not int
    assert type(int_result2) is not type


def test_dict_symbolic_index_miss(space):
    a = {6: 60, 7: 70}
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x <= 4)
        with pytest.raises(KeyError):
            result = a[x]


def test_concrete_list_with_symbolic_index_simple(space):
    haystack = [False] * 13 + [True] + [False] * 11

    idx = proxy_for_type(int, "idx")
    with ResumedTracing():
        space.add(0 <= idx)
        space.add(idx < len(haystack))
        ret = haystack[idx]
        assert space.is_possible(idx == 13)
        assert space.is_possible(idx == 12)
        space.add(ret)
        assert not space.is_possible(idx == 12)


def test_concrete_list_with_symbolic_index_unhashable_values(space):
    o1 = dict()
    options = [o1, o1, o1]
    idx = proxy_for_type(int, "idx")
    with ResumedTracing():
        space.add(0 <= idx)
        space.add(idx < 3)
        ret = options[idx]
        assert ret is o1
        assert space.is_possible(idx == 0)
        assert space.is_possible(idx == 2)


def test_dict_key_containment():
    abc = {"two": 2, "four": 4, "six": 6}

    def numstr(x: str) -> bool:
        """
        post: _
        """
        return x not in abc

    check_states(numstr, POST_FAIL)


@pytest.mark.parametrize(
    "container",
    [
        frozenset(["two", "four"]),
        {"two": 2, "four": 4}.keys(),
    ],
)
def test_hashed_container_containment(container):
    def f(x: str) -> bool:
        """
        post: _
        """
        return x not in container

    check_states(f, POST_FAIL)


def test_dict_items_containment():
    items = {"two": 2, "four": 4}.items()

    def f(x: str, y: int) -> bool:
        """
        post: _
        """
        return (x, y) not in items

    check_states(f, POST_FAIL)


def test_dict_items_containment_with_unhashable_value():
    items = {"two": []}.items()

    def f(x: str) -> bool:
        """
        post: _
        """
        return (x, []) not in items

    check_states(f, POST_FAIL)


def test_dict_keys_equality():
    def f(d: Dict[int, int]) -> bool:
        """
        post: _
        """
        return d.keys() != {12345: 0, 67890: 0}.keys()

    check_states(f, POST_FAIL)


def test_dict_items_equality():
    def f(d: Dict[int, int]) -> bool:
        """
        post: _
        """
        return d.items() != {12345: 6, 67890: 8}.items()

    check_states(f, POST_FAIL)


_SET_OPERATORS = {
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "-": lambda a, b: a - b,
    "^": lambda a, b: a ^ b,
}


@pytest.mark.parametrize("op", _SET_OPERATORS.keys())
@pytest.mark.parametrize("view", ["keys", "items"])
def test_dict_view_operator_with_symbolic_right_operand(view, op):
    apply_op = _SET_OPERATORS[op]
    concrete = getattr({12345: 6, 67890: 8}, view)()
    expected = apply_op(concrete, getattr({12345: 6, 11111: 2}, view)())

    def f(d: Dict[int, int]) -> bool:
        """
        post: _
        """
        return apply_op(concrete, getattr(d, view)()) != expected

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("op", _SET_OPERATORS.keys())
def test_dict_view_operator_with_symbolic_list_right_operand(op):
    apply_op = _SET_OPERATORS[op]
    concrete = {12345: 6, 67890: 8}.keys()
    expected = apply_op(concrete, [12345])

    def f(xs: List[int]) -> bool:
        """
        post: _
        """
        return apply_op(concrete, xs) != expected

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("op", _SET_OPERATORS.keys())
@pytest.mark.parametrize(
    "view,make_right",
    [
        ("keys", lambda x: [x]),
        ("keys", lambda x: (x,)),
        ("items", lambda x: [(x, 6)]),
    ],
    ids=["keys-list", "keys-tuple", "items-list"],
)
def test_dict_view_operator_with_concrete_container_of_symbolics(op, view, make_right):
    apply_op = _SET_OPERATORS[op]
    concrete = getattr({12345: 6, 67890: 8}, view)()
    expected = apply_op(concrete, make_right(12345))

    def f(x: int) -> bool:
        """
        post: _
        """
        return apply_op(concrete, make_right(x)) != expected

    check_states(f, POST_FAIL)


def test_dict_view_operator_with_symbolic_non_iterable_right_operand():
    with standalone_statespace:
        with NoTracing():
            x = proxy_for_type(int, "x")
        with pytest.raises(TypeError):
            {1: 2}.keys() & x


def _inplace_add(left, right):
    left += right
    return left


def _inplace_and(left, right):
    left &= right
    return left


def _inplace_or(left, right):
    left |= right
    return left


def _inplace_sub(left, right):
    left -= right
    return left


def _inplace_xor(left, right):
    left ^= right
    return left


_INPLACE_SET_OPERATORS = {
    "&=": _inplace_and,
    "|=": _inplace_or,
    "-=": _inplace_sub,
    "^=": _inplace_xor,
}


@pytest.mark.parametrize(
    "right_type,right_value",
    [(List[int], [1, 2]), (Tuple[int, ...], (1, 2)), (str, "ab")],
    ids=["list", "tuple", "str"],
)
def test_inplace_add_extends_real_list(space, right_type, right_value):
    left = [0]
    right = proxy_for_type(right_type, "right")
    with ResumedTracing():
        space.add(right == right_value)
        result = _inplace_add(left, right)
    assert result is left
    assert deep_realize(left) == _inplace_add([0], right_value)


def test_inplace_add_keeps_list_items_symbolic(space):
    left = [0]
    alias = left
    right = proxy_for_type(List[int], "right")
    with ResumedTracing():
        space.add(len(right) == 1)
        left += right
        assert len(alias) == 2
        assert space.is_possible(alias[1] == 5)
        assert space.is_possible(alias[1] != 5)


def test_inplace_add_on_attribute_and_item_targets(space):
    class Holder:
        pass

    holder = Holder()
    holder.items = attribute_alias = [0]
    table = {"key": [0]}
    item_alias = table["key"]
    right = proxy_for_type(List[int], "right")
    with ResumedTracing():
        space.add(right == [1, 2])
        holder.items += right
        table["key"] += right
    assert holder.items is attribute_alias
    assert table["key"] is item_alias
    assert deep_realize(attribute_alias) == [0, 1, 2]
    assert deep_realize(item_alias) == [0, 1, 2]


def test_inplace_add_extends_real_bytearray(space):
    left = bytearray(b"a")
    right = proxy_for_type(bytes, "right")
    with ResumedTracing():
        space.add(right == b"bc")
        result = _inplace_add(left, right)
    assert result is left
    assert left == bytearray(b"abc")


@pytest.mark.parametrize("right_type", [Set[int], FrozenSet[int]])
@pytest.mark.parametrize("op", _INPLACE_SET_OPERATORS.keys())
def test_inplace_set_operator_mutates_real_set(space, op, right_type):
    apply_op = _INPLACE_SET_OPERATORS[op]
    left = {1, 5}
    right = proxy_for_type(right_type, "right")
    with ResumedTracing():
        space.add(right == {1, 2})
        result = apply_op(left, right)
    assert result is left
    assert left == apply_op({1, 5}, {1, 2})


def test_inplace_add_is_visible_through_alias():
    def f(xs: List[int]) -> bool:
        """
        post: _
        """
        a = [0]
        b = a
        a += xs
        return len(b) == len(xs) + 1

    check_states(f, CANNOT_CONFIRM)


def test_inplace_add_through_alias_finds_counterexample():
    def f(xs: List[int]) -> bool:
        """
        post: _
        """
        a = [0]
        b = a
        a += xs
        return len(b) == 1

    check_states(f, POST_FAIL)


def test_dict_comprehension_basic():
    with standalone_statespace as space:
        with NoTracing():
            x = proxy_for_type(int, "x")
        space.add(x >= 40)
        space.add(x < 50)
        d = {k: v for k, v in ((35, 3), (x, 4))}
        with NoTracing():
            assert type(d) is not dict
        for k in d:
            if k == 35:
                continue
            with NoTracing():
                assert type(k) is not int
            assert space.is_possible(k == 43)
            assert space.is_possible(k == 48)


def test_dict_comprehension_traces_during_custom_hash():
    class FancyCompare:
        def __init__(self, mystr: str):
            self.mystr = mystr

        def __eq__(self, other):
            return (
                isinstance(other, FancyCompare)
                and "".join([self.mystr, ""]) == other.mystr
            )

        def __hash__(self):
            return hash(self.mystr)

    with standalone_statespace as space:
        with NoTracing():
            mystr = proxy_for_type(str, "mystr")
        # NOTE: If tracing isn't on when we call FancyCompare.__eq__, we'll get an
        # exception here:
        d = {x: 42 for x in [FancyCompare(mystr), FancyCompare(mystr)]}
        # There is only one item:
        assert len(d) == 1
        # TODO: In theory, we shouldn't need to realize the string here (but we are):
        # assert space.is_possible(mystr.__len__() == 0)
        # assert space.is_possible(mystr.__len__() == 1)


def test_dict_comprehension_e2e():
    def f(ls: List[int]) -> dict:
        """
        post: 4321 not in __return__
        """
        return {i: i for i in ls}

    check_states(f, POST_FAIL)


@pytest.mark.skipif(
    sys.version_info >= (3, 13), reason="Negation opcode changed; TODO: fix!"
)
def test_not_operator_on_bool():
    with standalone_statespace as space:
        with NoTracing():
            boolval = proxy_for_type(bool, "boolval")
        inverseval = not boolval
        assert space.is_possible(inverseval)
        with NoTracing():
            assert type(inverseval) is not bool
            assert not space.is_possible(smt.and_(boolval.var, inverseval.var))


def test_not_operator_on_non_bool():
    with standalone_statespace as space:
        with NoTracing():
            intlist = proxy_for_type(List[int], "intlist")
        space.add(intlist.__len__() == 0)
        notList = not intlist
        with NoTracing():
            assert notList


def test_set_comprehension_basic():
    with standalone_statespace as space:
        with NoTracing():
            x = proxy_for_type(int, "x")
        space.add(x >= 40)
        space.add(x < 50)
        result_set = {k for k in (35, x)}
        with NoTracing():
            assert type(result_set) is not set
        for k in result_set:
            if k == 35:
                continue
            with NoTracing():
                assert type(k) is not int
            assert space.is_possible(k == 43)
            assert space.is_possible(k == 48)


def test_set_comprehension_e2e():
    def f(s: Set[int]) -> Set:
        """
        post: 4321 not in __return__
        """
        return {i for i in s}

    check_states(f, POST_FAIL)


def test_trace_disabling_at_jump_targets(space):
    # This replicates a corruption of the interpreter stack in 3.12
    # under a specific bytecode layout.
    #
    # The origial issue was caused by neglecting to keep sys.monitor probes
    # alive (for post-op callbacks) that could be jumped to from other
    # locations.
    _global_type_lookupx = {
        1: 1,
        bool: 2,
        3: 3,
    }
    with ResumedTracing():
        _ = {
            k: v
            for k, v in _global_type_lookupx.items()  # <- a new line has to be here (yes, the generated bytecode differs!)
            if k == bool  # The iteration filter needs to alternate
        }


def test_identity_operator_on_booleans():
    with standalone_statespace as space:
        with NoTracing():
            b1 = proxy_for_type(bool, "b1")
        space.add(b1)
        assert b1 is True


def test_identity_operator_does_not_realize_on_differing_types():
    with standalone_statespace as space:
        with NoTracing():
            b1 = proxy_for_type(bool, "b1")
            choices_made_at_start = len(space.choices_made)
        space.add(b1)
        fourty_two = 42  # assignment just to avoid lint errors
        b1 is fourty_two
        assert len(space.choices_made) == choices_made_at_start


class IExplodeOnRepr:
    def __repr__(self):
        raise ValueError("boom")


def test_postop_callback_skipped_on_exception_handler_jump(space):
    with ResumedTracing():
        elements = IExplodeOnRepr()
        try:
            ret = f"these are them: {elements!r}"
        except ValueError:  # pragma: no cover
            ret = None
        # need to do something(anything) with elements so that it's on the stack:
        type(elements)


def test_fstring_repr_does_not_short_circuit():
    def f(x: int) -> str:
        """post: _ != "v=1234" """
        return f"v={x!r}"

    skipped = []

    def record(fn, *a, **kw):
        return_type = consider_shortcircuit(fn, *a, **kw)
        if return_type is not None:
            skipped.append(fn.__name__)
        return return_type

    with patch("crosshair.core.consider_shortcircuit", record):
        check_states(f, POST_FAIL)
    assert skipped == []


@dataclasses.dataclass
class Point:
    x: int
    y: int


def _match_builtin(o: object) -> bool:
    """post: _"""
    match o:
        case str():
            return False
    return True


def _match_later_case(o: object) -> bool:
    """post: _"""
    match o:
        case int():
            return True
        case str("ab"):
            return False
    return True


def _match_captured_value(o: object) -> bool:
    """post: _"""
    match o:
        case int() | str() as value:
            return value != 42
    return True


def _match_attributes(o: object) -> bool:
    """post: _"""
    match o:
        case Point(3, y=y):
            return y != 5
    return True


def _match_nested(items: List[object]) -> bool:
    """post: _"""
    match items:
        case [int(), str(s)]:
            return s != "a"
    return True


@pytest.mark.parametrize(
    "fn",
    [
        _match_builtin,
        _match_later_case,
        _match_captured_value,
        _match_attributes,
        _match_nested,
    ],
)
def test_class_pattern_on_unknown_type(fn):
    check_states(fn, POST_FAIL)


def test_class_pattern_keeps_identity(space):
    o = proxy_for_type(object, "o")
    with ResumedTracing():
        space.add(isinstance(o, int))
        match o:
            case str():
                assert False
            case int(captured):
                assert captured is o
            case _:
                assert False


def test_class_pattern_with_too_many_positionals(space):
    o = proxy_for_type(object, "o")
    with ResumedTracing():
        space.add(isinstance(o, int))
        with pytest.raises(TypeError, match="1 positional sub-pattern"):
            match o:
                case int(_, _):
                    pass
