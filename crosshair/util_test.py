import ast
import sys
import traceback
import types
from dataclasses import dataclass
from enum import Enum
from inspect import signature
from typing import Union

import pytest

from crosshair.tracers import PatchingModule
from crosshair.util import (
    CrossHairInternal,
    DynamicScopeVar,
    eval_friendly_repr,
    format_boundargs,
    import_module,
    imported_alternative,
    is_pure_python,
    renamed_function,
    sourcelines,
)


def test_is_pure_python_functions():
    assert is_pure_python(is_pure_python)
    assert not is_pure_python(map)


def test_is_pure_python_classes():
    class RegularClass:
        pass

    class ClassWithSlots:
        __slots__ = ("x",)

    assert is_pure_python(RegularClass)
    assert is_pure_python(ClassWithSlots)
    assert not is_pure_python(list)


def test_is_pure_python_other_stuff():
    assert is_pure_python(7)
    assert is_pure_python(pytest)


def test_dynamic_scope_var_basic():
    var = DynamicScopeVar(int, "height")
    assert var.get_if_in_scope() is None
    with var.open(7):
        assert var.get() == 7
        assert var.get_if_in_scope() == 7
    assert var.get_if_in_scope() is None


def test_dynamic_scope_var_error_cases():
    var = DynamicScopeVar(int, "height")
    with var.open(100):
        with pytest.raises(AssertionError, match="Already in a height context"):
            with var.open(500, reentrant=False):
                pass
    with pytest.raises(AssertionError, match="Not in a height context"):
        var.get()


def test_dynamic_scope_var_with_exception():
    var = DynamicScopeVar(int, "height")
    try:
        with var.open(7):
            raise NameError()
    except NameError:
        pass
    assert var.get_if_in_scope() is None


class _UnhashableModule(types.ModuleType):
    __hash__ = None  # type: ignore[assignment]


def test_import_module_with_unhashable_entry_in_sys_modules():
    # Pyodide keeps JS-backed entries in sys.modules that cannot be hashed.
    name = "crosshair_unhashable_module_fixture"
    sys.modules[name] = _UnhashableModule(name)
    try:
        assert import_module("heapq") is sys.modules["heapq"]
    finally:
        del sys.modules[name]


def test_imported_alternative():
    import heapq

    assert type(heapq.heapify) == types.BuiltinFunctionType
    with imported_alternative("heapq", ("_heapq",)):
        assert type(heapq.heapify) == types.FunctionType
    assert type(heapq.heapify) == types.BuiltinFunctionType


class UnhashableCallable:
    def __hash__(self):
        raise CrossHairInternal("Do not hash")

    def __call__(self):
        return 42


def test_sourcelines_on_unhashable_callable():
    # Ensure we never trigger hashing when getting source code.
    sourcelines(UnhashableCallable())


def eat_things(p1, *varp, kw1=4, kw2="default", **varkw):
    pass


def test_format_boundargs():
    bound = signature(eat_things).bind(1, 2, 3, kw2=5, other=6)
    assert format_boundargs(bound) == "1, 2, 3, kw1=4, kw2=5, other=6"


def test_format_boundargs_without_varargs():
    """A plain bind() that leaves *args/**kwargs unbound must not crash
    (regression: the unbound varargs fell back to inspect._empty)."""
    bound = signature(eat_things).bind(1)
    assert format_boundargs(bound) == "1, kw1=4, kw2='default'"


class Color(Enum):
    RED = 0


@dataclass
class Pair:
    x: Union["Pair", type, None] = None
    y: Union["Pair", type, None] = None


@pytest.fixture
def repr_tracing():
    from crosshair.opcode_intercept import FormatValueInterceptor
    from crosshair.tracers import COMPOSITE_TRACER, NoTracing, PushedModule

    with (
        COMPOSITE_TRACER,
        PushedModule(PatchingModule()),
        PushedModule(FormatValueInterceptor()),
        NoTracing(),
    ):
        yield


def test_eval_friendly_repr(repr_tracing):
    # Class
    assert eval_friendly_repr(Color) == "Color"
    # Pure-python method:
    assert (
        eval_friendly_repr(UnhashableCallable.__hash__) == "UnhashableCallable.__hash__"
    )
    # Builtin function:
    assert eval_friendly_repr(print) == "print"
    # Object:
    assert eval_friendly_repr(object()) == "object()"
    # Special float values:
    assert eval_friendly_repr(float("nan")) == 'float("nan")'
    # Complex:
    assert eval_friendly_repr(1 + 2j) == "complex(1.0, 2.0)"
    # MethodDescriptorType
    assert isinstance(str.join, types.MethodDescriptorType)
    assert eval_friendly_repr(str.join) == "str.join"
    # enums:
    assert eval_friendly_repr(Color.RED) == "Color.RED"
    # basic dataclass
    assert eval_friendly_repr(Pair(None, None)) == "Pair(x=None, y=None)"
    # do not attempt to re-use ReferencedIdentifiers
    assert eval_friendly_repr(Pair(Pair, Pair)) == "Pair(x=Pair, y=Pair)"
    # Preserve identical objects
    a = Pair()
    assert eval_friendly_repr(Pair(a, a)) == "Pair(x=(v1:=Pair(x=None, y=None)), y=v1)"

    # We return to original repr() behaviors afterwards:
    assert repr(float("nan")) == "nan"
    assert repr(Color.RED) == "<Color.RED: 0>"


_COMPLEX_PARTS = [float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 1.0]


@pytest.mark.parametrize("real", _COMPLEX_PARTS)
@pytest.mark.parametrize("imag", _COMPLEX_PARTS)
def test_eval_friendly_repr_of_complex(repr_tracing, real, imag):
    value = complex(real, imag)
    assert repr(eval(eval_friendly_repr(value))) == repr(value)


class Wrapper:
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __repr__(self):
        return f"Wrapper({self.transform(repr(self.items))})"


@pytest.mark.parametrize(
    "transform,item_repr",
    [
        (str, "[1, 2]"),  # type: ignore[list-item]
        (repr, "'[1, 2]'"),
        (ascii, "'[1, 2]'"),
        (str.strip, "[1, 2]"),
        (lambda s: " ".join(s.split()), "[1, 2]"),
    ],
    ids=["unchanged", "repr", "ascii", "strip", "split"],
)
def test_eval_friendly_repr_of_transformed_nested_repr(
    repr_tracing, transform, item_repr
):
    wrapper = Wrapper([1, 2], transform)
    assert eval_friendly_repr(wrapper) == f"Wrapper({item_repr})"
    aliased = item_repr.replace("[1, 2]", "(v1:=[1, 2])")
    assert (
        eval_friendly_repr(Pair(wrapper, wrapper.items))
        == f"Pair(x=Wrapper({aliased}), y=v1)"
    )


def test_eval_friendly_repr_of_nested_aliases(repr_tracing):
    inner = Pair()
    outer = Pair(inner)
    result = eval_friendly_repr(Pair(outer, Pair(outer, inner)))
    assert result == (
        "Pair(x=(v1:=Pair(x=(v2:=Pair(x=None, y=None)), y=None)), y=Pair(x=v1, y=v2))"
    )
    ast.parse(result)


def test_eval_friendly_repr_beyond_digit_limit(small_int_str_digit_limit):
    from crosshair.tracers import COMPOSITE_TRACER, NoTracing, PushedModule

    with COMPOSITE_TRACER, PushedModule(PatchingModule()), NoTracing():
        assert eval_friendly_repr(10**700) == hex(10**700)
        assert eval_friendly_repr(-(10**700)) == hex(-(10**700))


def test_renamed_function():
    def crash_on_seven(x):
        if x == 7:
            raise IOError
        return x

    hello = renamed_function(crash_on_seven, "hello")
    hello(6)
    try:
        hello(7)
    except IOError as e:
        assert traceback.extract_tb(e.__traceback__)[-1].name == "hello"
