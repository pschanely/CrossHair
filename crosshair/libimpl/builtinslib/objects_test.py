import collections.abc
import copy
import dataclasses
import enum
import numbers
import re
import sys
import typing
from typing import (
    Callable,
    List,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
    get_type_hints,
)

import pytest

from crosshair.core import (
    analyze_function,
    deep_realize,
    proxy_for_type,
    realize,
    standalone_statespace,
)
from crosshair.core_and_libs import run_checkables
from crosshair.libimpl.builtinslib.objects import SymbolicObject
from crosshair.statespace import (
    CANNOT_CONFIRM,
    EXEC_ERR,
    POST_FAIL,
    MessageType,
    StateSpace,
)
from crosshair.test_util import check_messages, check_states
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import CrossHairValue, EmulatesTypeAttributes


class Cat:
    def size(self) -> int:
        return 1


class BiggerCat(Cat):
    def size(self) -> int:
        return 2


@dataclasses.dataclass
class SmokeDetector:
    """inv: not (self._is_plugged_in and self._in_original_packaging)"""

    _in_original_packaging: bool
    _is_plugged_in: bool

    def signaling_alarm(self, air_samples: List[str]) -> bool:
        """
        pre: self._is_plugged_in
        post: implies('smoke' in air_samples, _ == True)
        """
        return "smoke" in air_samples


class Annotated2d:
    x: int
    y: int


def test_symbolic_type_reports_realized_doc(space):
    t = proxy_for_type(type, "t")
    with ResumedTracing():
        doc = t.__doc__
    assert doc == realize(t).__doc__


def test_object_deep_realize():
    @dataclasses.dataclass
    class Container:
        contents: int

    with standalone_statespace as space, NoTracing():
        a = SymbolicObject("a", Container)
        shallow = realize(a)
        assert type(shallow) is Container
        assert type(shallow.contents) is not int
        deep = deep_realize(a)
        assert type(deep) is Container
        assert type(deep.contents) is int


def test_type_issubclass_ok(space: StateSpace) -> None:
    typ = proxy_for_type(Type[SmokeDetector], "typ")
    with ResumedTracing():
        sub_ok = issubclass(typ, SmokeDetector)
    # issubclass on a symbolic Type[...] stays a CrossHair boolean until realize.
    assert isinstance(sub_ok, CrossHairValue)
    assert realize(sub_ok)


def test_type_can_be_a_subclass() -> None:
    def f(typ: Type[Cat]):
        """post: _ == "<class '__main__.Cat'>" """
        return str(typ)

    # False when the type is instantiated as "BiggerCat":
    check_states(f, POST_FAIL)


def test_type_issubclass_fail() -> None:
    def f(typ: Type):
        """post: _"""
        return issubclass(typ, str)

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("types", [int | str, Union[int, str], Optional[str]])
def test_isinstance_of_union_on_unknown_type(types):
    def f(o: object) -> bool:
        """post: _"""
        return not isinstance(o, types) or o != "ab"

    check_states(f, POST_FAIL)


@pytest.mark.parametrize(
    "types",
    [
        Union[int, List[int]],
        int | list[int],
        (int, List[int]),
        pytest.param(
            typing.Union,
            marks=pytest.mark.skipif(
                sys.version_info >= (3, 14), reason="typing.Union is a class"
            ),
        ),
    ],
)
def test_isinstance_of_unusable_classinfo_on_unknown_type(types):
    def f(o: object) -> bool:
        """post: True"""
        return isinstance(o, types)

    check_states(f, EXEC_ERR)


def test_issubclass_of_union_on_symbolic_type():
    def f(t: Type[Cat]) -> bool:
        """post: _"""
        return not issubclass(t, BiggerCat | int)

    check_states(f, POST_FAIL)


def test_type_symbolics_without_literal_types() -> None:
    def f(typ1: Type, typ2: Type[bool], typ3: Type):
        """post: implies(_, issubclass(typ1, typ3))"""
        # The counterexample we expect: typ1==str typ2==bool typ3==int
        return issubclass(typ2, typ3) and typ2 != typ3

    check_states(
        f,
        POST_FAIL,
    )


def test_type_instance_creation(space: StateSpace) -> None:
    t = proxy_for_type(Type[Cat], "t")
    with ResumedTracing():
        inst = t()
        assert inst.size() > 0


def test_enum_defined_in_analyzed_code():
    def f(x: int) -> bool:
        """post: _"""

        class Color(enum.Enum):
            RED = 1
            BLUE = 2

        return x not in (1, 2) or Color(x) is not Color.BLUE

    check_states(f, POST_FAIL)


def test_class_from_dict_call(space):
    class Base:
        def __init_subclass__(cls, **kwargs):
            cls.kwargs = kwargs

    with ResumedTracing():
        cls = type.__new__(type, "A", (Base,), dict(x=1), y=2)
        assert vars(cls)["x"] == 1
        assert vars(cls)["kwargs"] == {"y": 2}
    assert cls.__module__ == __name__


def test_type_call_with_dict_call(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        cls = type("A", (), dict(x=x))
    assert cls.__module__ == __name__
    assert vars(cls)["x"] is x


def test_class_with_symbolic_qualname(space):
    qualname = proxy_for_type(str, "qualname")
    with ResumedTracing():
        space.add(qualname == "B")
        cls = type.__new__(type, "A", (), dict(__qualname__=qualname))
    assert cls.__qualname__ == "B"


def test_type_passes_keywords_to_init_subclass(space) -> None:
    tags = []

    class Base:
        def __init_subclass__(cls, tag):
            tags.append(tag)

    with ResumedTracing():
        type("Child", (Base,), {}, tag="x")
    assert tags == ["x"]


def test_type_annotations_delegate_to_realized_type(space) -> None:
    t = proxy_for_type(Type[Annotated2d], "t")
    with ResumedTracing():
        assert t.__annotations__ == {"x": int, "y": int}


def test_callable_annotations_are_empty(space) -> None:
    f = proxy_for_type(Callable[[int], int], "f")
    with ResumedTracing():
        assert f.__annotations__ == {}


def test_type_comparison() -> None:
    def f(t: Type) -> bool:
        """post: _"""
        return t == int

    check_states(f, POST_FAIL)


def test_type_as_bool(space: StateSpace) -> None:
    t = proxy_for_type(Type, "t")
    with ResumedTracing():
        assert bool(t)


def test_type_generic_object_and_type() -> None:
    def f(thing: object, detector_kind: Type[SmokeDetector]):
        """post: True"""
        if isinstance(thing, detector_kind):
            return thing._is_plugged_in
        return False

    check_states(f, CANNOT_CONFIRM)


def test_object___eq__() -> None:
    def f(thing: object, i: int):
        """post: not _"""
        return thing == i

    check_states(f, POST_FAIL)


def test_object_get_type_hints(space: StateSpace) -> None:
    typ = proxy_for_type(type, "typ")
    with ResumedTracing():
        get_type_hints(typ)


@pytest.mark.parametrize(
    "typ",
    [int, float, bool, str, bytes, list, dict, set, tuple, range],
)
def test_builtin_symbolics_reject_get_type_hints(space: StateSpace, typ) -> None:
    # Touching ABC __annotations__ populates __annotations__ = {} on the ABCs in
    # Python 3.10+; symbolic instances must still mirror the emulated type.
    _ = numbers.Integral.__annotations__
    _ = collections.abc.MutableMapping.__annotations__
    _ = collections.abc.MutableSequence.__annotations__
    _ = collections.abc.MutableSet.__annotations__
    val = proxy_for_type(typ, "val")
    with ResumedTracing():
        assert not hasattr(val, "__annotations__")
        with pytest.raises(TypeError):
            get_type_hints(val)


def test_annotated_instance_emulates_class_annotations(space: StateSpace) -> None:
    class ExplicitAnnotations:
        __annotations__ = {"x": int, "y": int}

    class EmulatedExplicit(EmulatesTypeAttributes):
        def __ch_pytype__(self):
            return ExplicitAnnotations

    val = proxy_for_type(Annotated2d, "val")
    emulated = EmulatedExplicit()
    with ResumedTracing():
        assert get_type_hints(emulated) == {"x": int, "y": int}
        if hasattr(Annotated2d(), "__annotations__"):
            assert get_type_hints(val) == {"x": int, "y": int}
        else:
            with pytest.raises(TypeError):
                get_type_hints(val)


def test_object_with_comparison():
    def f(obj):
        """post: _"""
        return obj != b"abc"

    check_states(f, POST_FAIL)


def test_object_addition():
    def f(a, b):
        """post: True"""
        return a + b

    actual, expected = check_messages(
        analyze_function(f),
        state=MessageType.EXEC_ERR,
        # We check the message here, because we used to produce an
        # (incorrect) counterexample of f('', '')
        # See https://github.com/pschanely/CrossHair/issues/235
        message="TypeError:  when calling f('', 0)",
    )
    assert actual == expected


def test_callable_zero_args() -> None:
    def f(size: int, initializer: Callable[[], int]) -> Tuple[int, ...]:
        """
        pre: size >= 1
        post: _[0] != 707
        """
        return tuple(initializer() for _ in range(size))

    check_states(f, POST_FAIL)


@pytest.mark.smoke
def test_callable_one_arg() -> None:
    def f(size: int, mapfn: Callable[[int], int]) -> Tuple[int, ...]:
        """
        pre: size >= 1
        post: _[0] != 707
        """
        return tuple(mapfn(i) for i in range(size))

    check_states(f, POST_FAIL)


def test_callable_two_args() -> None:
    def f(i: int, c: Callable[[int, int], int]) -> int:
        """post: _ != i"""
        return c(i, i)

    check_states(f, POST_FAIL)


def test_callable_as_bool(space) -> None:
    fn = proxy_for_type(Callable[[int], int], "fn")
    with ResumedTracing():
        assert bool(fn)


def test_callable_can_return_different_values(space) -> None:
    fn = proxy_for_type(Callable[[], int], "fn")
    with ResumedTracing():
        first_return = fn()
        second_return = fn()
        returns_are_equal = first_return == second_return
        returns_are_not_equal = first_return != second_return
    assert space.is_possible(returns_are_equal)
    assert space.is_possible(returns_are_not_equal)


def test_callable_copy_after_exhaustion(space) -> None:
    fn = proxy_for_type(Callable[[], int], "fn")
    with ResumedTracing():
        space.add(len(fn.values) == 1)
        first_return = fn()
        fn()
        with NoTracing():
            fn_copy = copy.copy(fn)
        returns_can_differ = fn_copy() != first_return
    assert not space.is_possible(returns_can_differ)


@pytest.mark.smoke
def test_callable_repr() -> None:
    def f(f1: Callable[[int], int]) -> int:
        """post: _ != 1234"""
        return f1(4)

    messages = run_checkables(analyze_function(f))
    assert len(messages) == 1
    assert re.compile(
        r"false when calling f\(.*lambda.*\(which returns 1234\)"
    ).fullmatch(messages[0].message)


def test_callable_with_typevar_in_args() -> None:
    T = TypeVar("T")

    def f(a: Callable[[T], int], x: T) -> int:
        """post: _ != 42"""
        return a(x)

    check_states(f, POST_FAIL)


def test_callable_with_typevar_in_return() -> None:
    T = TypeVar("T")

    def f(a: Callable[[int], T], x: int) -> T:
        """post: _"""
        return a(x)

    check_states(f, POST_FAIL)
