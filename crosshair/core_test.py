import abc
import dataclasses
import enum
import functools
import importlib
import inspect
import math
import re
import sys
import time
from typing import *
from unittest.mock import patch

import pytest  # type: ignore
import typing_extensions

import crosshair
from crosshair import core_and_libs, type_repo
from crosshair.condition_parser import Conditions
from crosshair.core import (
    consider_shortcircuit,
    deep_realize,
    get_constructor_signature,
    is_deeply_immutable,
    proxy_for_class,
    proxy_for_type,
    run_checkables,
    with_symbolic_self,
)
from crosshair.core_and_libs import (
    AnalysisKind,
    List,
    MessageType,
    analyze_any,
    analyze_class,
    analyze_function,
    standalone_statespace,
)
from crosshair.fnutil import FunctionInfo, walk_qualname
from crosshair.libimpl.builtinslib import (
    ModelingDirector,
    RealBasedSymbolicFloat,
    SymbolicBool,
    SymbolicInt,
)
from crosshair.libimpl.builtinslib.sequences import SymbolicRange
from crosshair.libimpl.builtinslib.strings import AnySymbolicStr
from crosshair.options import DEFAULT_OPTIONS, AnalysisOptionSet
from crosshair.statespace import (
    CANNOT_CONFIRM,
    CONFIRMED,
    EXEC_ERR,
    POST_ERR,
    POST_FAIL,
    StateSpaceCounter,
    optional_context_statespace,
)
from crosshair.test_util import check_exec_err, check_messages, check_states
from crosshair.tracers import NoTracing, ResumedTracing, is_tracing
from crosshair.util import (
    CrossHairInternal,
    CrosshairUnsupported,
    IgnoreAttempt,
    PathTimeout,
    set_debug,
)

try:
    import icontract
except Exception:
    icontract = None  # type: ignore


@pytest.fixture(autouse=True)
def check_tracer_state():
    assert not is_tracing()
    yield None
    assert not is_tracing()


@dataclasses.dataclass
class Pokeable:
    """
    inv: self.x >= 0
    """

    x: int = 1

    def poke(self) -> None:
        """
        post[self]: True
        """
        self.x += 1

    def wild_pokeby(self, amount: int) -> None:
        """
        post[self]: True
        """
        self.x += amount

    def safe_pokeby(self, amount: int) -> None:
        """
        pre: amount >= 0
        post[self]: True
        """
        self.x += amount


def remove_smallest_with_asserts(numbers: List[int]) -> None:
    assert len(numbers) > 0
    smallest = min(numbers)
    numbers.remove(smallest)
    assert len(numbers) == 0 or min(numbers) > smallest


if icontract:

    @icontract.snapshot(lambda lst: lst[:])
    @icontract.ensure(lambda OLD, lst, value: lst == OLD.lst + [value])
    def icontract_appender(lst: List[int], value: int) -> None:
        lst.append(value)
        lst.append(1984)  # bug

    @icontract.invariant(lambda self: self.x > 0)
    class IcontractA(icontract.DBC):
        def __init__(self) -> None:
            self.x = 10

        @icontract.require(lambda x: x % 2 == 0)
        def weakenedfunc(self, x: int) -> None:
            pass

    @icontract.invariant(lambda self: self.x < 100)
    class IcontractB(IcontractA):
        def break_parent_invariant(self):
            self.x = -1

        def break_my_invariant(self):
            self.x = 101

        @icontract.require(lambda x: x % 3 == 0)
        def weakenedfunc(self, x: int) -> None:
            pass


class ShippingContainer:
    container_weight = 4

    def total_weight(self) -> int:
        """post: _ < 10"""
        return self.cargo_weight() + self.container_weight

    def cargo_weight(self) -> int:
        return 0

    def __repr__(self):
        return type(self).__name__ + "()"


class OverloadedContainer(ShippingContainer):
    """
    We use this example to demonstrate messaging when an override breaks
    the contract of a different method.
    """

    def cargo_weight(self) -> int:
        return 9


class Cat:
    def size(self) -> int:
        return 1


class BiggerCat(Cat):
    def size(self) -> int:
        return 2


class PersonTuple(NamedTuple):
    name: str
    age: int


class PersonWithoutAttributes:
    def __init__(self, name: str, age: int):
        self.name = name
        self.age = age


NOW = 1000


@dataclasses.dataclass
class Person:
    """
    Contains various features that we expect to be successfully checkable.

    inv: True
    """

    name: str
    birth: int

    def _getage(self):
        return NOW - self.birth

    def _setage(self, newage):
        self.birth = NOW - newage

    def _delage(self):
        del self.birth

    age = property(_getage, _setage, _delage, "Age of person")

    def a_regular_method(self):
        """post: True"""

    @classmethod
    def a_class_method(cls, x):
        """post: cls == Person"""

    @staticmethod
    def a_static_method():
        """post: True"""


class AirSample:
    # NOTE: we don't use an enum here because we want to use pure symbolic containers
    # in our tests.
    CLEAN = 0
    SMOKE = 1
    CO2 = 2


@dataclasses.dataclass
class SmokeDetector:
    """inv: not (self._is_plugged_in and self._in_original_packaging)"""

    _in_original_packaging: bool
    _is_plugged_in: bool

    def signaling_alarm(self, air_samples: List[int]) -> bool:
        """
        pre: self._is_plugged_in
        post: implies(AirSample.SMOKE in air_samples, _ == True)
        """
        return AirSample.SMOKE in air_samples


class Measurer:
    def measure(self, x: int) -> str:
        """
        post: _ == self.measure(-x)
        """
        return "small" if x <= 10 else "large"


def _unused_fn(x: int) -> "ClassWithExplicitSignature":
    raise NotImplementedError


class ClassWithExplicitSignature:
    __signature__ = inspect.signature(_unused_fn)

    def __init__(self, *a):
        self.x = a[0]


A_REFERENCED_THING = 42


@dataclasses.dataclass(repr=False)
class ReferenceHoldingClass:
    """
    inv: self.item != A_REFERENCED_THING
    """

    item: str


def fibb(x: int) -> int:
    """
    pre: x>=0
    post[]: _ < 3
    """
    if x <= 2:
        return 1
    r1, r2 = fibb(x - 1), fibb(x - 2)
    ret = r1 + r2
    return ret


def reentrant_precondition(minx: int):
    """pre: reentrant_precondition(minx - 1)"""
    return minx <= 10


def recursive_example(x: int) -> bool:
    """
    pre: x >= 0
    post[]:
        __old__.x >= 0  # just to confirm __old__ works in recursive cases
        _ == True
    """
    if x == 0:
        return True
    else:
        return recursive_example(x - 1)


class RegularInt:
    def __new__(self, num: "int"):
        return num


def test_get_constructor_signature_with_new():
    assert RegularInt(7) == 7
    params = get_constructor_signature(RegularInt).parameters
    assert len(params) == 1
    assert params["num"].name == "num"
    assert params["num"].annotation == int


class NewAndInitWithVarargs:
    def __new__(cls, *args, x: int = 1, **kwargs):
        return super().__new__(cls)

    def __init__(self, x: int, *args, **kwargs):
        self.x = x


def test_get_constructor_signature_intersects_new_and_init():
    params = get_constructor_signature(NewAndInitWithVarargs).parameters
    assert [(p.name, p.kind) for p in params.values()] == [
        ("args", inspect.Parameter.VAR_POSITIONAL),
        ("x", inspect.Parameter.KEYWORD_ONLY),
        ("kwargs", inspect.Parameter.VAR_KEYWORD),
    ]


def test_proxy_alone() -> None:
    def f(pokeable: Pokeable) -> None:
        """
        post[pokeable]: pokeable.x > 0
        """
        pokeable.poke()

    check_states(f, CONFIRMED)


@pytest.mark.parametrize("allow_premature_realization", [True, False])
def test_proxy_for_type_premature_realization(space, allow_premature_realization):
    def realization_heavy_stats():
        names = [f"x{i}" for i in range(20)]
        return StateSpaceCounter(), StateSpaceCounter(
            {f"realize_{n}": 1000 for n in names}
        )

    space.stats_lookahead = realization_heavy_stats
    proxies = [
        proxy_for_type(
            int, f"x{i}", allow_premature_realization=allow_premature_realization
        )
        for i in range(20)
    ]
    any_realized = any(type(p) is int for p in proxies)
    assert any_realized == allow_premature_realization


def test_proxy_in_list() -> None:
    def f(pokeables: List[Pokeable]) -> None:
        """
        pre: len(pokeables) == 1
        post: all(p.x > 0 for p in pokeables)
        """
        for pokeable in pokeables:
            pokeable.poke()

    check_states(f, CONFIRMED)


def test_class_with_explicit_signature(space) -> None:
    # pydantic sets __signature__ on the class, so we look for that as well as on
    # __init__ (see https://github.com/samuelcolvin/pydantic/pull/1034)
    c = proxy_for_type(ClassWithExplicitSignature, "c")
    with ResumedTracing():
        assert space.is_possible(c.x == 42)


def test_preconditioned_init():
    class Penguin:
        _age: int

        def __init__(self, age: int):
            """pre: age >= 1"""
            self._age = age

    def f(p: Penguin) -> int:
        """post: _ != 0"""
        return p._age

    check_states(f, CONFIRMED)


def test_class_proxies_are_created_through_constructor():
    class Penguin:
        can_swim: bool

        def __init__(self):
            self.can_swim = True

    with standalone_statespace as space:
        with NoTracing():  # (because following function resumes tracing)
            p = proxy_for_class(Penguin, "p")
        # `can_swim` is locked to True
        assert p.can_swim is True


def test_exc_handling_doesnt_catch_crosshair_timeout():
    def f(x: int, y: int):
        """post: True"""
        try:
            while x + y <= x + y:
                x += 1
        except Exception as exc:
            raise ValueError(f"I gobble exceptions!")

    check_states(
        f,
        CANNOT_CONFIRM,
        AnalysisOptionSet(per_condition_timeout=0.5, per_path_timeout=0.5),
    )


def test_timeout_during_long_nonbranching_computation():
    def identity(x):
        return x

    def f(x: int):
        """post: True"""
        for i in range(10**9):
            identity(i)

    start = time.monotonic()
    check_states(
        f,
        CANNOT_CONFIRM,
        AnalysisOptionSet(per_condition_timeout=0.5, per_path_timeout=0.5),
    )
    assert time.monotonic() - start < 10


def test_obj_member_fail() -> None:
    def f(foo: Pokeable) -> int:
        """
        pre: 0 <= foo.x <= 4
        post[foo]: _ < 5
        """
        foo.poke()
        foo.poke()
        return foo.x

    check_states(f, POST_FAIL)


def test_obj_member_nochange_ok() -> None:
    def f(foo: Pokeable) -> int:
        """post: _ == foo.x"""
        return foo.x

    check_states(f, CONFIRMED)


def test_obj_member_change_ok() -> None:
    def f(foo: Pokeable) -> int:
        """
        pre: foo.x >= 0
        post[foo]: foo.x >= 2
        """
        foo.poke()
        foo.poke()
        return foo.x

    check_states(f, CONFIRMED)


def test_obj_member_change_detect() -> None:
    def f(foo: Pokeable) -> int:
        """
        pre: foo.x > 0
        post[]: True
        """
        foo.poke()
        return foo.x

    check_states(f, POST_ERR)


def test_old_has_nested_state_on_entry() -> None:
    def f(xs: List[List[int]]) -> None:
        """
        pre: len(xs) == 1
        pre: len(xs[0]) == 1
        post[xs]: len(__old__.xs[0]) == 1 and len(xs[0]) == 0
        """
        xs[0].pop()

    check_states(f, CONFIRMED)


def test_old_has_nested_set_state_on_entry() -> None:
    def f(d: Dict[int, Set[int]]) -> int:
        """
        pre: len(d) == 1
        post[d]: _ == sum(0 in s for s in __old__.d.values())
        """
        n = 0
        for s in d.values():
            n += 0 in s
            s.discard(0)
        return n

    check_states(f, CONFIRMED)


def test_nested_member_change_detect() -> None:
    def f(xs: List[List[int]]) -> None:
        """
        pre: len(xs) == 1
        pre: len(xs[0]) == 1
        post[]: True
        """
        xs[0].pop()

    check_states(f, POST_ERR)


def test_example_second_largest() -> None:
    def second_largest(items: List[int]) -> int:
        """
        pre: len(items) == 3  # (length is to cap runtime)
        post: _ == sorted(items)[-2]
        """
        next_largest, largest = items[:2]
        if largest < next_largest:
            next_largest, largest = largest, next_largest

        for item in items[2:]:
            if item > largest:
                largest, next_largest = (item, largest)
            elif item > next_largest:
                next_largest = item
        return next_largest

    check_states(second_largest, CONFIRMED)


def test_pokeable_class() -> None:
    messages = analyze_class(Pokeable)
    line = Pokeable.wild_pokeby.__code__.co_firstlineno
    actual, expected = check_messages(
        messages, state=MessageType.POST_FAIL, line=line, column=0
    )
    assert actual == expected


def test_person_class() -> None:
    messages = analyze_class(Person)
    actual, expected = check_messages(messages, state=MessageType.CONFIRMED)
    assert actual == expected


class AbstractShape(abc.ABC):
    @abc.abstractmethod
    def area(self) -> int:  # abstract: no implementation to check
        """post: _ >= 0"""
        raise NotImplementedError

    def describe(self) -> int:  # instance method: needs a `self` we can't build
        """post: _ >= 0"""
        return self.area()

    @staticmethod
    def sides_nonneg(n: int) -> bool:  # static: no instance needed, still checked
        """post: implies(n >= 0, _)"""
        return n >= 0

    @classmethod
    def label(cls) -> str:  # classmethod: no instance needed, still checked
        """post: len(_) >= 0"""
        return cls.__name__


def test_abstract_class_checks_only_static_and_class_methods() -> None:
    # An abstract class can't be instantiated, so its abstract and instance
    # methods are skipped (no `self`); its static and class methods need no
    # instance and are still checked.
    messages = run_checkables(analyze_class(AbstractShape))
    assert [m.state for m in messages] == [MessageType.CONFIRMED] * 2


def test_abstract_class_reports_skipped_methods():
    skip_reasons = {
        c.target().name.split(".")[-1]: c.skip_reason()
        for c in analyze_class(AbstractShape)
    }
    assert skip_reasons == {
        "area": "abstract method",
        "describe": "instance method of an abstract class",
        "sides_nonneg": None,
        "label": None,
    }


class InitBreaksInvariant:
    """inv: self.x > 0"""

    def __init__(self, x: int):
        """pre: x > -5"""
        self.x = x


def test_invariants_are_not_checked_on_init():
    messages = run_checkables(analyze_class(InitBreaksInvariant))
    assert [m.state for m in messages] == [MessageType.CONFIRMED]


class AbstractCounter(abc.ABC):
    @abc.abstractmethod
    def count(self) -> int:
        """post: _ >= 0"""
        raise NotImplementedError

    def doubled(self) -> int:
        """post: _ >= 0"""
        return self.count() * 2


class ConcreteCounter(AbstractCounter):
    def __init__(self, n: int):
        self.n = n

    def count(self) -> int:
        """post: _ >= 0"""
        return abs(self.n)


def test_concrete_subclass_of_abstract_is_analyzed() -> None:
    # The concrete subclass is still fully analyzed, including the contract it
    # inherits from its abstract base (`doubled`).
    actual, expected = check_messages(
        analyze_class(ConcreteCounter), state=MessageType.CONFIRMED
    )
    assert actual == expected


def test_not_implemented_error_is_reported() -> None:
    # NotImplementedError raised while analyzing concrete code is now a real,
    # reported error; CrossHair no longer swallows it. (Abstract method stubs are
    # skipped before analysis, so they don't reach here -- see analyze_class.)
    def f(x: int) -> int:
        """post: True"""
        raise NotImplementedError

    actual, expected = check_exec_err(f, "NotImplementedError")
    assert actual == expected


def passthrough(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


def test_pep316_contract_on_decorated_function_is_checked():
    @passthrough
    def f(values: List[int]) -> Tuple[int, ...]:
        """post: all(value in _ for value in values)"""
        return ()

    check_states(f, POST_FAIL)


def test_pep316_contract_describes_the_undecorated_function():
    def always_one(fn):
        @functools.wraps(fn)
        def wrapper(value: int) -> int:
            fn(value)
            return 1

        return wrapper

    @always_one
    def f(value: int) -> int:
        """post: _ == 1"""
        return 0

    check_states(f, POST_FAIL)


def test_pep316_contract_under_lru_cache():
    @functools.lru_cache
    def f(x: int) -> int:
        """post: _ != 42"""
        return x

    check_states(f, POST_FAIL)


class DecoratedMethodExample:
    @passthrough
    def method(self, x: int) -> int:
        """post: _ != 42"""
        return x


def test_pep316_contract_on_decorated_method_is_checked():
    actual, expected = check_messages(
        analyze_class(DecoratedMethodExample), state=MessageType.POST_FAIL
    )
    assert actual == expected


@pytest.mark.parametrize(
    "method_name", ["a_regular_method", "a_class_method", "a_static_method"]
)
def test_methods_directly(method_name) -> None:
    # Running analysis on individual methods directly works a little
    # differently, especially for staticmethod/classmethod. Confirm these
    # don't explode:
    messages = analyze_any(walk_qualname(Person, method_name), AnalysisOptionSet())
    actual, expected = check_messages(messages, state=MessageType.CONFIRMED)
    assert actual == expected


def test_with_symbolic_self_uses_fallback_only_without_symbolics(space):
    def fallback(self, value):
        return ("fallback", range.count(self, value))

    patch = with_symbolic_self(SymbolicRange, range.count, fallback)
    x = proxy_for_type(int, "x")
    concrete_range = range(3)
    with ResumedTracing():
        space.add(x == 1)
        assert patch(concrete_range, 1) == ("fallback", 1)
        assert patch(concrete_range, x) == 1


def test_extend_namedtuple(space) -> None:
    p = proxy_for_type(PersonTuple, "p")
    with ResumedTracing():
        assert space.is_possible(PersonTuple(p.name, p.age + 1).age == 222)


def test_without_typed_attributes(space) -> None:
    p = proxy_for_type(PersonWithoutAttributes, "p")
    with ResumedTracing():
        assert space.is_possible(p.age == 221)


def test_property() -> None:
    def f(p: Person) -> None:
        """
        pre: 0 <= p.age < 100
        post[p]: p.birth + p.age == NOW
        """
        assert p.age == NOW - p.birth
        oldbirth = p.birth
        p.age = p.age + 1
        assert oldbirth == p.birth + 1

    check_states(f, CONFIRMED)


def test_readonly_property_contract() -> None:
    class Clock:
        @property
        def time(self) -> int:
            """post: _ == self.time"""
            return 120

    messages = analyze_class(Clock)
    actual, expected = check_messages(messages, state=MessageType.CONFIRMED)
    assert actual == expected


def test_typevar_basic() -> None:
    T = TypeVar("T")

    @dataclasses.dataclass
    class MaybePair(Generic[T]):
        """
        inv: (self.left is None) == (self.right is None)
        """

        left: Optional[T]
        right: Optional[T]

        def setpair(self, left: Optional[T], right: Optional[T]):
            """post[self]: True"""
            if (left is None) ^ (right is None):
                raise ValueError("Populate both values or neither value in the pair")
            self.left, self.right = left, right

    messages = analyze_function(
        FunctionInfo(MaybePair, "setpair", MaybePair.__dict__["setpair"])
    )
    actual, expected = check_messages(messages, state=MessageType.EXEC_ERR)
    assert actual == expected


def test_bad_invariant():
    class WithBadInvariant:
        """
        inv: self.item == 7
        """

        def do_a_thing(self) -> None:
            pass

    actual, expected = check_messages(
        analyze_class(WithBadInvariant), state=MessageType.PRE_UNSAT
    )
    assert actual == expected


def test_expr_name_resolution():
    """
    dataclass() generates several methods. It can be tricky to ensure
    that invariants for these methods can resolve names in the
    correct namespace.
    """
    actual, expected = check_messages(
        analyze_class(ReferenceHoldingClass), state=MessageType.CONFIRMED
    )
    assert actual == expected


def test_inheritance_base_class_ok():
    actual, expected = check_messages(
        analyze_class(SmokeDetector), state=MessageType.CONFIRMED
    )
    assert actual == expected


def test_super():
    class FooDetector(SmokeDetector):
        def signaling_alarm(self, air_samples: List[int]):
            return super().signaling_alarm(air_samples)

    actual, expected = check_messages(
        analyze_class(FooDetector), state=MessageType.CONFIRMED
    )
    assert actual == expected


def test_use_inherited_postconditions():
    class CarbonMonoxideDetector(SmokeDetector):
        def signaling_alarm(self, air_samples: List[int]) -> bool:
            """
            post: implies(AirSample.CO2 in air_samples, _ == True)
            """
            return AirSample.CO2 in air_samples  # fails: does not detect smoke

    actual, expected = check_messages(
        analyze_class(CarbonMonoxideDetector), state=MessageType.POST_FAIL
    )
    assert actual == expected


def test_inherited_preconditions_overridable():
    @dataclasses.dataclass
    class SmokeDetectorWithBattery(SmokeDetector):
        _battery_power: int

        def signaling_alarm(self, air_samples: List[int]) -> bool:
            """
            pre: self._battery_power > 0 or self._is_plugged_in
            post: self._battery_power > 0
            """
            return AirSample.SMOKE in air_samples

    actual, expected = check_messages(
        analyze_class(SmokeDetectorWithBattery), state=MessageType.POST_FAIL
    )
    assert actual == expected


def test_use_subclasses_of_arguments():
    # Even though the argument below is typed as the base class, the fact
    # that a faulty implementation exists is enough to produce a
    # counterexample:
    def f(foo: Cat) -> int:
        """post: _ == 1"""
        return foo.size()

    # Type repo doesn't load crosshair classes by default; load manually:
    type_repo._add_class(Cat)
    type_repo._add_class(BiggerCat)
    check_states(f, POST_FAIL)


def test_does_not_report_with_actual_repr():
    def f(foo: BiggerCat) -> int:
        """post: False"""
        return foo.size()

    actual, expected = check_messages(
        analyze_function(f),
        state=MessageType.POST_FAIL,
        message="false when calling f(BiggerCat()) (which returns 2)",
    )
    assert expected == actual


def test_check_parent_conditions():
    # Ensure that conditions of parent classes are checked in children
    # even when not overridden.
    class Parent:
        def size(self) -> int:
            return 1

        def amount_smaller(self, other_size: int) -> int:
            """
            pre: other_size >= 1
            post: _ >= 0
            """
            return other_size - self.size()

    class Child(Parent):
        def size(self) -> int:
            return 2

    messages = analyze_class(Child)
    actual, expected = check_messages(messages, state=MessageType.POST_FAIL)
    assert actual == expected


def test_final_with_concrete_proxy(space):
    from typing import Final

    class FinalCat:
        legs: Final[int] = 4

    cat = proxy_for_type(FinalCat, "cat")
    with ResumedTracing():
        assert not space.is_possible(cat.legs != 4)


# TODO: precondition strengthening check
def test_newtype() -> None:
    T = TypeVar("T")
    Number = NewType("Number", int)
    with standalone_statespace:
        x = proxy_for_type(Number, "x", allow_subtypes=False)
    assert isinstance(x, SymbolicInt)


class Color(enum.Enum):
    RED = 1
    GREEN = 2
    BLUE = 3


class IntColor(enum.IntEnum):
    RED = 1
    GREEN = 2
    BLUE = 3


class Permission(enum.Flag):
    READ = 1
    WRITE = 2
    EXECUTE = 4


@pytest.mark.parametrize("enum_type", [Color, IntColor, Permission])
def test_enum_parameter_reaches_first_and_last_members(enum_type):
    def first(value: enum_type) -> object:
        """
        post: _ is not list(type(_))[0]
        """
        return value

    def last(value: enum_type) -> object:
        """
        post: _ is not list(type(_))[-1]
        """
        return value

    check_states(first, POST_FAIL)
    check_states(last, POST_FAIL)


def test_literal_parameter_reaches_each_value():
    def f(value: Literal["a", "b", 3]) -> object:
        """
        post: _ != "b"
        """
        return value

    check_states(f, POST_FAIL)


def test_literal_in_container():
    def f(values: List[Optional[Literal[1, 2]]]) -> Sequence[Optional[int]]:
        """
        post: 2 not in _
        """
        return values

    check_states(f, POST_FAIL)


def test_unparameterized_literal_is_unsupported():
    with standalone_statespace:
        with pytest.raises(CrosshairUnsupported):
            proxy_for_type(Literal, "value")


@pytest.mark.skipif(sys.version_info < (3, 12), reason="type statements added in 3.12")
def test_type_statement() -> None:
    env: dict[str, Any] = {}
    exec("type MyIntNew = int\n", env)
    assert "MyIntNew" in env
    MyIntNew = env["MyIntNew"]
    with standalone_statespace:
        x = proxy_for_type(MyIntNew, "x")
    assert isinstance(x, SymbolicInt)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="type statements added in 3.12")
def test_parameterized_type_statement() -> None:
    env: dict[str, Any] = {}
    exec("type Pair[A, B] = tuple[B, A]\n", env)
    assert "Pair" in env
    Pair = env["Pair"]
    with standalone_statespace:
        x = proxy_for_type(Pair[int, str], "x")
    assert isinstance(x[0], AnySymbolicStr)
    assert isinstance(x[1], SymbolicInt)


def test_annotated_type() -> None:
    with standalone_statespace:
        x = proxy_for_type(Annotated[int, "metadata"], "x")
    assert isinstance(x, SymbolicInt)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="type statements added in 3.12")
def test_type_statement_of_annotated() -> None:
    env: dict[str, Any] = {}
    exec("from typing import Annotated\ntype Positive = Annotated[int, 'gt 0']\n", env)
    with standalone_statespace:
        x = proxy_for_type(env["Positive"], "x")
    assert isinstance(x, SymbolicInt)


@pytest.mark.parametrize(
    "annotation,symbolic_type",
    [
        (typing_extensions.LiteralString, AnySymbolicStr),
        (typing_extensions.TypeGuard[str], SymbolicBool),
        (dataclasses.InitVar[int], SymbolicInt),
        (Final[int], SymbolicInt),
    ],
)
def test_special_form_parameter(annotation, symbolic_type) -> None:
    with standalone_statespace:
        x = proxy_for_type(annotation, "x")
    assert isinstance(x, symbolic_type)


_UserId = NewType("_UserId", int)


def test_newtype_in_container(space) -> None:
    ids = proxy_for_type(List[_UserId], "ids")
    with ResumedTracing():
        space.add(len(ids) == 1)
        assert space.is_possible(ids[0] == 7)


class _Tally:
    def __init__(self, count: int):
        self.count = count

    def plus(self, other: typing_extensions.Self) -> int:
        """
        post: _ != 7
        """
        return self.count + other.count


def test_self_parameter() -> None:
    actual, expected = check_messages(
        analyze_class(_Tally), state=MessageType.POST_FAIL
    )
    assert actual == expected


def test_dataclass_with_initvar(space) -> None:
    @dataclasses.dataclass
    class Scaled:
        value: int
        scale: dataclasses.InitVar[int]

        def __post_init__(self, scale: int) -> None:
            self.value *= scale

    s = proxy_for_type(Scaled, "s")
    with ResumedTracing():
        assert space.is_possible(s.value == 6)


class _Options(TypedDict):
    retries: int


def test_unpacked_typeddict_kwargs() -> None:
    def f(**kwargs: typing_extensions.Unpack[_Options]) -> int:
        """
        post: _ != 3
        """
        return kwargs["retries"]

    check_states(f, POST_FAIL)


def test_unpacked_tuple_varargs() -> None:
    def f(*args: typing_extensions.Unpack[Tuple[int, str]]) -> int:
        """
        post: _ != 3
        """
        return args[0] + len(args[1])

    check_states(f, POST_FAIL)


class _Shape(abc.ABC):
    @abc.abstractmethod
    def area(self) -> float: ...


def test_uncreatable_parameter_is_reported() -> None:
    def f(y: int, shape: _Shape) -> float:
        """
        post: True
        """
        return shape.area()

    messages = run_checkables(analyze_function(f))
    assert [(m.state, m.message) for m in messages] == [
        (
            MessageType.PRE_UNSAT,
            'Unable to create inputs (cannot create "shape": no concrete subtype'
            f" of {_Shape!r}).",
        )
    ]


def test_uncreatable_parameter_is_reported_instead_of_preconditions() -> None:
    def f(shape: _Shape) -> float:
        """
        pre: shape.area() > 0
        post: True
        """
        return shape.area()

    messages = run_checkables(analyze_function(f))
    assert [m.message[:24] for m in messages] == ["Unable to create inputs "]


def test_uncreatable_branch_does_not_block_confirmation() -> None:
    def f(shape: Optional[_Shape]) -> Optional[_Shape]:
        """
        post: _ is None
        """
        return shape

    check_states(f, CONFIRMED)


def test_container_typevar() -> None:
    T = TypeVar("T")

    def f(s: Sequence[T]) -> Dict[T, T]:
        """post: len(_) == len(s)"""
        return dict(zip(s, s))

    # (sequence could contain duplicate items)
    check_states(f, POST_FAIL)


def test_typevar_bounds_fail() -> None:
    T = TypeVar("T")

    def f(x: T) -> int:
        """post:True"""
        return x + 1  # type: ignore

    check_states(f, EXEC_ERR)


def test_typevar_bounds_ok() -> None:
    B = TypeVar("B", bound=int)

    def f(x: B) -> int:
        """post:True"""
        return x + 1

    check_states(f, CONFIRMED)


def test_proxy_for_parameterized_generic() -> None:
    T = TypeVar("T")

    class Container(Generic[T]):
        def __init__(self, value: T) -> None:
            self.value = value

    with standalone_statespace:
        with NoTracing():
            obj = proxy_for_class(Container[int], "x")
    assert isinstance(obj.value, SymbolicInt)


def test_proxy_for_multi_typevar_generic() -> None:
    A = TypeVar("A")
    B = TypeVar("B")

    class Pair(Generic[A, B]):
        def __init__(self, first: A, second: B) -> None:
            self.first = first
            self.second = second

    with standalone_statespace:
        with NoTracing():
            obj = proxy_for_class(Pair[int, str], "x")
    assert isinstance(obj.first, SymbolicInt)
    assert isinstance(obj.second, AnySymbolicStr)


def test_proxy_for_class_with_unresolvable_forward_ref() -> None:
    class Broken:
        value: "NonExistentType"  # type: ignore

        def __init__(self) -> None:
            pass

    # Should not raise; falls back to {} for data_members
    with standalone_statespace:
        with NoTracing():
            obj = proxy_for_class(Broken, "x")
    assert isinstance(obj, Broken)


def test_any() -> None:
    def f(x: Any) -> bool:
        """post: True"""
        return x is None

    check_states(f, CONFIRMED)


def test_meeting_class_preconditions() -> None:
    def f() -> int:
        """
        post: _ == -1
        """
        pokeable = Pokeable(0)
        pokeable.safe_pokeby(-1)
        return pokeable.x

    actual, expected = check_exec_err(f, "PreconditionFailed")
    assert actual == expected


def test_enforced_fn_preconditions() -> None:
    def f(x: int) -> bool:
        """post: _ == True"""
        return bool(fibb(x)) or True

    check_states(f, EXEC_ERR)


def test_generic_object() -> None:
    def f(thing: object):
        """post: True"""
        if isinstance(thing, SmokeDetector):
            return thing._is_plugged_in
        return False

    check_states(f, CANNOT_CONFIRM)


def get_natural_number() -> int:
    """post: _ >= 0"""
    # crosshair: specs_complete=True
    return 1


@pytest.mark.smoke
def test_specs_complete():
    def f() -> int:
        """post: _"""
        return get_natural_number()

    actual, expected = check_messages(
        analyze_function(f),
        state=MessageType.POST_FAIL,
        message="false when calling f() "
        "with crosshair.patch_to_return({"
        "crosshair.core_test.get_natural_number: [0]}) "
        "(which returns 0)",
    )
    assert actual == expected

    # also check that it reproduces!:
    assert get_natural_number() == 1
    with crosshair.patch_to_return({crosshair.core_test.get_natural_number: [0]}):
        assert get_natural_number() == 0


def test_access_class_method_on_symbolic_type():
    with standalone_statespace as space:
        person = proxy_for_type(Type[Person], "p")
        person.a_class_method(42)  # Just check that this don't explode


def test_syntax_error() -> None:
    def f(x: int):
        """pre: x && x"""

    actual, expected = check_messages(analyze_function(f), state=MessageType.SYNTAX_ERR)
    assert actual == expected


def test_raises_ok() -> None:
    def f() -> bool:
        """
        raises: IndexError, NameError
        post: __return__
        """
        raise IndexError()
        return True

    check_states(f, CONFIRMED)


def raise_value_error(x):
    raise ValueError(x)


def test_raises_ok_with_symbolic_exception_arg() -> None:
    def f(x: int) -> bool:
        """
        raises: ValueError
        post: __return__
        """
        raise ValueError(x)

    check_states(f, CONFIRMED)


def test_exception_with_symbolic_arg_in_body() -> None:
    def f(x: int):
        """
        pre: x == 42
        post: True
        """
        raise ValueError(x)

    actual, expected = check_messages(
        analyze_function(f),
        state=MessageType.EXEC_ERR,
        message="ValueError: 42 when calling f(42)",
    )
    assert actual == expected


def test_exception_with_symbolic_arg_in_postcondition() -> None:
    def f(x: int) -> int:
        """
        pre: x == 42
        post: raise_value_error(__return__)
        """
        return x

    actual, expected = check_messages(
        analyze_function(f),
        state=MessageType.POST_ERR,
        message="ValueError: 42 when calling f(42) (which returns 42)",
    )
    assert actual == expected


def test_counterexample_beyond_digit_limit(small_int_str_digit_limit) -> None:
    def f(x: int) -> int:
        """
        post: _ != 10**700 + 123
        """
        return x

    big = hex(10**700 + 123)
    actual, expected = check_messages(
        analyze_function(f),
        state=MessageType.POST_FAIL,
        message=f"false when calling f({big}) (which returns {big})",
    )
    assert actual == expected


def test_exception_with_symbolic_arg_in_precondition() -> None:
    def f(x: int):
        """
        pre: raise_value_error(x)
        post: True
        """

    messages = run_checkables(analyze_function(f))
    assert [m.state for m in messages] == [MessageType.PRE_UNSAT]
    assert 'possibly because it raised "ValueError(' in messages[0].message


def test_expected_exception_in_precondition_fails_precondition() -> None:
    def f(x: int):
        """
        pre: raise_value_error(x)
        raises: ValueError
        post: True
        """

    messages = run_checkables(analyze_function(f))
    assert [m.state for m in messages] == [MessageType.PRE_UNSAT]


@pytest.mark.parametrize(
    "exc",
    [
        CrosshairUnsupported(),
        PathTimeout(),
        IgnoreAttempt(),
        TypeError("expected string or bytes-like object"),  # proxy intolerance
    ],
)
def test_aborted_path_after_precondition_is_not_pre_unsat(exc) -> None:
    def f(x: int) -> int:
        """
        pre: x > 0
        post: True
        """
        raise exc

    check_states(f, CANNOT_CONFIRM)


def test_unicode_decode_error_on_symbolic_bytes() -> None:
    def f(b: bytes) -> str:
        """post: True"""
        return b.decode("utf8")

    messages = run_checkables(analyze_function(f))
    assert [m.state for m in messages] == [MessageType.EXEC_ERR]
    assert messages[0].message.startswith("UnicodeDecodeError: 'utf-8' codec")


def test_optional_can_be_none_fail() -> None:
    def f(n: Optional[Pokeable]) -> bool:
        """post: _"""
        return isinstance(n, Pokeable)

    check_states(f, POST_FAIL)


def test_implicit_heapref_conversions(space) -> None:
    foo = proxy_for_type(List[List], "foo")
    with ResumedTracing():
        space.add(len(foo) > 0)
        foo[0].append(42)
        assert foo[0][-1] == 42


def test_nonuniform_list_types_1() -> None:
    def f(a: List[object], b: List[int]) -> List[object]:
        """
        pre: len(b) == 5  # constraint for performance
        post: b[0] not in _
        """
        ret = a + b[1:]  # type: ignore
        return ret

    check_states(f, POST_FAIL)


def test_nonuniform_list_types_2() -> None:
    def f(a: List[object], b: List[int]) -> List[object]:
        """
        pre: len(b) == 5  # constraint for performance
        post: b[-1] not in _
        """
        return a + b[:-1]  # type: ignore

    check_states(f, POST_FAIL)


def test_varargs_fail() -> None:
    def f(x: int, *a: str, **kw: bool) -> int:
        """post: _ > x"""
        return x + len(a) + (42 if kw else 0)

    check_states(f, POST_FAIL)


def test_varargs_ok() -> None:
    def f(x: int, *a: str, **kw: bool) -> int:
        """post: _ >= x"""
        return x + len(a) + (42 if kw else 0)

    check_states(f, CANNOT_CONFIRM)


def test_recursive_fn_fail() -> None:
    check_states(fibb, POST_FAIL)


def test_recursive_fn_ok() -> None:
    check_states(recursive_example, CONFIRMED)


def test_spurious_recursion_error_is_not_reported() -> None:
    def f(x: int) -> int:
        """post: True"""
        with NoTracing():
            if isinstance(x, SymbolicInt):
                raise RecursionError
        return x

    check_states(f, CANNOT_CONFIRM)


def test_real_recursion_error_is_reported() -> None:
    def f(x: int) -> int:
        """post: True"""
        return f(x)

    check_states(f, EXEC_ERR)


def test_recursive_postcondition_ok() -> None:
    def f(x: int) -> int:
        """post: _ == f(-x)"""
        return x * x

    check_states(f, CONFIRMED)


def test_reentrant_precondition() -> None:
    # Really, we're just ensuring that we don't stack-overflow here.
    check_states(reentrant_precondition, CONFIRMED)


def test_recursive_postcondition_enforcement_suspension() -> None:
    messages = analyze_class(Measurer)
    actual, expected = check_messages(messages, state=MessageType.POST_FAIL)
    assert actual == expected


def test_short_circuiting() -> None:
    # Some operations are hard to deal with symbolically, like hashes.
    # CrossHair will sometimes "short-circuit" functions, in hopes that the
    # function body isn't required to prove the postcondition.
    # This is an example of such a case.
    def f(x: str) -> int:
        """post: _ == 0"""
        a = hash(x)
        b = 7
        # This is zero no matter what the hashes are:
        return (a + b) - (b + a)

    check_states(f, CONFIRMED)


def test_short_circuiting_does_not_hide_counterexamples() -> None:
    def stringify(x: int) -> str:
        """post[]: True"""
        return str(x)

    def f(x: int) -> str:
        """post: _ != '1234'"""
        return stringify(x)

    check_states(f, POST_FAIL)


def test_short_circuiting_skips_concrete_arguments() -> None:
    def helper(a: int, b: str = "x") -> int:
        """post: _ >= 0"""
        return abs(a) + len(b)

    def zero() -> int:
        """post: _ >= 0"""
        return 1

    def varargs(*args: int) -> int:
        """post: _ >= 0"""
        return sum(abs(a) for a in args)

    def f(x: int) -> bool:
        """post: _"""
        vals = [hash(f"key_{i}") for i in range(30)]
        return (
            all(v == hash(f"key_{i}") for i, v in enumerate(vals))
            and hash(42) == hash(42)
            and hash((1, 2)) == hash((1, 2))
            and helper(1) == 2
            and helper(1, "yy") == 3
            and zero() == 1
            and varargs(1, 2) == 3
        )

    skipped = []

    def record(fn, *a, **kw):
        return_type = consider_shortcircuit(fn, *a, **kw)
        if return_type is not None:
            skipped.append(fn.__name__)
        return return_type

    with patch("crosshair.core.consider_shortcircuit", record):
        check_states(f, CONFIRMED)
    assert skipped == []


def test_consider_shortcircuit_concrete_vs_symbolic(space) -> None:
    @dataclasses.dataclass(frozen=True)
    class FrozenPoint:
        x: int

    def fn(obj: object) -> int:
        return 0

    def varargs(*args: int) -> int:
        return 0

    def make_conds(target):
        return Conditions(
            target,
            target,
            pre=[],
            post=[],
            raises=frozenset(),
            sig=inspect.signature(target),
            mutable_args=frozenset(),
            fn_syntax_messages=[],
        )

    fn_sig, fn_conds = inspect.signature(fn), make_conds(fn)
    va_sig, va_conds = inspect.signature(varargs), make_conds(varargs)
    sym_int = proxy_for_type(int, "sym_int")
    fork_calls = []

    def fake_fork(probability, desc=""):
        fork_calls.append(desc)
        return True

    cases = [
        (True, fn_sig.bind(1), True, None, False),
        (True, fn_sig.bind("abc"), True, None, False),
        (True, fn_sig.bind(b"abc"), True, None, False),
        (True, fn_sig.bind(None), True, None, False),
        (True, fn_sig.bind((1, 2)), True, None, False),
        (True, fn_sig.bind((("k", 1),)), True, None, False),
        (True, fn_sig.bind(frozenset({1, 2})), True, None, False),
        (True, fn_sig.bind(slice(0, 10, 2)), True, None, False),
        (False, va_sig.bind(), True, None, False),
        (False, va_sig.bind(1, 2), True, None, False),
        (True, fn_sig.bind(sym_int), True, int, True),
        (True, fn_sig.bind((("k", sym_int),)), True, int, True),
        (True, fn_sig.bind(frozenset({sym_int})), True, int, True),
        (True, fn_sig.bind(slice(0, sym_int)), True, int, True),
        (True, fn_sig.bind([sym_int]), True, int, True),
        (True, fn_sig.bind(FrozenPoint(sym_int)), True, int, True),
        (True, fn_sig.bind(object()), True, int, True),
        (False, va_sig.bind(sym_int, 2), True, int, True),
        (True, fn_sig.bind(1), False, int, False),
    ]

    with patch.object(space, "fork_parallel", fake_fork), NoTracing():
        for use_fn, bound, allow_interp, expected, forked in cases:
            target, sig, conds = (
                (fn, fn_sig, fn_conds) if use_fn else (varargs, va_sig, va_conds)
            )
            fork_calls.clear()
            assert (
                consider_shortcircuit(target, sig, bound, conds, allow_interp)
                is expected
            )
            assert bool(fork_calls) is forked


def test_error_message_in_unrelated_method() -> None:
    messages = analyze_class(OverloadedContainer)
    line = ShippingContainer.total_weight.__code__.co_firstlineno + 1
    actual, expected = check_messages(
        messages,
        state=MessageType.POST_FAIL,
        message="false when calling total_weight(OverloadedContainer()) (which returns 13)",
        line=line,
    )
    assert actual == expected


def test_error_message_has_unmodified_args() -> None:
    def f(foo: List[Pokeable]) -> None:
        """
        pre: len(foo) == 1
        pre: foo[0].x == 10
        post[foo]: foo[0].x == 12
        """
        foo[0].poke()

    actual, expected = check_messages(
        analyze_function(f),
        state=MessageType.POST_FAIL,
        message="false when calling f([Pokeable(x=10)])",
    )
    assert actual == expected


def test_mutation_through_aliased_argument_elements() -> None:
    def f(foo: List[List]) -> None:
        """
        pre: len(foo) == 2
        pre: len(foo[0]) == 1
        pre: len(foo[1]) == 1
        post: len(foo[1]) == 1
        """
        foo[0].append(42)

    check_states(f, POST_FAIL)


def test_nonatomic_comparison(space) -> None:
    x = proxy_for_type(int, "x")
    ls = proxy_for_type(List[str], "ls")
    with ResumedTracing():
        assert not space.is_possible(ls == x)


def test_difficult_equality() -> None:
    def f(x: Dict[FrozenSet[float], int]) -> bool:
        """post: not _"""
        return x == {frozenset({10.0}): 1}

    check_states(f, POST_FAIL)


def test_old_works_in_invariants() -> None:
    @dataclasses.dataclass
    class FrozenApples:
        """inv: self.count == __old__.self.count"""

        count: int

        def add_one(self):
            self.count += 1

    messages = analyze_class(FrozenApples)
    actual, expected = check_messages(messages, state=MessageType.POST_FAIL)
    assert actual == expected

    # Also confirm we can create one as an argument:
    def f(a: FrozenApples) -> int:
        """post: True"""
        return 0

    check_states(f, CONFIRMED)


def test_class_patching_is_undone() -> None:
    # CrossHair does a lot of monkey matching of classes
    # with contracts. Ensure that gets undone.
    original_container = ShippingContainer.__dict__.copy()
    original_overloaded = OverloadedContainer.__dict__.copy()
    run_checkables(analyze_class(OverloadedContainer))
    for k, v in original_container.items():
        assert ShippingContainer.__dict__[k] is v
    for k, v in original_overloaded.items():
        assert OverloadedContainer.__dict__[k] is v


def test_fallback_when_smt_values_out_themselves() -> None:
    def f(items: List[str]) -> str:
        """post: True"""
        return ",".join(items)

    check_states(f, CANNOT_CONFIRM)


def test_unrelated_regex() -> None:
    def f(s: str) -> bool:
        """post: True"""
        return bool(re.match(r"(\d+)", s))

    check_states(f, CANNOT_CONFIRM)


def test_new_style_type_hints(space):
    ls = proxy_for_type(list[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 1)
        assert space.is_possible(ls[0] == 5)
        assert space.is_possible(ls[0] != 5)


def test_nondeterministic_detected_via_condition() -> None:
    _GLOBAL_THING = [42]

    def f(i: int) -> int:
        """post: True"""
        _GLOBAL_THING[0] += 1
        if i > _GLOBAL_THING[0]:
            pass
        return True

    actual, expected = check_exec_err(f, "NotDeterministic")
    assert actual == expected


def test_nondeterministic_detected_in_detached_path() -> None:
    _GLOBAL_THING = [True]

    def f(i: int) -> int:
        """post: True"""
        _GLOBAL_THING[0] = not _GLOBAL_THING[0]
        if _GLOBAL_THING[0]:
            raise Exception
        else:
            return -i if i < 0 else i

    actual, expected = check_exec_err(f, "NotDeterministic")
    assert actual == expected


if icontract:

    def test_icontract_basic():
        @icontract.ensure(lambda result, x: result > x)
        def some_func(x: int, y: int = 5) -> int:
            return x - y

        check_states(some_func, POST_FAIL)

    def test_icontract_snapshots():
        messages = analyze_function(
            icontract_appender,
            DEFAULT_OPTIONS,
        )
        line = icontract_appender.__wrapped__.__code__.co_firstlineno + 1
        actual, expected = check_messages(
            messages, state=MessageType.POST_FAIL, line=line, column=0
        )
        assert actual == expected

    def test_icontract_weaken():
        @icontract.require(lambda x: x in (2, 3))
        @icontract.ensure(lambda: True)
        def trynum(x: int):
            IcontractB().weakenedfunc(x)

        check_states(trynum, CONFIRMED)

    @pytest.mark.skip(
        reason="Temporary disable: RecursionError on 3.11.13 - icontract's _IN_PROGRESS + CrossHair laziness cross-test leaks"
    )
    def test_icontract_class():
        messages = run_checkables(
            analyze_class(
                IcontractB,
                # TODO: why is this required?
                DEFAULT_OPTIONS.overlay(analysis_kind=[AnalysisKind.icontract]),
            )
        )
        messages = {
            (m.state, m.line, m.message)
            for m in messages
            if m.state != MessageType.CONFIRMED
        }
        line_gt0 = IcontractB.break_parent_invariant.__wrapped__.__code__.co_firstlineno
        line_lt100 = IcontractB.break_my_invariant.__wrapped__.__code__.co_firstlineno
        assert messages == {
            (
                MessageType.POST_FAIL,
                line_gt0,
                '"@icontract.invariant(lambda self: self.x > 0)" yields false '
                "when calling break_parent_invariant(IcontractB())",
            ),
            (
                MessageType.POST_FAIL,
                line_lt100,
                '"@icontract.invariant(lambda self: self.x < 100)" yields false '
                "when calling break_my_invariant(IcontractB())",
            ),
        }

    def test_icontract_nesting():
        @icontract.require(lambda name: name.startswith("a"))
        def innerfn(name: str):
            pass

        @icontract.ensure(lambda: True)
        @icontract.require(lambda name: len(name) > 0)
        def outerfn(name: str):
            innerfn("00" + name)

        actual, expected = check_exec_err(
            outerfn,
            message_prefix="PreconditionFailed",
        )
        assert actual == expected


def test_asserts():
    messages = analyze_function(
        remove_smallest_with_asserts,
        DEFAULT_OPTIONS.overlay(
            analysis_kind=[AnalysisKind.asserts],
        ),
    )
    line = remove_smallest_with_asserts.__code__.co_firstlineno + 4
    expected, actual = check_messages(
        messages, state=MessageType.EXEC_ERR, line=line, column=0
    )
    assert expected == actual


def test_unpickable_args() -> None:
    from threading import RLock  # RLock objects aren't copyable

    @dataclasses.dataclass
    class WithUnpickleableArg:
        x: int
        lock: RLock

    def dothing(foo: WithUnpickleableArg) -> int:
        """
        post: __return__ != 42
        """
        return foo.x

    check_states(dothing, POST_FAIL)


class BoxWithoutEq:
    def __init__(self, x: int):
        self.x = x


@dataclasses.dataclass
class BoxWithEq:
    x: int


class UncopyableHandle:
    def __init__(self, n: int):
        self.n = n

    def __deepcopy__(self, memo):
        raise TypeError("cannot copy")


def error_messages(fn) -> List[str]:
    options = AnalysisOptionSet(max_iterations=20, per_condition_timeout=10)
    messages = run_checkables(analyze_function(fn, options))
    return [m.message for m in messages if m.state > MessageType.PRE_UNSAT]


def test_mutation_check_without_eq() -> None:
    def read_box(b: BoxWithoutEq) -> int:
        """post[]: True"""
        return b.x

    (message,) = error_messages(read_box)
    assert message.startswith(
        'Cannot check that argument "b" is unchanged: a copy of it does not compare'
        " equal to the original (does BoxWithoutEq define __eq__?)"
    )


def test_mutation_check_finds_change() -> None:
    def bump(b: BoxWithEq) -> None:
        """post[]: True"""
        b.x += 1

    (message,) = error_messages(bump)
    assert message.startswith('Argument "b" changed when calling bump(')


def test_mutation_check_passes_without_change() -> None:
    def read_box(b: BoxWithEq) -> int:
        """post[]: True"""
        return b.x

    check_states(read_box, CONFIRMED)


def test_mutation_check_on_uncopyable_arg() -> None:
    def bump(h: UncopyableHandle) -> None:
        """post[]: True"""
        h.n += 1

    (message,) = error_messages(bump)
    assert message.startswith(
        'Cannot check that arguments are unchanged: "h" could not be copied'
        " (TypeError: cannot copy)"
    )


def test_mutation_check_on_uncopyable_heap_object() -> None:
    def bump_first(hs: List[UncopyableHandle]) -> None:
        """post[]: True"""
        if hs:
            hs[0].n += 1

    (message,) = error_messages(bump_first)
    assert message.startswith(
        "Cannot check that arguments are unchanged: an object of type"
        " UncopyableHandle could not be copied (TypeError: cannot copy)"
    )


def test_mutation_check_with_other_uncopyable_arg() -> None:
    def bump(boxes: List[BoxWithEq], h: UncopyableHandle) -> None:
        """post[h]: True"""
        h.n += 1

    (message,) = error_messages(bump)
    assert message.startswith(
        'Cannot check that arguments are unchanged: "h" could not be copied'
    )


def test_old_on_uncopyable_arg() -> None:
    def bump(h: UncopyableHandle) -> int:
        """post[h]: h.n == __old__.h.n + 1"""
        h.n += 1
        return h.n

    (message,) = error_messages(bump)
    assert message.startswith(
        'Cannot read __old__: "h" could not be copied (TypeError: cannot copy)'
    )


def test_unobserved_uncopyable_arg() -> None:
    def bump(h: UncopyableHandle) -> int:
        """post[h]: _ == h.n"""
        h.n += 1
        return h.n

    check_states(bump, CONFIRMED)


def test_counterexample_notes_uncopied_arg() -> None:
    def bump(h: UncopyableHandle) -> int:
        """post[h]: _ != 1"""
        h.n += 1
        return h.n

    (message,) = error_messages(bump)
    assert message.endswith('(could not copy "h"; shown as after the call)')


def test_mutation_check_on_object_arg() -> None:
    def append_to_lists(o: object) -> None:
        """post[]: True"""
        if isinstance(o, list):
            o.append(1)

    (message,) = error_messages(append_to_lists)
    assert message.startswith('Argument "o" changed when calling')


@pytest.mark.parametrize("typ", [float, List[float]])
def test_mutation_check_allows_nan(typ) -> None:
    def identity(x: typ) -> typ:  # type: ignore
        """post[]: True"""
        return x

    check_states(identity, CONFIRMED)


def test_kwargs(space):
    def callme(lu=3, **kw):
        return 42

    kwargs = proxy_for_type(Dict[str, int], "kwargs")
    with ResumedTracing():
        space.add(kwargs.__len__() == 1)
        assert callme(**kwargs) == 42  # (this is a CALL_FUNCTION_EX opcode)


@pytest.mark.smoke
def test_deep_realize(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)

    @dataclasses.dataclass
    class Woo:
        stuff: Dict[str, int]

    woo = Woo({"": x})
    assert type(woo.stuff[""]) is not int
    realized = deep_realize(woo)
    assert type(realized.stuff[""]) is int
    assert realized.stuff[""] == 4


class NamedPair(NamedTuple):
    first: object
    second: object


class TupleWithDict(tuple):
    pass


class FrozenSetWithSlot(frozenset):
    __slots__ = ("extra",)


class PlainObject:
    pass


@pytest.mark.parametrize(
    "o",
    (
        4,
        "foo",
        23.1,
        None,
        b"foo",
        range(3),
        (12,),
        frozenset({1, 2}),
        ((), (4,)),
        NamedPair(1, ("a", 2.5)),
        frozenset({(1, "a")}),
        slice(1, 2),
    ),
)
def test_is_deeply_immutable(o):
    with standalone_statespace:
        assert is_deeply_immutable(o)


@pytest.mark.parametrize(
    "o",
    (
        {},
        {1: 2},
        [],
        (3, []),
        ("foo", (3, [])),
        PlainObject(),
        (PlainObject(),),
        frozenset({PlainObject()}),
        NamedPair(1, (PlainObject(),)),
        TupleWithDict((1, 2)),
        FrozenSetWithSlot({1}),
        slice(1, []),
        memoryview(bytearray(b"ab")),
    ),
)
def test_is_not_deeply_immutable(o):
    with standalone_statespace:
        assert not is_deeply_immutable(o)


class CachesHash:
    def __hash__(self):
        self.cached_hash = 1
        return 1


@pytest.mark.parametrize("wrap", (lambda o: o, lambda o: (o,), lambda o: ((1, o),)))
def test_is_deeply_immutable_does_not_run_python_hash(wrap):
    o = CachesHash()
    with standalone_statespace:
        assert not is_deeply_immutable(wrap(o))
    assert not hasattr(o, "cached_hash")


def test_crosshair_modules_can_be_reloaded():
    importlib.reload(core_and_libs)


def test_max_iterations_zero_does_not_crash():
    """`max_iterations=0` must not raise NameError in the calltree summary
    (regression: the debug log referenced the loop variable `i` before the
    loop ever ran)."""

    def f(x: int) -> int:
        """
        post: _ != -1
        """
        return x + 1

    opts = AnalysisOptionSet(max_iterations=0)
    msgs = run_checkables(analyze_function(f, opts))
    states = {m.state for m in msgs}
    assert EXEC_ERR not in states


def test_unreproducible_float_counterexample_is_not_reported() -> None:
    def f(x: int) -> float:
        """
        pre: 0 <= x < 10
        post: _ != 0.3
        """
        with NoTracing():
            space = optional_context_statespace()
            if space is not None:
                director = space.extra(ModelingDirector)
                director.global_representations[float] = RealBasedSymbolicFloat
        return x * 0.1

    check_states(f, CANNOT_CONFIRM)


def test_search_continues_after_unreproducible_counterexample() -> None:
    def f(x: float) -> float:
        """
        pre: 0 < x < 1
        post: _ != 0.3
        """
        return x + 0.2

    options = AnalysisOptionSet(
        max_uninteresting_iterations=sys.maxsize, per_condition_timeout=16
    )
    messages = run_checkables(analyze_function(f, options))
    assert len(messages) == 1
    assert messages[0].state == MessageType.POST_FAIL
    match = re.search(r"f\((.*?)\)", messages[0].message)
    assert match is not None
    found_x = float(match.group(1))
    assert found_x + 0.2 == 0.3


def float_callee(x: float) -> float:
    """
    pre: x != 0.3
    """
    return x


def test_unreproducible_callee_precondition_failure_is_not_reported() -> None:
    def f(x: int) -> float:
        """
        pre: 0 <= x < 10
        post: True
        """
        with NoTracing():
            if space := optional_context_statespace():
                space.extra(ModelingDirector).global_representations[float] = (
                    RealBasedSymbolicFloat
                )
        return float_callee(x * 0.1)

    check_states(f, CANNOT_CONFIRM)


def test_callee_precondition_failure_reproduces() -> None:
    def f(x: int) -> float:
        """
        pre: 0 <= x < 10
        post: True
        """
        return float_callee(x / 10)

    check_states(f, MessageType.EXEC_ERR)


def test_float_precondition_unmet_by_real_floats() -> None:
    def f(x: float) -> float:
        """
        pre: math.isfinite(x) and x + 1.0 == x
        post: False
        """
        return x

    check_states(f, POST_FAIL)


def test_refutation_is_kept_when_replay_reads_a_symbolic() -> None:
    seen = []

    def f(x: int) -> int:
        """
        post: _ != 7
        """
        seen.append(x)
        return seen[0]

    check_states(f, POST_FAIL)
