import abc
import gc
import sys
from contextlib import ExitStack

import pytest

from crosshair.condition_parser import Pep316Parser
from crosshair.enforce import (
    EnforcedConditions,
    PostconditionFailed,
    PreconditionFailed,
    manual_constructor,
)
from crosshair.tracers import COMPOSITE_TRACER, is_tracing
from crosshair.util import set_debug


def foo(x: int) -> int:
    """
    pre: 0 <= x <= 100
    post: _ > x
    """
    return x * 2


class Pokeable:
    """
    inv: self.x >= 0
    """

    x: int = 1

    def poke(self) -> None:
        self.x += 1

    def pokeby(self, amount: int) -> None:
        """
        pre: amount >= 0
        """
        self.x += amount


def same_thing(thing: object) -> object:
    """post: __old__.thing == _"""
    # If `thing` isn't copyable, it won't be available in `__old__`.
    # In this case, enforcement will fail with an AttributeError.
    return thing


class Enforcement(ExitStack):
    def __enter__(self):
        super().__enter__()
        enforced_conditions = EnforcedConditions(Pep316Parser())
        self.enter_context(COMPOSITE_TRACER)
        self.enter_context(enforced_conditions.enabled_enforcement())
        COMPOSITE_TRACER.trace_caller()


class TestCore:
    def test_enforce_conditions(self) -> None:
        assert foo(-1) == -2  # unchecked
        with Enforcement():
            assert foo(50) == 100
            with pytest.raises(PreconditionFailed):
                foo(-1)
            with pytest.raises(PostconditionFailed):
                foo(0)

    def test_class_enforce(self) -> None:
        Pokeable().pokeby(-1)  # no exception (yet!)
        with Enforcement():
            Pokeable().poke()
            with pytest.raises(PreconditionFailed):
                Pokeable().pokeby(-1)

    def test_enforce_on_uncopyable_value(self) -> None:
        class NotCopyable:
            def __copy__(self):
                raise TypeError("not copyable")

        not_copyable = NotCopyable()
        with Enforcement():
            with pytest.raises(AttributeError):
                same_thing(not_copyable)

    def test_enforce_copies_old_values_with_tracing(self) -> None:
        class CopyableWhileTracing:
            def __copy__(self):
                if not is_tracing():
                    raise TypeError("copied without tracing")
                return self

        with Enforcement():
            same_thing(CopyableWhileTracing())

    @pytest.mark.parametrize("use_callable_object", [False, True])
    def test_no_enforcement_in_gc_callbacks(self, use_callable_object) -> None:
        failures = []

        def call_foo(phase, info):
            try:
                foo(-1)
            except PreconditionFailed as exc:
                failures.append(exc)

        class CallFoo:
            def __call__(self, phase, info):
                call_foo(phase, info)

        callback = CallFoo() if use_callable_object else call_foo
        gc.callbacks.append(callback)
        try:
            with Enforcement():
                gc.collect()
        finally:
            gc.callbacks.remove(callback)
        assert failures == []


class BaseFooable:
    def foo(self, x: int):
        """pre: x > 100"""

    def foo_only_in_super(self, x: int):
        """pre: x > 100"""

    @classmethod
    def class_foo(cls, x: int):
        """pre: x > 100"""

    @staticmethod
    def static_foo(x: int):
        """pre: x > 100"""


class DerivedFooable(BaseFooable):
    def foo(self, x: int):
        """pre: x > 0"""

    @classmethod
    def class_foo(cls, x: int):
        """pre: x > 0"""

    @staticmethod
    def static_foo(x: int):
        """pre: x > 0"""


class TestTrickyCases:
    def test_attrs_restored_properly(self) -> None:
        orig_class_dict = DerivedFooable.__dict__.copy()
        with Enforcement():
            pass
        for k, v in orig_class_dict.items():
            assert DerivedFooable.__dict__[k] is v, (
                f'member "{k}" changed afer encforcement'
            )

    def test_enforcement_of_class_methods(self) -> None:
        with Enforcement():
            with pytest.raises(PreconditionFailed):
                BaseFooable.class_foo(50)
        with Enforcement():
            DerivedFooable.class_foo(50)

    def test_enforcement_of_static_methods(self) -> None:
        with Enforcement():
            DerivedFooable.static_foo(50)
            with pytest.raises(PreconditionFailed):
                BaseFooable.static_foo(50)

    def test_super_method_enforced(self) -> None:
        with Enforcement():
            with pytest.raises(PreconditionFailed):
                DerivedFooable().foo_only_in_super(50)
            with pytest.raises(PreconditionFailed):
                DerivedFooable().foo(-1)
            # Derived class has a weaker precondition, so this is OK:
            DerivedFooable().foo(50)


class WithMetaclass(metaclass=abc.ABCMeta):
    """inv: x != 55"""

    def __init__(self, x):
        """pre: x != 22"""
        self.x = x


def test_skip_init_when_new_returns_different_type():
    COUNTER = [0]

    class ClassWithInit:
        def __init__(self):
            COUNTER[0] += 1

    objwithinit = ClassWithInit()
    assert COUNTER[0] == 1

    class ClassWithNew:
        def __new__(self):
            return objwithinit

    assert manual_constructor(ClassWithNew)() is objwithinit

    assert COUNTER[0] == 1  # ensure we did not call __init__ again


def test_enforcement_init_on_abcmeta() -> None:
    with Enforcement():
        with pytest.raises(PreconditionFailed):
            WithMetaclass(22)
        with pytest.raises(PostconditionFailed):
            WithMetaclass(55)
        WithMetaclass(99)
