import inspect
import re
from dataclasses import dataclass
from typing import (
    IO,
    Any,
    BinaryIO,
    Callable,
    Final,
    List,
    NamedTuple,
    NoReturn,
    Set,
    SupportsBytes,
    SupportsComplex,
    TextIO,
    Union,
    get_type_hints,
)

import pytest  # type: ignore
import typing_inspect  # type: ignore

from crosshair.core import _SIMPLE_PROXIES, proxy_for_type
from crosshair.dynamic_typing import origin_of
from crosshair.lazy_registration import load_lazy_registrations
from crosshair.tracers import ResumedTracing
from crosshair.util import (
    CrosshairUnsupported,
    CrossHairValue,
    EmulatesTypeAttributes,
    IgnoreAttempt,
    debug,
    name_of_type,
)

"""
Tests that the builtin and standard library types behave like their
counterparts.
"""


possible_args = [
    (),
    (Any,),
    (Any, Any),
    (Any, Any, Any),
]

untested_types = {
    # These types won't check at runtime:
    Union,
    NoReturn,
    Final,
    IO,
    BinaryIO,
    TextIO,
    SupportsBytes,
    SupportsComplex,
    # TODO: make a symbolic NamedTuple that intercepts attribute access:
    NamedTuple,
}


load_lazy_registrations()

comparisons: List = []
for typ, creator in _SIMPLE_PROXIES.items():
    if typ in untested_types:
        continue
    name = name_of_type(typ)
    comparisons.append(pytest.param(typ, creator, id=name))
    if typing_inspect.is_generic_type(typ) and hasattr(typ, "__getitem__"):
        for nargs in range(1, 3):
            type_args = tuple([Any for _ in range(nargs)])
            try:
                typ_paramed = typ.__getitem__(type_args)
            except TypeError:
                pass
            else:
                comparisons.append(
                    pytest.param(typ_paramed, creator, id=name + "_with_{nargs}_args")
                )


@pytest.mark.parametrize("typ,creator", comparisons)
def test_patch(typ: type, creator: Callable, space):
    debug("Patch test:", typ, creator)
    try:
        proxy = proxy_for_type(typ, "x")
    except CrosshairUnsupported:
        debug("Ignored pass - CrossHair explicitly does not support this type")
        return
    except IgnoreAttempt:
        # Some factories (e.g. re.Match) only produce a value on a subset of
        # paths and abandon the rest; there is nothing to check on those.
        debug("Ignored pass - proxy creation abandoned this path")
        return
    origin = origin_of(typ)
    with ResumedTracing():
        assert isinstance(proxy, origin)


def _all_subclasses(cls: type) -> Set[type]:
    found: Set[type] = set()
    pending = [cls]
    while pending:
        subclasses: List[type] = pending.pop().__subclasses__()
        for sub in subclasses:
            if sub not in found:
                found.add(sub)
                pending.append(sub)
    return found


def _class_annotations(cls: type) -> dict:
    try:
        return inspect.get_annotations(cls)
    except ValueError:  # e.g. a property that proxies to a wrapped object
        return {}


def test_annotated_subclasses_keep_their_annotations():
    class Annotated(EmulatesTypeAttributes):
        x: int

    assert _class_annotations(Annotated) == {"x": int}
    assert get_type_hints(Annotated) == {"x": int}


def test_crosshair_values_have_no_class_annotations():
    offenders = {
        f"{base.__module__}.{base.__qualname__}"
        for cls in _all_subclasses(EmulatesTypeAttributes)
        if cls.__module__.startswith("crosshair.")
        and not cls.__module__.endswith("_test")
        for base in cls.__mro__
        if _class_annotations(base)
    }
    assert offenders == set(), offenders
