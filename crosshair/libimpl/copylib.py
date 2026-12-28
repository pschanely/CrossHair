import sys
from copy import _reconstruct, copy, deepcopy  # type: ignore
from typing import Any, Dict

from crosshair import NoTracing, register_patch
from crosshair.copyext import memoize_copy
from crosshair.libimpl.builtinslib.objects import SymbolicCallable
from crosshair.util import CrossHairValue, assert_tracing, python_type

_ATOMIC_TYPES = (bool, int, float, complex, str, bytes, range, type)
_SHALLOW_ATOMIC_TYPES = (*_ATOMIC_TYPES, tuple, frozenset, slice)


@assert_tracing(False)
def _has_type_in(x: object, types: tuple) -> bool:
    if isinstance(x, SymbolicCallable):
        return True
    # Compare by identity; hashing or equating a symbolic type realizes it.
    pytype = python_type(x)
    return any(pytype is typ for typ in types)


@assert_tracing(False)
def _has_same_contents(x: object, y: object) -> bool:
    """Check whether the attributes (and items of list attributes) are identical."""
    for x_attr, y_attr in zip(vars(x).values(), vars(y).values()):
        if x_attr is y_attr:
            continue
        if type(x_attr) is not list or type(y_attr) is not list:
            return False
        if len(x_attr) != len(y_attr):
            return False
        if any(x_item is not y_item for x_item, y_item in zip(x_attr, y_attr)):
            return False
    return True


def _copy(x):
    with NoTracing():
        if not isinstance(x, (CrossHairValue, SymbolicCallable)):
            copier = copy
        elif _has_type_in(x, _SHALLOW_ATOMIC_TYPES):
            return x
        else:
            copier = getattr(type(x), "__copy__", None)
            if copier is None:
                return copy(x)
    return copier(x)


@assert_tracing(True)
def _deepcopy_symbolic(x: Any, memo: Dict[int, Any]) -> Any:
    with NoTracing():
        if _has_type_in(x, _ATOMIC_TYPES):
            return x
        if id(x) in memo:
            return memo[id(x)]
        copier = getattr(type(x), "__deepcopy__", None)
        if copier is None:
            reduction = x.__reduce_ex__(4)
    if copier is None:
        result = _reconstruct(x, memo, *reduction)
    else:
        result = copier(x, memo)
    with NoTracing():
        if python_type(x) is tuple and _has_same_contents(x, result):
            result = x
        memoize_copy(x, result, memo)
    return result


if sys.version_info >= (3, 15):  # CPython dropped the private _nil parameter

    def _deepcopy(x, memo=None):
        with NoTracing():
            is_symbolic = isinstance(x, (CrossHairValue, SymbolicCallable))
        if is_symbolic:
            return _deepcopy_symbolic(x, {} if memo is None else memo)
        return deepcopy(x, memo)

else:

    def _deepcopy(x, memo=None, _nil=[]):
        with NoTracing():
            is_symbolic = isinstance(x, (CrossHairValue, SymbolicCallable))
        if is_symbolic:
            return _deepcopy_symbolic(x, {} if memo is None else memo)
        return deepcopy(x, memo)


def make_registrations() -> None:
    register_patch(copy, _copy)
    register_patch(deepcopy, _deepcopy)
