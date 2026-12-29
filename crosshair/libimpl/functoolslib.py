import functools
import sys
from functools import _lru_cache_wrapper, partial, reduce

from crosshair.core import register_patch
from crosshair.tracers import NoTracing
from crosshair.util import is_hashable

_PLACEHOLDER = getattr(functools, "Placeholder", object())


class _TracedPartial(partial):
    """
    A partial that calls its function from Python code.

    The function call is then visible to the tracer, even when C code calls the
    partial.
    """

    def __call__(self, /, *args, **keywords):
        positional = list(self.args)
        placeholders = [i for i, arg in enumerate(positional) if arg is _PLACEHOLDER]
        if len(args) < len(placeholders):
            raise TypeError(
                "missing positional arguments in 'partial' call; "
                f"expected at least {len(placeholders)}, got {len(args)}"
            )
        for index, arg in zip(placeholders, args):
            positional[index] = arg
        positional.extend(args[len(placeholders) :])
        return self.func(*positional, **{**self.keywords, **keywords})

    def __reduce__(self):
        _, args, state = super().__reduce__()
        return (partial, args, state)


_TracedPartial.__qualname__ = "partial"
_TracedPartial.__module__ = "functools"
# Before 3.13, partial's repr names the type by `__name__` alone:
_TracedPartial.__name__ = (
    "partial" if sys.version_info >= (3, 13) else "functools.partial"
)


def _partial(*args, **keywords):
    if sys.version_info < (3, 13) and args:
        # These versions do not flatten a partial that overrides `__call__`.
        inner = args[0]
        if type(inner) is _TracedPartial and not vars(inner):
            args = (inner.func, *inner.args, *args[1:])
            keywords = {**inner.keywords, **keywords}
    return _TracedPartial(*args, **keywords)


def _reduce(function, *a, **kw):
    return reduce(lambda x, y: function(x, y), *a, **kw)


def _check_hashable(value):
    """
    Raise TypeError if the type of the value is unhashable.

    Tuple items are checked too, except in symbolic tuples of unknown length.
    """
    with NoTracing():
        is_concrete_tuple = (
            isinstance(value, tuple) and type(value).__hash__ is tuple.__hash__
        )
    if is_concrete_tuple:
        for item in value:
            _check_hashable(item)
    elif not is_hashable(value):
        raise TypeError(f"unhashable type: '{type(value).__name__}'")


def make_registrations():
    register_patch(partial, _partial)
    register_patch(reduce, _reduce)

    def call_with_skipped_cache(self, *a, **kw):
        if not isinstance(self, _lru_cache_wrapper):
            raise TypeError
        if getattr(self, "cache_parameters", dict)().get("maxsize") != 0:
            for value in (*a, *kw.values()):
                _check_hashable(value)
        return self.__wrapped__(*a, **kw)

    register_patch(_lru_cache_wrapper.__call__, call_with_skipped_cache)
