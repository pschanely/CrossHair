import functools
import pickle
from typing import Any, Callable, Dict

from crosshair.core import deep_realize, realize, register_patch
from crosshair.statespace import optional_context_statespace
from crosshair.tracers import NoTracing


def _with_realized_obj(fn: Callable) -> Callable:
    """
    Wrap a pickling function so that it receives realized arguments.

    Only the object to pickle (the first positional argument, or the ``obj``
    keyword) is realized deeply. Deep realization copies its argument, and the
    file and buffer callback must keep their identity.
    """

    def realizer(*a: Any, **kw: Any) -> Any:
        with NoTracing():
            args = [
                deep_realize(arg) if idx == 0 else realize(arg)
                for idx, arg in enumerate(a)
            ]
            kwargs = {
                name: deep_realize(arg) if name == "obj" else realize(arg)
                for name, arg in kw.items()
            }
        return fn(*args, **kwargs)

    functools.update_wrapper(realizer, fn)
    return realizer


class _PathRealizations:
    """
    Realizations made while exploring one path.

    ``deep_realize`` copies its argument, so realizing one object twice yields
    two objects. A ``Pickler`` remembers objects by identity across ``dump``
    calls, so the second dump of an object has to receive the first dump's
    copy. The cache lives on the ``StateSpace`` because a realization is only
    meaningful for the path that produced it.

    The original object is the key. Realized ints, strs, lists and dicts cannot
    be weakly referenced, so the key cannot be the copy. The cache therefore
    keeps the original alive for the rest of the path. A later dump re-realizes
    the object when it no longer compares equal to the cached copy, which is
    what a mutation between dumps looks like. Two values can compare equal
    without being the same object, so a mutation that preserves ``==`` still
    pickles the first copy.
    """

    def __init__(self, solver: object) -> None:
        self._realized: Dict[int, object] = {}

    def realize(self, obj: object) -> object:
        fresh = deep_realize(obj)
        cached = self._realized.get(id(obj))
        # Compare two realized values. Comparing the symbolic original would
        # fork the path on whether it still matches the cached copy.
        if cached is not None and _same_contents(fresh, cached):
            return cached
        self._realized[id(obj)] = fresh
        return fresh


def _same_contents(left: object, right: object) -> bool:
    try:
        return bool(left == right)
    except Exception:
        return False


def _dump_with_cached_realization(pickler: pickle.Pickler, obj: object) -> None:
    """
    Realize ``obj`` once per path, then dump that same object again later.

    ``Pickler.dump`` is left to the C implementation, which refuses a symbolic
    value. A subclass that overrides ``dump`` and calls ``super().dump`` does
    not reach this patch: the tracer resolves that call back to the override.
    """
    space = optional_context_statespace()
    if space is None:
        pickle.Pickler.dump(pickler, obj)
        return
    realized = space.extra(_PathRealizations).realize(obj)
    with NoTracing():
        pickle.Pickler.dump(pickler, realized)


def make_registrations() -> None:
    register_patch(pickle.dump, _with_realized_obj(pickle.dump))
    register_patch(pickle.dumps, _with_realized_obj(pickle.dumps))
    register_patch(pickle.Pickler.dump, _dump_with_cached_realization)
