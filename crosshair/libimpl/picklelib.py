import functools
import pickle
from typing import Any, Callable

from crosshair.core import deep_realize, realize, register_patch
from crosshair.tracers import NoTracing


def _with_realized_obj(fn: Callable, obj_index: int) -> Callable:
    """
    Wrap a pickling function so that it receives realized arguments.

    Only the object to pickle (the positional argument at ``obj_index``, or the
    ``obj`` keyword) is realized deeply. Deep realization copies its argument, and the
    pickler, file, and buffer callback must keep their identity.
    """

    def realizer(*a: Any, **kw: Any) -> Any:
        with NoTracing():
            args = [
                deep_realize(arg) if idx == obj_index else realize(arg)
                for idx, arg in enumerate(a)
            ]
            kwargs = {
                name: deep_realize(arg) if name == "obj" else realize(arg)
                for name, arg in kw.items()
            }
        return fn(*args, **kwargs)

    functools.update_wrapper(realizer, fn)
    return realizer


def make_registrations() -> None:
    register_patch(pickle.dump, _with_realized_obj(pickle.dump, 0))
    register_patch(pickle.dumps, _with_realized_obj(pickle.dumps, 0))
    # Subclasses that do not override dump() inherit this method.
    register_patch(pickle.Pickler.dump, _with_realized_obj(pickle.Pickler.dump, 1))
