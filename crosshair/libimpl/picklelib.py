import functools
import pickle
from typing import Any, Callable

from crosshair.core import deep_realize, realize, register_patch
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


def make_registrations() -> None:
    register_patch(pickle.dump, _with_realized_obj(pickle.dump))
    register_patch(pickle.dumps, _with_realized_obj(pickle.dumps))
