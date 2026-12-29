import functools
import socket
from typing import Any, Callable

from crosshair.core import realize, register_patch, with_realized_args
from crosshair.statespace import context_statespace
from crosshair.tracers import NoTracing

# C functions that reject symbolic arguments. The result of each depends only on
# its arguments.
_PURE_FUNCS = (
    "htonl",
    "htons",
    "inet_aton",
    "inet_ntoa",
    "inet_ntop",
    "inet_pton",
    "ntohl",
    "ntohs",
)

# C functions that reject symbolic arguments. The result of each depends on the
# network interfaces of this machine.
_INTERFACE_FUNCS = (
    "if_indextoname",
    "if_nametoindex",
)


def _with_machine_state(fn: Callable) -> Callable:
    """
    Wrap ``fn`` to realize its arguments and keep calling paths from being confirmed.
    """

    def realizer(*a: Any, **kw: Any) -> Any:
        with NoTracing():
            context_statespace().mark_approximate()
            args = [realize(arg) for arg in a]
            kwargs = {name: realize(arg) for name, arg in kw.items()}
        return fn(*args, **kwargs)

    functools.update_wrapper(realizer, fn)
    return realizer


def make_registrations() -> None:
    # Some platforms lack some of these functions.
    for name in _PURE_FUNCS:
        fn = getattr(socket, name, None)
        if fn is not None:
            register_patch(fn, with_realized_args(fn))
    for name in _INTERFACE_FUNCS:
        fn = getattr(socket, name, None)
        if fn is not None:
            register_patch(fn, _with_machine_state(fn))
