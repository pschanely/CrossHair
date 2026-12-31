import socket
import sys
from typing import Any

from crosshair.core import realize, register_patch, with_realized_args
from crosshair.libimpl.builtinslib import SymbolicInt, typeable_value
from crosshair.tracers import NoTracing

# Pure C helpers that unpack strict integer or string arguments and reject
# symbolic proxies outright. Each is realized before delegating to CPython.
_REALIZED_ARG_FUNCS = (
    "htonl",
    "ntohl",
    "if_indextoname",
    "if_nametoindex",
    "inet_aton",
    "inet_pton",
)


def _swap16(name: str, fn: Any):
    def patch(x: Any) -> Any:
        with NoTracing():
            val = typeable_value(x)
            if not isinstance(val, (int, SymbolicInt)) or isinstance(val, bool):
                # Delegate non-int (or bool, which CPython accepts as 0/1) to CPython
                return fn(realize(x))
        if x < 0:
            raise OverflowError(
                f"{name}: can't convert negative Python int to C 16-bit unsigned integer"
            )
        if x > 0xFFFF:
            raise OverflowError(
                f"{name}: can't convert Python int to C 16-bit unsigned integer"
            )
        if sys.byteorder == "little":
            return ((x % 256) * 256) + (x // 256)
        return x

    return patch


def make_registrations():
    for name in _REALIZED_ARG_FUNCS:
        fn = getattr(socket, name, None)
        if fn is not None:
            register_patch(fn, with_realized_args(fn))
    for name in ("htons", "ntohs"):
        fn = getattr(socket, name, None)
        if fn is not None:
            register_patch(fn, _swap16(name, fn))
