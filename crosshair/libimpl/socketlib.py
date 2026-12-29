import os
import socket
import sys
from inspect import Parameter, Signature
from typing import List, Tuple, Union

from crosshair.core import deep_realize, realize, register_patch, with_realized_args
from crosshair.register_contract import register_contract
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

# Interface indices are C unsigned ints.
_MAX_INDEX = 2**32 - 1

# IF_MAX_STRING_SIZE on Windows; IFNAMSIZ - 1 elsewhere.
_MAX_NAME_LENGTH = 256 if sys.platform == "win32" else 15


class InterfaceTable:
    """The (name, index) pairs that interface lookups produced on the current path."""

    def __init__(self, *a: object):
        self.pairs: List[Tuple[str, int]] = []


def _is_interface_name(name: str) -> bool:
    if not (0 < len(name) <= _MAX_NAME_LENGTH):
        return False
    return all([ord(char) != 0 for char in name])


def _is_interface_index(index: int) -> bool:
    return all([0 < index, index <= _MAX_INDEX])


def _record_interface(name: str, index: int) -> bool:
    """
    Record that ``name`` and ``index`` identify the same interface.

    :return: whether the pair is valid and consistent with the pairs recorded
        earlier on the current path.
    """
    with NoTracing():
        table = context_statespace().extra(InterfaceTable)
        previous_pairs = list(table.pairs)
        table.pairs.append((name, index))
    return all(
        [_is_interface_name(name), _is_interface_index(index)]
        + [
            (name == previous_name) == (index == previous_index)
            for previous_name, previous_index in previous_pairs
        ]
    )


# TODO: The contracts below do not model the OSError raised for names and indices
# that do not identify an interface on this machine.


def _if_nametoindex(name: Union[str, bytes, os.PathLike]) -> int:
    path = os.fspath(name)
    text = os.fsdecode(realize(path)) if isinstance(path, bytes) else path
    if not _is_interface_name(text):
        with NoTracing():
            return socket.if_nametoindex(realize(text))
    return socket.if_nametoindex(text)


def _if_indextoname(index: int) -> str:
    # TODO: Objects that implement __index__ are looked up on this machine on
    # Python versions that accept them.
    if not (isinstance(index, int) and _is_interface_index(index)):
        with NoTracing():
            return socket.if_indextoname(deep_realize(index))
    return socket.if_indextoname(index)


def make_registrations() -> None:
    # Some platforms lack some of these functions.
    for name in _PURE_FUNCS:
        fn = getattr(socket, name, None)
        if fn is not None:
            register_patch(fn, with_realized_args(fn))
    if hasattr(socket, "if_nametoindex"):
        register_contract(
            socket.if_nametoindex,
            post=lambda __return__, name: _record_interface(name, __return__),
            sig=Signature(
                parameters=[
                    Parameter("name", Parameter.POSITIONAL_ONLY, annotation=str)
                ],
                return_annotation=int,
            ),
        )
        register_patch(socket.if_nametoindex, _if_nametoindex)
    if hasattr(socket, "if_indextoname"):
        register_contract(
            socket.if_indextoname,
            post=lambda __return__, index: _record_interface(__return__, index),
            sig=Signature(
                parameters=[
                    Parameter("index", Parameter.POSITIONAL_ONLY, annotation=int)
                ],
                return_annotation=str,
            ),
        )
        register_patch(socket.if_indextoname, _if_indextoname)
