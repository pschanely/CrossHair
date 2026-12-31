import os
import socket
import sys
from inspect import Parameter, Signature
from typing import List, Optional, Tuple

from crosshair.core import realize, register_patch, with_realized_args
from crosshair.register_contract import register_contract
from crosshair.statespace import context_statespace
from crosshair.tracers import NoTracing

# C functions that reject symbolic arguments. The result of each depends only on
# its arguments.
_PURE_FUNCS = (
    "htonl",
    "htons",
    "if_indextoname",
    "if_nametoindex",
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


def _name_text(name: object) -> Optional[str]:
    """Return ``name`` as text if ``if_nametoindex`` accepts its type, else None."""
    if isinstance(name, os.PathLike):
        name = os.fspath(name)
    if isinstance(name, bytes):
        return os.fsdecode(realize(name))
    return name if isinstance(name, str) else None


def _is_interface_name_arg(name: object) -> bool:
    text = _name_text(name)
    return text is not None and _is_interface_name(text)


def _is_interface_index_arg(index: object) -> bool:
    return isinstance(index, int) and _is_interface_index(index)


# TODO: The contracts below do not model the OSError raised for names and indices
# that do not identify an interface on this machine.


def make_registrations() -> None:
    # Some platforms lack some of these functions.
    for name in _PURE_FUNCS:
        fn = getattr(socket, name, None)
        if fn is not None:
            register_patch(fn, with_realized_args(fn))
    if hasattr(socket, "if_nametoindex"):
        register_contract(
            socket.if_nametoindex,
            pre=_is_interface_name_arg,
            post=lambda __return__, name: _record_interface(
                _name_text(name) or "", __return__
            ),
            sig=Signature(
                parameters=[
                    Parameter("name", Parameter.POSITIONAL_ONLY, annotation=str)
                ],
                return_annotation=int,
            ),
        )
    if hasattr(socket, "if_indextoname"):
        register_contract(
            socket.if_indextoname,
            pre=_is_interface_index_arg,
            post=lambda __return__, index: _record_interface(__return__, index),
            sig=Signature(
                parameters=[
                    Parameter("index", Parameter.POSITIONAL_ONLY, annotation=int)
                ],
                return_annotation=str,
            ),
        )
