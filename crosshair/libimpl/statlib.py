import stat
from typing import Any

from crosshair.core import realize, register_patch, with_realized_args
from crosshair.libimpl.builtinslib import SymbolicInt, typeable_value
from crosshair.tracers import NoTracing

# Pure-arithmetic symbolic implementations for stat mode helpers (#720) keep
# conditions on file types and permission bits symbolic so CrossHair can solve
# for specific modes (e.g. S_ISDIR(mode), S_IMODE(mode) == 0o4755). Values
# outside [0, 0x7FFFFFFF) or non-integers delegate to CPython so platform-native
# TypeError / OverflowError messages are preserved verbatim.
_MAX_SAFE_MODE = 0x7FFFFFFF


def _is_valid_symbolic_mode(mode: Any) -> bool:
    with NoTracing():
        val = typeable_value(mode)
        if not isinstance(val, (int, SymbolicInt)) or isinstance(val, bool):
            return False
    return 0 <= mode < _MAX_SAFE_MODE


def _s_imode(mode: Any) -> Any:
    if not _is_valid_symbolic_mode(mode):
        return stat.S_IMODE(realize(mode))
    return mode % 0o10000


def _s_ifmt(mode: Any) -> Any:
    if not _is_valid_symbolic_mode(mode):
        return stat.S_IFMT(realize(mode))
    return mode % 0o200000 - mode % 0o10000


def _make_is_pred(flag: int, fn: Any):
    def patch(mode: Any) -> Any:
        if not _is_valid_symbolic_mode(mode):
            return fn(realize(mode))
        return (mode % 0o200000 - mode % 0o10000) == flag

    return patch


_IS_PRED_FLAGS = (
    ("S_ISDIR", "S_IFDIR"),
    ("S_ISCHR", "S_IFCHR"),
    ("S_ISBLK", "S_IFBLK"),
    ("S_ISREG", "S_IFREG"),
    ("S_ISFIFO", "S_IFIFO"),
    ("S_ISLNK", "S_IFLNK"),
    ("S_ISSOCK", "S_IFSOCK"),
    ("S_ISDOOR", "S_IFDOOR"),
    ("S_ISPORT", "S_IFPORT"),
    ("S_ISWHT", "S_IFWHT"),
)


def make_registrations():
    register_patch(stat.S_IMODE, _s_imode)
    register_patch(stat.S_IFMT, _s_ifmt)
    for fn_name, flag_name in _IS_PRED_FLAGS:
        fn = getattr(stat, fn_name, None)
        flag = getattr(stat, flag_name, None)
        if fn is not None and flag is not None:
            register_patch(fn, _make_is_pred(flag, fn))
    if hasattr(stat, "filemode"):
        register_patch(stat.filemode, with_realized_args(stat.filemode))
