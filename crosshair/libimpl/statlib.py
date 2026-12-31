import stat
from typing import Any, Callable, Optional

from crosshair.core import realize, register_patch, with_realized_args
from crosshair.libimpl.builtinslib import SymbolicIntable
from crosshair.tracers import NoTracing

# Constant-modulus arithmetic stays linear for the SMT solver; invalid and
# non-symbolic inputs go to the C function so platform errors match CPython.
_MODE_TYPE_TESTS = (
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


def _probe_overflow_msg(value: int) -> Optional[str]:
    try:
        stat.S_IMODE(value)
    except OverflowError as exc:
        return str(exc)
    return None


def _detect_upper_bounds() -> list[tuple[int, str]]:
    bounds: list[tuple[int, str]] = []
    seen: set[str] = set()
    for bits in (16, 32, 64):
        msg = _probe_overflow_msg(1 << bits)
        if msg is not None and msg not in seen:
            bounds.append(((1 << bits) - 1, msg))
            seen.add(msg)
    return bounds


_NEG_MSG = _probe_overflow_msg(-1)
_UPPER_BOUNDS = _detect_upper_bounds()


def _imode(mode: int) -> int:
    return mode % 0o10000


def _ifmt(mode: int) -> int:
    return mode % 0o200000 - mode % 0o10000


def _make_mode_patch(
    fn: Callable[[int], Any], compute: Callable[[int], Any]
) -> Callable[[Any], Any]:
    def patch(mode: Any, /) -> Any:
        if isinstance(mode, int):
            with NoTracing():
                is_symbolic = isinstance(mode, SymbolicIntable)
            if is_symbolic:
                if _NEG_MSG is not None and mode < 0:
                    raise OverflowError(_NEG_MSG)
                if _UPPER_BOUNDS and mode > _UPPER_BOUNDS[0][0]:
                    for limit, msg in reversed(_UPPER_BOUNDS):
                        if mode > limit:
                            raise OverflowError(msg)
                return compute(mode)
        realized = realize(mode)
        with NoTracing():
            return fn(realized)

    return patch


def _make_is_type(ifmt: int) -> Callable[[int], bool]:
    if ifmt == 0:
        return lambda _mode: False
    return lambda mode: _ifmt(mode) == ifmt


def make_registrations() -> None:
    register_patch(stat.S_IMODE, _make_mode_patch(stat.S_IMODE, _imode))
    register_patch(stat.S_IFMT, _make_mode_patch(stat.S_IFMT, _ifmt))
    for func_name, flag_name in _MODE_TYPE_TESTS:
        fn = getattr(stat, func_name, None)
        if fn is not None:
            ifmt = getattr(stat, flag_name, 0)
            register_patch(fn, _make_mode_patch(fn, _make_is_type(ifmt)))
    register_patch(stat.filemode, with_realized_args(stat.filemode))
