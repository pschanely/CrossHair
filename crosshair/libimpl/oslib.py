import os
import sys
from typing import Any, Callable, List, Tuple

from crosshair.core import register_patch, with_realized_args
from crosshair.tracers import NoTracing
from crosshair.util import CrossHairValue


def _posix_splitroot(p: Any) -> Tuple[Any, Any, Any]:
    p = os.fspath(p)
    if isinstance(p, bytes):
        sep: Any = b"/"
        empty: Any = b""
    else:
        sep = "/"
        empty = ""
    if p[:1] != sep:
        return empty, empty, p
    elif p[1:2] != sep or p[2:3] == sep:
        return empty, sep, p[1:]
    else:
        return empty, p[:2], p[2:]


def _posix_normpath(path: Any) -> Any:
    path = os.fspath(path)
    if isinstance(path, bytes):
        sep: Any = b"/"
        dot: Any = b"."
        dotdot: Any = b".."
    else:
        sep = "/"
        dot = "."
        dotdot = ".."
    if not path:
        return dot
    _, initial_slashes, path = _posix_splitroot(path)
    new_comps: List[Any] = []
    for comp in path.split(sep):
        if not comp or comp == dot:
            continue
        if (
            comp != dotdot
            or (not initial_slashes and not new_comps)
            or (new_comps and new_comps[-1] == dotdot)
        ):
            new_comps.append(comp)
        elif new_comps:
            new_comps.pop()
    path = initial_slashes + sep.join(new_comps)
    return path or dot


def _nt_splitroot(p: Any) -> Tuple[Any, Any, Any]:
    p = os.fspath(p)
    if isinstance(p, bytes):
        sep: Any = b"\\"
        altsep: Any = b"/"
        colon: Any = b":"
        unc_prefix: Any = b"\\\\?\\UNC\\"
        empty: Any = b""
        max_drive_letter: Any = b"\xff"
    else:
        sep = "\\"
        altsep = "/"
        colon = ":"
        unc_prefix = "\\\\?\\UNC\\"
        empty = ""
        # The native function indexes UTF-16 code units, so a character outside the
        # BMP is followed by a surrogate, never by a drive colon.
        max_drive_letter = "\uffff"
    normp = p.replace(altsep, sep)
    if normp[:1] == sep:
        if normp[1:2] == sep:
            start = 8 if normp[:8].upper() == unc_prefix else 2
            index = normp.find(sep, start)
            if index == -1:
                return p, empty, empty
            index2 = normp.find(sep, index + 1)
            if index2 == -1:
                return p, empty, empty
            return p[:index2], p[index2 : index2 + 1], p[index2 + 1 :]
        else:
            return empty, p[:1], p[1:]
    elif normp[1:2] == colon and normp[:1] <= max_drive_letter:
        if normp[2:3] == sep:
            return p[:2], p[2:3], p[3:]
        else:
            return p[:2], empty, p[2:]
    else:
        return empty, empty, p


def _nt_normpath(path: Any) -> Any:
    path = os.fspath(path)
    if isinstance(path, bytes):
        sep: Any = b"\\"
        altsep: Any = b"/"
        curdir: Any = b"."
        pardir: Any = b".."
    else:
        sep = "\\"
        altsep = "/"
        curdir = "."
        pardir = ".."
    path = path.replace(altsep, sep)
    drive, root, path = _nt_splitroot(path)
    prefix = drive + root
    comps = path.split(sep)
    i = 0
    while i < len(comps):
        if not comps[i] or comps[i] == curdir:
            del comps[i]
        elif comps[i] == pardir:
            if i > 0 and comps[i - 1] != pardir:
                del comps[i - 1 : i + 1]
                i -= 1
            elif i == 0 and root:
                del comps[i]
            else:
                i += 1
        else:
            i += 1
    if not prefix and not comps:
        comps.append(curdir)
    return prefix + sep.join(comps)


def _fspath_if_pathlike(value: Any) -> Any:
    return os.fspath(value) if isinstance(value, os.PathLike) else value


def _native_unless_symbolic(
    native_fn: Callable[..., Any], python_fn: Callable[..., Any]
) -> Callable[..., Any]:
    def call_native_unless_symbolic(*args: Any, **kwargs: Any) -> Any:
        args = tuple(_fspath_if_pathlike(arg) for arg in args)
        kwargs = {name: _fspath_if_pathlike(arg) for name, arg in kwargs.items()}
        with NoTracing():
            if not any(
                isinstance(arg, CrossHairValue) for arg in (*args, *kwargs.values())
            ):
                return native_fn(*args, **kwargs)
        return python_fn(*args, **kwargs)

    return call_native_unless_symbolic


def make_registrations():
    register_patch(os.fspath, os._fspath)
    # Device-number helpers are C functions that reject a symbolic proxy ("an
    # integer is required"); realize the arguments and defer to the real call.
    for name in ("major", "minor", "makedev"):
        fn = getattr(os, name, None)
        if fn is not None:
            register_patch(fn, with_realized_args(fn))
    if sys.platform == "win32":
        # On Windows, these parse their handle or status argument in a way that
        # rejects anything but an int, including a symbolic proxy.
        for name in (
            "get_handle_inheritable",
            "set_handle_inheritable",
            "waitpid",
            "waitstatus_to_exitcode",
        ):
            fn = getattr(os, name)
            register_patch(fn, with_realized_args(fn))
    native_module = sys.modules[os.name]
    if os.name == "nt":
        python_fns = {
            "_path_splitroot_ex": _nt_splitroot,
            "_path_normpath": _nt_normpath,
        }
    else:
        python_fns = {
            "_path_splitroot_ex": _posix_splitroot,
            "_path_normpath": _posix_normpath,
        }
    for name, python_fn in python_fns.items():
        native_fn = getattr(native_module, name, None)
        if native_fn is None:
            continue
        if os.name == "nt" and sys.version_info < (3, 12):
            # The Windows drive and UNC parsing here is the one introduced in 3.12.
            register_patch(native_fn, with_realized_args(native_fn))
        else:
            register_patch(native_fn, _native_unless_symbolic(native_fn, python_fn))
