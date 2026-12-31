import os
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any, Callable

from crosshair.core import SymbolicFactory, register_type
from crosshair.tracers import ResumedTracing
from crosshair.util import CrosshairUnsupported


def _make_path_creator(cls: type) -> Callable[[SymbolicFactory], PurePath]:
    def make_path(p: SymbolicFactory) -> PurePath:
        path_str = p(str, "_str")
        with ResumedTracing():
            return cls(path_str)

    return make_path


def _make_pathlike(p: SymbolicFactory, target_type: Any = Any) -> os.PathLike:
    if target_type is bytes:
        raise CrosshairUnsupported("os.PathLike[bytes] is not supported")
    return p(Path)


def make_registrations() -> None:
    host_path_type = type(Path())
    for cls in (PurePath, PurePosixPath, PureWindowsPath, Path, host_path_type):
        register_type(cls, _make_path_creator(cls))
    register_type(os.PathLike, _make_pathlike)
