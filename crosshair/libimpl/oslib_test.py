import ntpath
import os
import posixpath
import sys

import pytest

from crosshair.core import proxy_for_type
from crosshair.libimpl.oslib import (
    _nt_normpath,
    _nt_splitroot,
    _posix_normpath,
    _posix_splitroot,
)
from crosshair.tracers import ResumedTracing

_POSIX_PATHS = ["", "a", "/", "//", "///", "//a", "/a/./b/../c", "a//b/", "..", "/.."]
_NT_PATHS = [
    "",
    "a",
    "\\",
    "C:",
    "C:a",
    "C:\\a\\..\\b",
    "c:/a/./b",
    "\\\\server",
    "\\\\server\\share\\a",
    "//server/share/../a",
    "\\\\?\\UNC\\server\\share\\a",
    "\\\\.\\device\\a",
    "..\\a",
    "\\..",
]
if os.name == "nt":
    _NT_PATHS.append("\U000104b0:a")

needs_splitroot = pytest.mark.skipif(
    sys.version_info < (3, 12),
    reason="os.path.splitroot and its drive parsing were added in 3.12",
)

needs_native_splitroot_keyword = pytest.mark.skipif(
    not (3, 13) <= sys.version_info < (3, 15),
    reason="the native os.path.splitroot only takes a keyword on 3.13 and 3.14",
)


@needs_splitroot
@pytest.mark.parametrize("path", _POSIX_PATHS)
def test_posix_splitroot_matches_native(path):
    assert _posix_splitroot(path) == posixpath.splitroot(path)
    bpath = path.encode()
    assert _posix_splitroot(bpath) == posixpath.splitroot(bpath)


@pytest.mark.parametrize("path", _POSIX_PATHS)
def test_posix_normpath_matches_native(path):
    assert _posix_normpath(path) == posixpath.normpath(path)
    bpath = path.encode()
    assert _posix_normpath(bpath) == posixpath.normpath(bpath)


@needs_splitroot
@pytest.mark.parametrize("path", _NT_PATHS)
def test_nt_splitroot_matches_native(path):
    assert _nt_splitroot(path) == ntpath.splitroot(path)
    bpath = path.encode()
    assert _nt_splitroot(bpath) == ntpath.splitroot(bpath)


def test_nt_splitroot_finds_no_drive_after_non_bmp_character():
    assert _nt_splitroot("\U000104b0:a") == ("", "", "\U000104b0:a")


@needs_splitroot
@pytest.mark.parametrize("path", _NT_PATHS)
def test_nt_normpath_matches_native(path):
    assert _nt_normpath(path) == ntpath.normpath(path)
    bpath = path.encode()
    assert _nt_normpath(bpath) == ntpath.normpath(bpath)


@needs_splitroot
def test_splitroot_keeps_symbolic_str(space):
    path = proxy_for_type(str, "path")
    with ResumedTracing():
        space.add(len(path) == 2)
        _, _, rest = posixpath.splitroot(path)
        assert space.is_possible(rest.endswith("a"))
        assert space.is_possible(rest.endswith("b"))


def test_normpath_keeps_symbolic_str(space):
    path = proxy_for_type(str, "path")
    with ResumedTracing():
        space.add(len(path) == 1)
        space.add(ord(path) >= ord("a"))
        normalized = posixpath.normpath(path)
        assert space.is_possible(normalized == "a")
        assert space.is_possible(normalized == "b")


class _StrSubclass(str):
    pass


class _BytesSubclass(bytes):
    pass


class _PathLike:
    def __init__(self, path):
        self.path = path

    def __fspath__(self):
        return self.path


@needs_native_splitroot_keyword
def test_splitroot_accepts_its_native_keyword(space):
    path = proxy_for_type(str, "path")
    with ResumedTracing():
        space.add(path == "/a")
        assert os.path.splitroot(p="a") == ("", "", "a")
        assert os.path.splitroot(p=path) == ("", "/", "a")


def test_normpath_accepts_its_native_keyword(space):
    path = proxy_for_type(str, "path")
    with ResumedTracing():
        space.add(path == "a")
        assert os.path.normpath(path="a") == "a"
        assert os.path.normpath(path=path) == "a"


@needs_splitroot
@pytest.mark.parametrize("path", [_StrSubclass("a"), _BytesSubclass(b"a")])
def test_splitroot_on_a_concrete_subclass_matches_native(space, path):
    expected_type = type(os.path.splitroot(path)[2])
    with ResumedTracing():
        rest = os.path.splitroot(path)[2]
    assert type(rest) is expected_type


@pytest.mark.skipif(
    os.name == "nt" and sys.version_info < (3, 12),
    reason="arguments are realized on Windows before 3.12",
)
def test_normpath_of_pathlike_holding_a_symbolic_str(space):
    path = proxy_for_type(str, "path")
    with ResumedTracing():
        space.add(len(path) == 1)
        space.add(ord(path) >= ord("a"))
        normalized = os.path.normpath(_PathLike(path))
        assert space.is_possible(normalized == "a")
        assert space.is_possible(normalized == "b")


def test_waitstatus_to_exitcode_takes_a_symbolic_int(space):
    status = proxy_for_type(int, "status")
    with ResumedTracing():
        space.add(status == 256)
        assert os.waitstatus_to_exitcode(status) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="these take Windows handles")
@pytest.mark.parametrize(
    "name, other_args",
    [
        ("get_handle_inheritable", ()),
        ("set_handle_inheritable", (False,)),
        ("waitpid", (0,)),
    ],
)
def test_windows_handle_functions_take_a_symbolic_handle(space, name, other_args):
    handle = proxy_for_type(int, "handle")
    with ResumedTracing():
        space.add(handle == 0)
        with pytest.raises(OSError):
            getattr(os, name)(handle, *other_args)
