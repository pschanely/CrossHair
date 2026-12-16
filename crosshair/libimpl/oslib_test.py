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
