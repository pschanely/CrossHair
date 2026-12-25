"""Register all type handlers and exports core functionality."""

import importlib
import sys
from dataclasses import dataclass
from typing import List, Tuple

from packaging import version

from crosshair import opcode_intercept

# These imports are just for exporting functionality:
from crosshair.core import (
    AnalysisMessage,
    MessageType,
    _reset_all_registrations,
    analyze_any,
    analyze_class,
    analyze_function,
    analyze_module,
    proxy_for_type,
    register_lazy_module,
    run_checkables,
    standalone_statespace,
)

# Modules with eager registrations:
from crosshair.libimpl import (
    arraylib,
    binasciilib,
    builtinslib,
    codecslib,
    collectionslib,
    copylib,
    datetimelib,
    dislib,
    fractionlib,
    functoolslib,
    importliblib,
    iolib,
    ipaddresslib,
    itertoolslib,
    jsonlib,
    mathlib,
    oslib,
    pathliblib,
    randomlib,
    relib,
    socketlib,
    statlib,
    structlib,
    timelib,
    typeslib,
    unicodedatalib,
    urlliblib,
    weakreflib,
    zliblib,
)
from crosshair.options import AnalysisKind, AnalysisOptions
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import debug

if sys.version_info < (3, 10):
    from importlib_metadata import entry_points
else:
    from importlib.metadata import entry_points


installed_plugins: List[str] = []  # We record these for diagnostic purposes
__all__ = [
    "analyze_function",
    "analyze_any",
    "analyze_class",
    "analyze_module",
    "run_checkables",
    "proxy_for_type",
    "standalone_statespace",
    "AnalysisMessage",
    "MessageType",
    "AnalysisKind",
    "AnalysisOptions",
    "NoTracing",
    "ResumedTracing",
    "debug",
]


_LAZY_LIBIMPL_MODULES: Tuple[Tuple[str, str], ...] = (
    ("decimal", "decimallib"),
    ("hashlib", "hashliblib"),
    ("heapq", "heapqlib"),
    ("lzma", "lzmalib"),
    ("msvcrt", "msvcrtlib"),
    ("pickle", "picklelib"),
)


@dataclass(frozen=True)
class _LibImplRegistrar:
    libimpl_name: str

    def __call__(self) -> None:
        libimpl = importlib.import_module(f"crosshair.libimpl.{self.libimpl_name}")
        libimpl.make_registrations()


def _register_lazy_libimpl(target_module: str, libimpl_name: str) -> None:
    register_lazy_module(target_module, _LibImplRegistrar(libimpl_name))


def _configure_icontract() -> None:
    import icontract  # type: ignore

    if version.parse(icontract.__version__) < version.parse("2.4.0"):
        raise Exception("CrossHair requires icontract version >= 2.4.0")

    icontract._checkers._assert_invariant = lambda *a, **kw: None
    icontract._checkers._assert_preconditions = lambda *a, **kw: None
    icontract._checkers._assert_postconditions = lambda *a, **kw: None


def _configure_deal() -> None:
    import deal  # type: ignore

    deal_version = version.parse(deal.__version__)
    if deal_version < version.parse("4.13.0"):
        raise Exception("CrossHair requires deal version >= 4.13.0")
    if deal_version < version.parse("4.21.2"):
        deal.disable()
    else:
        # deal >= 4.21.2 throws runtime warnings.
        deal.disable(warn=False)


def _make_registrations():
    _reset_all_registrations()
    arraylib.make_registrations()
    binasciilib.make_registrations()
    builtinslib.make_registrations()
    codecslib.make_registrations()
    collectionslib.make_registrations()
    copylib.make_registrations()
    datetimelib.make_registrations()
    dislib.make_registrations()
    functoolslib.make_registrations()
    fractionlib.make_registrations()
    jsonlib.make_registrations()
    importliblib.make_registrations()
    iolib.make_registrations()
    ipaddresslib.make_registrations()
    itertoolslib.make_registrations()
    mathlib.make_registrations()
    oslib.make_registrations()
    pathliblib.make_registrations()
    randomlib.make_registrations()
    relib.make_registrations()
    socketlib.make_registrations()
    statlib.make_registrations()
    structlib.make_registrations()
    timelib.make_registrations()
    typeslib.make_registrations()
    unicodedatalib.make_registrations()
    urlliblib.make_registrations()
    opcode_intercept.make_registrations()
    weakreflib.make_registrations()
    zliblib.make_registrations()

    for target_module, libimpl_name in _LAZY_LIBIMPL_MODULES:
        _register_lazy_libimpl(target_module, libimpl_name)

    installed_plugins.clear()
    plugin_entries = entry_points(group="crosshair.plugin")
    for plugin_entry in plugin_entries:
        installed_plugins.append(plugin_entry.name)
        plugin_entry.load()

    register_lazy_module("icontract", _configure_icontract)
    register_lazy_module("deal", _configure_deal)


_make_registrations()
