import importlib
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from crosshair.core import proxy_for_type
from crosshair.test_util import simplefs
from crosshair.tracers import NoTracing, ResumedTracing, is_tracing

RECORD_TRACING = """\
from crosshair.tracers import is_tracing
TRACED = is_tracing()
"""

DYNAMIC_IMPORT = {
    "__init__.py": "",
    "outer.py": textwrap.dedent("""\
        def outerfn(x: int) -> int:
            ''' post: _ == x '''
            from .innerx import innerfn
            return innerfn(x)
        """),
    "innerx.py": textwrap.dedent("""
        from crosshair.tracers import is_tracing
        assert not is_tracing()
        def innerfn(x: int) -> int:
            return x
        """),
}


def test_dynamic_import(tmp_path: Path):
    # This imports another module while checking.
    # The inner module asserts that tracing is not enabled.
    simplefs(tmp_path, DYNAMIC_IMPORT)
    ret = subprocess.run(
        [sys.executable, "-m", "crosshair", "check", str(tmp_path / "outer.py")],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    assert (ret.returncode, ret.stdout, ret.stderr) == (0, "", "")


@pytest.fixture
def fresh_modules(tmp_path: Path, monkeypatch):
    simplefs(
        tmp_path,
        {
            "ch702_pkg": {
                "__init__.py": "__all__ = ['starred']\n",
                "plain.py": RECORD_TRACING,
                "starred.py": RECORD_TRACING,
            },
            "ch702_mod.py": RECORD_TRACING,
        },
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    yield
    for name in [n for n in sys.modules if n.startswith("ch702_")]:
        del sys.modules[name]


@pytest.mark.parametrize("name", ["ch702_mod", "ch702_pkg.plain"])
def test_import_module_with_symbolic_name(space, fresh_modules, name):
    symbolic_name = proxy_for_type(str, "symbolic_name")
    with ResumedTracing():
        space.add(symbolic_name == name)
        module = importlib.import_module(symbolic_name)
    assert module is sys.modules[name]
    assert type(module.__name__) is str
    assert not module.TRACED


def test_dunder_import_with_symbolic_name(space, fresh_modules):
    symbolic_name = proxy_for_type(str, "symbolic_name")
    with ResumedTracing():
        space.add(symbolic_name == "ch702_mod")
        module = __import__(symbolic_name)
    assert module is sys.modules["ch702_mod"]
    assert not module.TRACED


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("as_keyword", [True, False])
def test_dunder_import_with_symbolic_fromlist_entry(
    space, fresh_modules, container, as_keyword
):
    entry = proxy_for_type(str, "entry")
    fromlist = container([entry])
    with ResumedTracing():
        space.add(entry == "plain")
        if as_keyword:
            package = __import__("ch702_pkg", fromlist=fromlist)
        else:
            package = __import__("ch702_pkg", None, None, fromlist)
    assert package is sys.modules["ch702_pkg"]
    assert not package.plain.TRACED


@pytest.mark.parametrize(
    "args,kwargs",
    [
        (("ch702_pkg.plain",), {}),
        (("ch702_pkg.plain", None, None, None), {}),
        (("ch702_pkg.plain",), {"fromlist": ()}),
        (("ch702_pkg.plain",), {"fromlist": ("TRACED",)}),
        (("ch702_pkg",), {"fromlist": ("*",)}),
        (("ch702_pkg",), {"fromlist": ["missing"]}),
        (("ch702_pkg",), {"fromlist": [1]}),
        (("plain", {"__package__": "ch702_pkg"}, None, (), 1), {}),
        (("", {"__package__": "ch702_pkg"}), {"fromlist": ["plain"], "level": 1}),
        (("plain",), {"level": 1}),
        (("ch702_missing",), {}),
        ((1,), {}),
    ],
)
def test_dunder_import_matches_cpython(space, fresh_modules, args, kwargs):
    def outcome():
        try:
            result = __import__(*args, **kwargs).__name__
        except Exception as exc:
            result = (type(exc), str(exc))
        with NoTracing():
            loaded = {n for n in sys.modules if n.startswith("ch702_")}
            for name in loaded:
                del sys.modules[name]
        return result, loaded

    __import__("ch702_pkg")
    expected = outcome()
    __import__("ch702_pkg")
    with ResumedTracing():
        actual = outcome()
    assert actual == expected


def test_reload_does_not_trace_module_code(space, fresh_modules):
    module = importlib.import_module("ch702_mod")
    module.TRACED = None
    with ResumedTracing():
        reloaded = importlib.reload(module)
        assert is_tracing()
    assert reloaded is module
    assert module.TRACED is False
