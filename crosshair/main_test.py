import io
import json
import re
import subprocess
import sys
import tempfile
from argparse import Namespace
from os.path import join, split
from typing import Tuple

import pytest

from crosshair.fnutil import NotFound
from crosshair.main import (
    DEFAULT_OPTIONS,
    AnalysisKind,
    AnalysisMessage,
    AnalysisOptionSet,
    List,
    MessageType,
    Path,
    check,
    describe_message,
    diffbehavior,
    set_debug,
    textwrap,
    unwalled_main,
    watch,
)
from crosshair.test_util import simplefs
from crosshair.util import add_to_pypath, load_file

requires_subprocess = pytest.mark.skipif(
    sys.platform == "emscripten", reason="wasm builds cannot spawn subprocesses"
)


@pytest.fixture(autouse=True)
def rewind_modules():
    defined_modules = list(sys.modules.keys())
    yield None
    for name, module in list(sys.modules.items()):
        # Some standard library modules aren't happy with getting reloaded.
        if name.startswith("multiprocessing"):
            continue
        if name not in defined_modules:
            del sys.modules[name]


@pytest.fixture
def root() -> Path:
    return Path(tempfile.mkdtemp())


def call_check(
    files: List[str], options: AnalysisOptionSet = AnalysisOptionSet()
) -> Tuple[int, List[str], List[str]]:
    stdbuf: io.StringIO = io.StringIO()
    errbuf: io.StringIO = io.StringIO()
    retcode = check(
        Namespace(target=files, list_targets=False, json=False), options, stdbuf, errbuf
    )
    stdlines = [ls for ls in stdbuf.getvalue().split("\n") if ls]
    errlines = [ls for ls in errbuf.getvalue().split("\n") if ls]
    return retcode, stdlines, errlines


def call_diffbehavior(fn1: str, fn2: str) -> Tuple[int, List[str]]:
    buf: io.StringIO = io.StringIO()
    errbuf: io.StringIO = io.StringIO()
    retcode = diffbehavior(
        Namespace(fn1=fn1, fn2=fn2, exception_equivalence="type_and_message"),
        DEFAULT_OPTIONS,
        buf,
        errbuf,
    )
    lines = [
        ls for ls in buf.getvalue().split("\n") + errbuf.getvalue().split("\n") if ls
    ]
    return retcode, lines


SIMPLE_FOO = {
    "foo.py": """
def foofn(x: int) -> int:
  ''' post: _ == x '''
  return x + 1
"""
}

FOO_CLASS = {
    "foo.py": """
class Fooey:
  def incr(self, x: int) -> int:
    ''' post: _ == x '''
    return x + 1
"""
}

MIXED_TARGETS = {
    "foo.py": """
def checked_fn(x: int) -> int:
  ''' post: _ == x '''
  return x

def unchecked_fn(x: int) -> int:
  return x

class Fooey:
  def inherited_check(self, x: int) -> int:
    ''' post: _ == x '''
    return x

CONST = 3
"""
}

ASSERT_BASED_FOO = {
    "foo.py": """
def foofn(x: int) -> int:
  ''' :raises KeyError: when input is 999 '''
  assert x >= 100
  x = x + 1
  if x == 1000:
      raise KeyError
  assert x != 101
  return x
"""
}

FOO_WITH_CONFIRMABLE_AND_PRE_UNSAT = {
    "foo.py": """
def foo_confirmable(x: int) -> int:
  ''' post: _ > x '''
  return x + 1
def foo_pre_unsat(x: int) -> int:
  '''
  pre: x != x
  post: True
  '''
  return x
"""
}

FOO_STATIC_AND_CLASSMETHODS = {
    "foo.py": """
class Fooey:
  @staticmethod
  def static_incr(x: int) -> int:
    ''' post: _ == x '''
    return x + 1
  @classmethod
  def classmethod_incr(cls, x: int) -> int:
    ''' post: _ == x '''
    assert cls == Fooey
    return x + 1
"""
}

OUTER_INNER = {
    "outer": {
        "__init__.py": "",
        "inner.py": """
def foofn(x: int) -> int:
  ''' post: _ == x '''
  return x
""",
    }
}

CIRCULAR_WITH_GUARD = {
    "first.py": """
import typing
if typing.TYPE_CHECKING:
    from second import Second
class First():
    def __init__(self, f: "Second") -> None:
        ''' post: True '''
""",
    "second.py": """
from first import First
class Second():
    pass
""",
}


DIRECTIVES_TREE = {
    "outerpkg": {
        "__init__.py": "# crosshair: off",
        "outermod.py": textwrap.dedent("""\
            def fn1():
                assert True
                raise Exception
            """),
        "innerpkg": {
            "__init__.py": "# crosshair: on",
            "innermod.py": textwrap.dedent("""\
                # crosshair: off
                def fn2():
                    # crosshair: on
                    assert True
                    raise Exception  # this is the only function that's enabled
                def fn3():
                    assert True
                    raise Exception
                """),
        },
    }
}


def test_load_file(root):
    simplefs(root, SIMPLE_FOO)
    module = load_file(join(root, "foo.py"))
    assert module is not None
    assert module.foofn(5) == 6


def test_check_by_filename(root):
    simplefs(root, SIMPLE_FOO)
    retcode, lines, _ = call_check([str(root / "foo.py")])
    assert retcode == 1
    assert len(lines) == 1
    assert "foo.py:3: error: false when calling foofn" in lines[0]


@pytest.mark.smoke
def test_check_by_class(root):
    simplefs(root, FOO_CLASS)
    with add_to_pypath(root):
        retcode, lines, _ = call_check(["foo.Fooey"])
        assert retcode == 1
        assert len(lines) == 1
        assert "foo.py:4: error: false when calling incr" in lines[0]


def test_check_failure_via_main(root):
    simplefs(root, SIMPLE_FOO)
    try:
        sys.stdout = io.StringIO()
        assert unwalled_main(["check", str(root / "foo.py")]) == 1
    finally:
        sys.stdout = sys.__stdout__


def test_check_ok_via_main(root):
    # contract is assert-based, but we do not analyze that type.
    simplefs(root, ASSERT_BASED_FOO)
    try:
        sys.stdout = io.StringIO()
        exitcode = unwalled_main(
            [
                "check",
                str(root / "foo.py"),
                "--analysis_kind=PEP316,icontract",
            ]
        )
        assert exitcode == 0
    finally:
        sys.stdout = sys.__stdout__


def test_no_args_prints_usage(root):
    try:
        sys.stderr = io.StringIO()
        exitcode = unwalled_main([])
    finally:
        out = sys.stderr.getvalue()
        sys.stderr = sys.__stderr__
    assert exitcode == 2
    assert re.search(r"^usage", out)


def test_assert_mode_e2e(root, capsys: pytest.CaptureFixture[str]):
    simplefs(root, ASSERT_BASED_FOO)
    exitcode = unwalled_main(["check", str(root / "foo.py"), "--analysis_kind=asserts"])
    out, err = capsys.readouterr()
    assert err == ""
    assert re.search(
        r"foo.py\:8\: error\: AssertionError\:  when calling foofn\(100\)", out
    )
    assert len([ls for ls in out.split("\n") if ls]) == 1
    assert exitcode == 1


def test_assert_without_checkable(root, capsys: pytest.CaptureFixture[str]):
    simplefs(root, SIMPLE_FOO)
    exitcode = unwalled_main(["check", str(root / "foo.py"), "--analysis_kind=asserts"])
    out, err = capsys.readouterr()
    assert (
        err
        == "WARNING: Targets found, but contain no checkable functions.\nHINT: Ensure that your functions to analyze lead with assert statements.\n"
    )
    assert out == ""
    assert exitcode == 0


def test_list_targets_reports_checked_and_skipped(root, capsys):
    simplefs(root, MIXED_TARGETS)
    exitcode = unwalled_main(["check", str(root / "foo.py"), "--list_targets"])
    out, err = capsys.readouterr()
    assert err == ""
    lines = [ln for ln in out.split("\n") if ln]
    assert len(lines) == 4
    assert lines[0].endswith("foo.py:10: info: foo.Fooey.inherited_check: checked")
    assert lines[1].endswith("foo.py:2: info: foo.checked_fn: checked")
    assert lines[2].endswith(
        "foo.py:6: info: foo.unchecked_fn: not checked (no postconditions)"
    )
    assert lines[3] == "2 of 3 potential targets would be analyzed."
    assert exitcode == 0


UNRESOLVABLE_SIGNATURE_FOO = {
    "foo.py": """
def missing_annotation(p: "NotDefinedAnywhere") -> int:
    ''' post: _ == 2 '''
    return 1

def fine(x: int) -> int:
    return x
"""
}


def test_unresolvable_signature_is_reported(root, capsys):
    simplefs(root, UNRESOLVABLE_SIGNATURE_FOO)
    reason = "cannot determine signature: name 'NotDefinedAnywhere' is not defined"
    with add_to_pypath(root):
        assert unwalled_main(["check", str(root / "foo.py"), "--list_targets"]) == 0
        out, _ = capsys.readouterr()
        assert f"foo.missing_annotation: not checked ({reason})" in out

        assert unwalled_main(["cover", str(root / "foo.py")]) == 0
        out, err = capsys.readouterr()
        assert f"Skipping foo.missing_annotation: {reason}" in err
        assert "fine(0)" in out

        assert unwalled_main(["search", "foo.missing_annotation"]) == 2
        _, err = capsys.readouterr()
        assert (
            'Cannot determine signature of "foo.missing_annotation": '
            "name 'NotDefinedAnywhere' is not defined"
        ) in err


def test_list_targets_json(root, capsys):
    simplefs(root, MIXED_TARGETS)
    exitcode = unwalled_main(
        ["check", str(root / "foo.py"), "--list_targets", "--json"]
    )
    out, err = capsys.readouterr()
    assert err == ""
    assert exitcode == 0
    report = json.loads(out)
    checked = sorted(t["name"] for t in report["targets"] if t["checked"])
    assert checked == ["foo.Fooey.inherited_check", "foo.checked_fn"]
    unchecked = {t["name"]: t["reason"] for t in report["targets"] if not t["checked"]}
    assert unchecked == {"foo.unchecked_fn": "no postconditions"}
    for target in report["targets"]:
        assert target["filename"].endswith("foo.py")
        assert isinstance(target["line"], int)


def test_json_without_list_targets_is_an_error(root, capsys):
    simplefs(root, SIMPLE_FOO)
    exitcode = unwalled_main(["check", str(root / "foo.py"), "--json"])
    out, err = capsys.readouterr()
    assert out == ""
    assert err == "--json is only supported with --list_targets.\n"
    assert exitcode == 2


def test_directives(root):
    simplefs(root, DIRECTIVES_TREE)
    ret, out, err = call_check(
        [str(root)], AnalysisOptionSet(analysis_kind=[AnalysisKind.asserts])
    )
    assert err == []
    assert ret == 1
    assert re.search(r"innermod.py:5: error: Exception:  when calling fn2()", out[0])
    assert len(out) == 1


def test_directives_on_check_with_linenumbers(root):
    simplefs(root, DIRECTIVES_TREE)
    ret, out, err = call_check(
        [str(root / "outerpkg" / "innerpkg" / "innermod.py") + ":5"],
        AnalysisOptionSet(analysis_kind=[AnalysisKind.asserts]),
    )
    assert err == []
    assert ret == 1
    assert re.search(r"innermod.py:5: error: Exception:  when calling fn2()", out[0])
    assert len(out) == 1


def test_report_confirmation(root):
    simplefs(root, FOO_WITH_CONFIRMABLE_AND_PRE_UNSAT)
    retcode, lines, _ = call_check([str(root / "foo.py")])
    assert retcode == 0
    assert lines == []
    # Now, turn on confirmations with the `--report_all` option:
    retcode, lines, _ = call_check(
        [str(root / "foo.py")], options=AnalysisOptionSet(report_all=True)
    )
    assert retcode == 0
    assert len(lines) == 2
    output_text = "\n".join(lines)
    assert "foo.py:3: info: Confirmed over all paths." in output_text
    assert "foo.py:7: info: Unable to meet precondition." in output_text


def test_cover_static_and_classmethods(root: Path, capsys: pytest.CaptureFixture[str]):
    simplefs(root, FOO_STATIC_AND_CLASSMETHODS)
    ret = unwalled_main(["cover", str(root / "foo.py")])
    out, err = capsys.readouterr()
    assert err == ""
    assert out == "static_incr(0)\nclassmethod_incr(Fooey, 0)\n"
    assert ret == 0


def test_check_nonexistent_filename(root):
    simplefs(root, SIMPLE_FOO)
    retcode, _, errlines = call_check([str(root / "notexisting.py")])
    assert retcode == 2
    assert len(errlines) == 1
    assert "File not found" in errlines[0]
    assert "notexisting.py" in errlines[0]


@pytest.mark.smoke
def test_check_by_module(root):
    simplefs(root, SIMPLE_FOO)
    with add_to_pypath(root):
        retcode, lines, _ = call_check(["foo"])
        assert retcode == 1
        assert len(lines) == 1
        assert "foo.py:3: error: false when calling foofn" in lines[0]


def test_check_nonexistent_module(root):
    simplefs(root, SIMPLE_FOO)
    retcode, _, errlines = call_check(["notexisting"])
    assert retcode == 2
    assert "Module 'notexisting' was not found" in errlines[-1]


@pytest.mark.smoke
def test_check_by_package(root):
    simplefs(root, OUTER_INNER)
    with add_to_pypath(root):
        retcode, lines, _ = call_check(["outer.inner.foofn"])
        assert retcode == 0
        assert len(lines) == 0


def test_check_nonexistent_member(root):
    simplefs(root, OUTER_INNER)
    with add_to_pypath(root), pytest.raises(NotFound):
        call_check(["outer.inner.nonexistent"])


def test_check_circular_with_guard(root):
    simplefs(root, CIRCULAR_WITH_GUARD)
    with add_to_pypath(root):
        retcode, lines, _ = call_check([str(root / "first.py")])
        assert retcode == 0


def test_check_not_deterministic(root) -> None:
    NOT_DETERMINISTIC_FOO = {
        "foo.py": """
_GLOBAL_THING = [42]

def wonky_foo(i: int) -> int:
    '''post: True'''
    _GLOBAL_THING[0] += 1
    if i > _GLOBAL_THING[0]:
        pass
    return True
_GLOBAL_THING = [True]

def regular_foo(i: int) -> int:
    '''post: True'''
    return i
"""
    }
    simplefs(root, NOT_DETERMINISTIC_FOO)
    with add_to_pypath(root):
        retcode, lines, errlines = call_check([str(root / "foo.py")])
        assert errlines == []
        assert (
            "NotDeterministic: Found a different execution paths after making the same decisions"
            in lines[0]
        )
        assert retcode == 1


WONKY_FOO = {
    "foo.py": """
_GLOBAL_THING = [42]

def wonky_foo(i: int) -> int:
    _GLOBAL_THING[0] += 1
    if i > _GLOBAL_THING[0]:
        pass
    return i

def plain_foo(i: int) -> int:
    return i
"""
}


def test_cover_not_deterministic(root, capsys) -> None:
    simplefs(
        root,
        {
            "foo.py": """
_GLOBAL_THING = [42]

def wonky_foo(i: int) -> int:
    _GLOBAL_THING[0] += 1
    if i > _GLOBAL_THING[0]:
        pass
    return i
"""
        },
    )
    with add_to_pypath(root):
        ret = unwalled_main(["cover", str(root / "foo.py")])
    out, err = capsys.readouterr()
    # Nondeterminism is reported, but paths found are still emitted (not aborted):
    assert "not behaving deterministically" in err
    assert "wonky_foo(" in out
    assert ret == 2


def test_diffbehavior_not_deterministic(root) -> None:
    simplefs(root, WONKY_FOO)
    with add_to_pypath(root):
        retcode, lines = call_diffbehavior("foo.wonky_foo", "foo.plain_foo")
    assert any("not behaving deterministically" in ls for ls in lines)
    assert retcode == 2


SIDE_EFFECT_FOO = {
    "foo.py": """
from crosshair.auditwall import SideEffectDetected

def writing_foo(i: int) -> int:
    if i > 5:
        raise SideEffectDetected("blocked a write")
    return i

def always_writing_foo(i: int) -> int:
    raise SideEffectDetected("blocked a write")

def plain_foo(i: int) -> int:
    return i
"""
}


def test_cover_side_effect(root, capsys):
    simplefs(root, SIDE_EFFECT_FOO)
    with add_to_pypath(root):
        ret = unwalled_main(
            ["cover", "--example_output_format=pytest", str(root / "foo.py")]
        )
    out, err = capsys.readouterr()
    assert "Stopped exploring writing_foo: blocked a write" in err
    assert "SideEffectDetected" not in out
    assert "def test_plain_foo" in out
    assert ret == 2


def test_search_side_effect(root, capsys):
    simplefs(root, SIDE_EFFECT_FOO)
    with add_to_pypath(root):
        ret = unwalled_main(["search", "foo.always_writing_foo"])
    out, err = capsys.readouterr()
    assert "Stopped exploring foo.always_writing_foo: blocked a write" in err
    assert ret == 2


def test_search_side_effect_with_symbolic_message(root, capsys):
    simplefs(
        root,
        {
            "foo.py": """
from crosshair.auditwall import SideEffectDetected

def writing_foo(s: str) -> str:
    raise SideEffectDetected(s)
"""
        },
    )
    with add_to_pypath(root):
        ret = unwalled_main(["search", "foo.writing_foo"])
    out, err = capsys.readouterr()
    assert "Stopped exploring foo.writing_foo: " in err
    assert ret == 2


def test_check_side_effect(root):
    simplefs(
        root,
        {
            "foo.py": """
from crosshair.auditwall import SideEffectDetected

def writing_foo(i: int) -> int:
    '''post: True'''
    if i > 5:
        raise SideEffectDetected("blocked a write")
    return i
"""
        },
    )
    retcode, lines, _ = call_check([str(root / "foo.py")])
    assert retcode == 1
    assert len(lines) == 1
    expected = "error: SideEffectDetected: blocked a write when calling writing_foo("
    assert expected in lines[0]


def test_diffbehavior_side_effect(root):
    simplefs(root, SIDE_EFFECT_FOO)
    with add_to_pypath(root):
        retcode, lines = call_diffbehavior("foo.writing_foo", "foo.plain_foo")
    assert lines == [
        "Stopped exploring foo.writing_foo and foo.plain_foo: blocked a write"
    ]
    assert retcode == 2


def test_watch(root):
    # Just to make sure nothing explodes
    simplefs(root, SIMPLE_FOO)
    retcode = watch(
        Namespace(directory=[str(root)]),
        AnalysisOptionSet(),
        max_watch_iterations=2,
    )
    assert retcode == 0


def test_diff_behavior_same(root):
    simplefs(root, SIMPLE_FOO)
    with add_to_pypath(root):
        retcode, lines = call_diffbehavior("foo.foofn", str(root / "foo.py:2"))
        assert len(lines) == 2
        assert re.fullmatch(
            r"No differences found\. \(attempted \d+ iterations\)", lines[0]
        )
        assert lines[1] == "All paths exhausted, functions are likely the same!"
        assert retcode == 0


def test_diff_behavior_different(root):
    simplefs(
        root,
        {
            "foo.py": """
def add(x: int, y: int) -> int:
  return x + y
def faultyadd(x: int, y: int) -> int:
  return 42 if (x, y) == (10, 10) else x + y
"""
        },
    )
    with add_to_pypath(root):
        retcode, lines = call_diffbehavior("foo.add", "foo.faultyadd")
        assert retcode == 1
        assert lines == [
            "Given: (x=10, y=10),",
            "        foo.add : returns 20",
            "  foo.faultyadd : returns 42",
        ]


def test_diff_behavior_error(root):
    retcode, lines = call_diffbehavior("foo.unknown", "foo.unknown")
    assert retcode == 2
    assert re.search(".*NotFound", lines[0])


def test_diff_behavior_targeting_error(root):
    simplefs(root, SIMPLE_FOO)
    with add_to_pypath(root):
        retcode, lines = call_diffbehavior("foo.foofn", "foo")
        assert retcode == 2
        assert lines == ['"foo" does not target a function.']


@pytest.mark.smoke
def test_diff_behavior_via_main(root):
    simplefs(root, SIMPLE_FOO)
    sys.stdout = io.StringIO()
    try:
        with add_to_pypath(root):
            assert unwalled_main(["diffbehavior", "foo.foofn", "foo.foofn"]) == 0
    finally:
        out = sys.stdout.getvalue()
        sys.stdout = sys.__stdout__
    import re

    assert re.search("No differences found", out)


def test_cover(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    simplefs(tmp_path, SIMPLE_FOO)
    with add_to_pypath(str(tmp_path)):
        assert unwalled_main(["cover", "foo.foofn"]) == 0
    assert capsys.readouterr().out == "foofn(0)\n"
    with add_to_pypath(str(tmp_path)):
        args = ["cover", "foo.foofn", "--example_output_format=arg_dictionary"]
        assert unwalled_main(args) == 0
    assert capsys.readouterr().out == '{"x": 0}\n'


def test_search(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    simplefs(tmp_path, SIMPLE_FOO)
    with add_to_pypath(str(tmp_path)):
        assert unwalled_main(["search", "foo.foofn"]) == 0
    assert capsys.readouterr().out == '{"x": 0}\n'


@pytest.mark.smoke
@requires_subprocess
def test_main_as_subprocess(tmp_path: Path):
    # This helps check things like addaudithook() which we don't want to run inside
    # the testing process.
    simplefs(tmp_path, SIMPLE_FOO)
    completion = subprocess.run(
        [sys.executable, "-Werror", "-m", "crosshair", "check", str(tmp_path)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    assert completion.returncode == 1
    assert completion.stderr == ""
    assert "foo.py:3: error: false when calling foofn" in completion.stdout


@requires_subprocess
def test_mypycrosshair_command():
    example_file = join(
        split(__file__)[0], "examples", "PEP316", "bugs_detected", "showcase.py"
    )
    completion = subprocess.run(
        [
            sys.executable,
            f"-c",
            f"import crosshair.main;"
            + f"crosshair.main.mypy_and_check([r'{example_file}'])",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
    )
    assert completion.stderr.strip() == "", f"stderr was '''{completion.stderr}'''"
    if completion.returncode != 1:
        print(completion.stdout)
        assert False, f"Return code was {completion.returncode}"


def test_describe_message():
    msg = AnalysisMessage(MessageType.PRE_UNSAT, "unsat", "filename", 1, 1, "traceback")
    opts = DEFAULT_OPTIONS.overlay(report_all=True, report_verbose=True)
    assert describe_message(msg, opts).split("\n") == [
        "traceback",
        "\x1b[91mI am having trouble finding any valid inputs.\x1b[0m",
        "filename:1:",
        "",
        "unsat",
        "",
    ]
