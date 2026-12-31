import binascii
import datetime
import functools
import re
import textwrap
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from io import StringIO
from typing import Callable, Optional

import pytest

from crosshair.fnutil import FunctionInfo
from crosshair.options import DEFAULT_OPTIONS
from crosshair.path_cover import (
    CoverageType,
    import_statements_for_references,
    output_eval_exression_paths,
    output_pytest_paths,
    path_cover,
)
from crosshair.statespace import context_statespace
from crosshair.tracers import NoTracing
from crosshair.util import ReferencedIdentifier


def _foo(x: int) -> int:
    if x > 100:
        return 100
    return x


def _regex(x: str) -> bool:
    compiled = re.compile("f(o)+")
    return bool(compiled.fullmatch(x))


def _exceptionex(x: int) -> int:
    if x == 42:
        raise ValueError
    return x


def _symbolic_exception_example(x: str) -> str:
    if x == "foo'bar\"baz":
        raise ValueError(x)
    return x


def _has_no_successful_paths(x: int) -> None:
    with NoTracing():
        context_statespace().defer_assumption("fail", lambda: False)


class _NoRepr:
    def __init__(self, x: int):
        self.x = x


def _make_no_repr(x: int) -> _NoRepr:
    return _NoRepr(x)


def _float_branch(x: int) -> str:
    if 0 <= x < 10 and x * 0.1 == 0.3:
        return "equal"
    return "not equal"


@dataclass
class Train:
    class Color(Enum):
        RED = 0

    color: Color


def _paint_train(train: Train, color: Train.Color) -> Train:
    return Train(color=color)


class Account:
    class Overdrawn(Exception):
        pass


def _withdraw(balance: int) -> int:
    if balance < 0:
        raise Account.Overdrawn("no money")
    return balance


def _raise_local_exception(x: int) -> None:
    class LocalError(Exception):
        pass

    raise LocalError


def _next_day(day: datetime.date) -> datetime.date:
    return day + datetime.timedelta(days=1)


def _halve(x: int) -> Fraction:
    return Fraction(x, 2)


def _infinite_complex(x: int) -> complex:
    return complex(float("inf"), 1.0)


def _nested_infinite_complex(x: int) -> list:
    value = complex(float("inf"), 1.0)
    return [value, (value,), {"k": value}, {value}]


class Error(Exception):
    pass


def _raise_either_error(x: int) -> None:
    if x > 0:
        raise Error("ours")
    raise binascii.Error("theirs")


def _raise_dynamic_exception(x: int) -> None:
    raise type("Dyn", (ValueError,), {})("hi")


OPTS = DEFAULT_OPTIONS.overlay(max_iterations=10)
foo = FunctionInfo.from_fn(_foo)
decorated_foo = FunctionInfo.from_fn(functools.lru_cache()(_foo))
regex = FunctionInfo.from_fn(_regex)
exceptionex = FunctionInfo.from_fn(_exceptionex)
symbolic_exception_example = FunctionInfo.from_fn(_symbolic_exception_example)
has_no_successful_paths = FunctionInfo.from_fn(_has_no_successful_paths)
paint_train = FunctionInfo.from_fn(_paint_train)
float_branch = FunctionInfo.from_fn(_float_branch)
withdraw = FunctionInfo.from_fn(_withdraw)
raise_local_exception = FunctionInfo.from_fn(_raise_local_exception)
make_no_repr = FunctionInfo.from_fn(_make_no_repr)


def test_path_cover_foo() -> None:
    paths = list(path_cover(foo, OPTS, CoverageType.OPCODE))
    assert len(paths) == 2
    small, large = sorted(paths, key=lambda p: p.result)  # type: ignore
    assert large.result == "100"
    assert large.args.arguments["x"] > 100
    assert small.result == repr(small.args.arguments["x"])


def test_path_cover_decorated_foo() -> None:
    paths = list(path_cover(decorated_foo, OPTS, CoverageType.OPCODE))
    assert len(paths) == 2


def test_path_cover_regex() -> None:
    paths = list(path_cover(regex, OPTS, CoverageType.OPCODE))
    assert len(paths) == 1
    paths = list(path_cover(regex, OPTS, CoverageType.PATH))
    input_output = set((p.args.arguments["x"], p.result) for p in paths)
    assert ("foo", "True") in input_output


def test_path_cover_exception_example() -> None:
    paths = list(path_cover(exceptionex, OPTS, CoverageType.OPCODE))
    out, err = StringIO(), StringIO()
    output_eval_exression_paths(_exceptionex, paths, out, err)
    assert "_exceptionex(42)" in out.getvalue()


def test_path_cover_symbolic_exception_message() -> None:
    paths = list(path_cover(symbolic_exception_example, OPTS, CoverageType.OPCODE))
    _imports, lines = output_pytest_paths(_symbolic_exception_example, paths)
    expected = textwrap.dedent("""\
        def test__symbolic_exception_example():
            with pytest.raises(ValueError, match='foo\\'bar"baz'):
                _symbolic_exception_example('foo\\'bar"baz')""")
    assert expected in "\n".join(lines)


def test_has_no_successful_paths() -> None:
    assert list(path_cover(has_no_successful_paths, OPTS, CoverageType.OPCODE)) == []


def test_path_cover_lambda() -> None:
    def lambdaFn(a: Optional[Callable[[int], int]]):
        if a:
            return a(2) + 4
        else:
            return "hello"

    paths = path_cover(FunctionInfo.from_fn(lambdaFn), OPTS, CoverageType.OPCODE)
    results = [p.result for p in paths]
    assert repr("hello") in results
    assert any(r.isdigit() for r in results)


def test_path_cover_pytest_output() -> None:
    paths = list(path_cover(paint_train, OPTS, CoverageType.OPCODE))
    references, lines = output_pytest_paths(_paint_train, paths)
    assert lines == [
        "def test__paint_train():",
        "    assert _paint_train(Train(Train.Color.RED), Train.Color.RED) == Train(color=Train.Color.RED)",
        "",
    ]
    assert import_statements_for_references(references) == {
        "from crosshair.path_cover_test import _paint_train",
        "from crosshair.path_cover_test import Train",
    }


def test_path_cover_pytest_output_imports_exception():
    paths = list(path_cover(withdraw, OPTS, CoverageType.OPCODE))
    references, lines = output_pytest_paths(_withdraw, paths)
    assert "    with pytest.raises(Account.Overdrawn, match='no\\\\ money'):" in lines
    assert import_statements_for_references(references) == {
        "from crosshair.path_cover_test import _withdraw",
        "from crosshair.path_cover_test import Account",
        "import pytest",
    }


def test_path_cover_pytest_output_local_exception():
    paths = list(path_cover(raise_local_exception, OPTS, CoverageType.OPCODE))
    _references, lines = output_pytest_paths(_raise_local_exception, paths)
    assert "    with pytest.raises(LocalError):" in lines


def _run_pytest_output(fn):
    paths = list(path_cover(FunctionInfo.from_fn(fn), OPTS, CoverageType.OPCODE))
    references, lines = output_pytest_paths(fn, paths)
    imports = import_statements_for_references(references)
    namespace = {}
    exec("\n".join([*imports, *lines]), namespace)
    tests = [v for name, v in namespace.items() if name.startswith("test_")]
    assert tests
    return imports, tests


@pytest.mark.parametrize(
    "fn",
    [_next_day, _halve, _withdraw, _infinite_complex, _nested_infinite_complex],
)
def test_path_cover_pytest_output_is_runnable(fn):
    _imports, tests = _run_pytest_output(fn)
    for test in tests:
        test()


def test_path_cover_pytest_output_does_not_import_colliding_names():
    imports, tests = _run_pytest_output(_raise_either_error)
    assert not any(i.endswith(" import Error") for i in imports)
    assert len(tests) == 2
    for test in tests:
        with pytest.raises(NameError):
            test()


def test_path_cover_pytest_output_does_not_import_unresolvable_exception():
    imports, tests = _run_pytest_output(_raise_dynamic_exception)
    assert not any("Dyn" in i for i in imports)


def test_import_statements_for_references():
    module = __name__
    assert import_statements_for_references(
        {
            ReferencedIdentifier("builtins", "ValueError"),
            ReferencedIdentifier("", "datetime"),
            ReferencedIdentifier(module, "Train.Color"),
            ReferencedIdentifier(module, "Fraction"),
            ReferencedIdentifier("fractions", "Fraction"),
            ReferencedIdentifier(module, "_raise_local_exception.<locals>.LocalError"),
            ReferencedIdentifier(module, "Train.NoSuchName"),
            ReferencedIdentifier("no_such_module", "Thing"),
        }
    ) == {
        "import datetime",
        f"from {module} import Train",
        f"from {module} import Fraction",
        "from fractions import Fraction",
    }


def test_path_cover_reports_concrete_outcomes() -> None:
    paths = list(path_cover(float_branch, OPTS, CoverageType.PATH))
    assert paths
    for path in paths:
        assert path.result == repr(_float_branch(**path.args.arguments))


def test_path_cover_result_without_repr() -> None:
    paths = list(path_cover(make_no_repr, OPTS, CoverageType.OPCODE))
    assert paths
    for path in paths:
        assert path.exc_type is None
        assert re.fullmatch(r"<\S+\._NoRepr object at 0x[0-9A-Fa-f]+>", path.result)
