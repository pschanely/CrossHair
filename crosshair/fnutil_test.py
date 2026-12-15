import builtins
import inspect
import sys
from dataclasses import dataclass
from typing import Generic, List, Optional

import pytest
from typing_extensions import Self

from crosshair.fnutil import (
    FunctionInfo,
    bind_receiver,
    fn_globals,
    load_function_at_line,
    resolve_signature,
)
from crosshair.util import set_debug


def with_invalid_type_annotation(x: "TypeThatIsNotDefined"):  # type: ignore  # noqa: F821
    pass


def test_fn_globals_on_builtin() -> None:
    assert fn_globals(zip) is builtins.__dict__


def test_resolve_signature_invalid_annotations() -> None:
    sig = resolve_signature(with_invalid_type_annotation)
    assert sig == "name 'TypeThatIsNotDefined' is not defined"


def test_FunctionInfo_signature_error() -> None:
    invalid = FunctionInfo.from_fn(with_invalid_type_annotation)
    assert invalid.get_callable() is None
    assert invalid.signature_error() == "name 'TypeThatIsNotDefined' is not defined"
    assert FunctionInfo.from_fn(test_fn_globals_on_builtin).signature_error() is None


@pytest.mark.skipif(
    sys.version_info >= (3, 13), reason="builtins have signatures as of 3.13"
)
def test_resolve_signature_c_function() -> None:
    sig = resolve_signature(map)
    assert sig == "No signature available"


def test_bind_receiver() -> None:
    sig = inspect.signature(with_invalid_type_annotation)
    typed_sig = bind_receiver(sig, int, int)
    assert typed_sig.parameters["x"].annotation == int


def test_bind_receiver_resolves_self() -> None:
    class Node:
        def link(self, other: "Optional[Self]", rest: "List[Self]") -> "Self":
            return self

    sig = resolve_signature(Node.link)
    assert isinstance(sig, inspect.Signature)
    bound = bind_receiver(sig, Node, Node)
    assert bound.parameters["self"].annotation is Node
    assert bound.parameters["other"].annotation == Optional[Node]
    assert bound.parameters["rest"].annotation == list[Node]
    assert bound.return_annotation is Node


def toplevelfn():
    pass


# NOTE: We test a dataclass because those will have eval()'d members that appear to
# come from the file "<string>".
@dataclass
class Outer:
    def outerfn(self):
        pass

    class Inner:
        def innerfn(self):
            pass


def test_load_function_at_line():
    mymodule = sys.modules[__name__]
    myfile = __file__
    outerfnline = Outer.outerfn.__code__.co_firstlineno
    innerfnline = Outer.Inner.innerfn.__code__.co_firstlineno
    toplevelfnline = toplevelfn.__code__.co_firstlineno
    assert load_function_at_line(mymodule, myfile, 1) is None
    assert load_function_at_line(mymodule, myfile, outerfnline).name == "outerfn"
    assert load_function_at_line(mymodule, myfile, innerfnline).name == "innerfn"
    assert load_function_at_line(mymodule, myfile, toplevelfnline).name == "toplevelfn"


def test_FunctionInfo_get_callable_on_generic():
    assert FunctionInfo.from_class(Generic, "__class_getitem__").get_callable() is None
