from copy import deepcopy
from threading import RLock
from typing import Dict, List, Tuple

import pytest

from crosshair.copyext import CopyMode, copy_failures, deepcopyext
from crosshair.core_and_libs import proxy_for_type, standalone_statespace
from crosshair.libimpl.builtinslib import SymbolicInt
from crosshair.tracers import NoTracing, ResumedTracing


def test_deepcopyext_best_effort():
    lock = RLock()
    input = [lock]

    with pytest.raises(TypeError):
        deepcopy([lock])
    with pytest.raises(TypeError):
        deepcopyext(input, CopyMode.REGULAR, {})

    output = deepcopyext(input, CopyMode.BEST_EFFORT, {})
    assert input is not output
    assert input[0] is output[0]


class RaisesOnCopy:
    def __deepcopy__(self, memo):
        raise ValueError("no copies")


def test_deepcopyext_best_effort_reports_failures():
    uncopyable = RaisesOnCopy()
    input = [1, [uncopyable]]
    memo = {}
    output = deepcopyext(input, CopyMode.BEST_EFFORT, memo)
    assert output[1][0] is uncopyable
    (failure,) = copy_failures(memo)
    assert failure.typ is RaisesOnCopy
    assert str(failure) == "ValueError: no copies"


def test_deepcopyext_best_effort_does_not_report_successful_copies():
    memo = {}
    deepcopyext([1, [2]], CopyMode.BEST_EFFORT, memo)
    assert copy_failures(memo) == []


def test_deepcopyext_reports_lazy_heap_failures():
    with standalone_statespace as space:
        with NoTracing():
            handles = proxy_for_type(List[RaisesOnCopy], "handles")
            memo = {}
            handles_copy = deepcopyext(handles, CopyMode.BEST_EFFORT, memo)
            assert copy_failures(memo) == []
        space.add(len(handles_copy) == 1)
        handles[0]
        with NoTracing():
            assert copy_failures(memo) == []
        handles_copy[0]
        with NoTracing():
            assert len(copy_failures(memo)) == 1


def test_deepcopyext_symbolic_set():
    with standalone_statespace:
        symbolic_int = proxy_for_type(int, "symbolic_int")
        s = {i for i in (symbolic_int, 42)}
        with NoTracing():
            # Ensure this doesn't crash with "Numeric operation on symbolic...":
            deepcopyext(s, CopyMode.REALIZE, {})


def test_deepcopyext_realize(space):
    x = SymbolicInt("x")
    lock = RLock()
    lockarray = [lock]
    input = {"a": ([x], lockarray, lockarray), "b": (x,)}
    output = deepcopyext(input, CopyMode.REALIZE, {})
    assert input is not output
    assert input["a"] is not output["a"]
    assert output["a"][1] is output["a"][2]  # memo preserves identity
    assert type(input["a"][0][0]) is SymbolicInt
    assert type(output["a"][0][0]) is int
    assert type(input["b"][0]) is SymbolicInt
    assert type(output["b"][0]) is int


def test_deepcopyext_tuple_type():
    assert deepcopy(Tuple) is Tuple
    assert deepcopyext(Tuple, CopyMode.REALIZE, {}) is Tuple


class RecursiveType:
    a: "RecursiveType"

    def set(self, a):
        self.a = a


def test_deepcopyext_recursivetype(space):
    recursive_obj = RecursiveType()
    recursive_obj.set(recursive_obj)
    deepcopyext(recursive_obj, CopyMode.REALIZE, {})


class SlottedWithGetstate:
    __slots__ = ("x",)

    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        return (self.x + 1,)

    def __setstate__(self, state):
        self.x = state[0] - 1


class WithGetnewargs:
    def __new__(cls, x):
        obj = super().__new__(cls)
        obj.x = x
        return obj

    def __getnewargs__(self):
        return (self.x + 0,)

    def __getstate__(self):
        return None


@pytest.mark.parametrize("cls", [SlottedWithGetstate, WithGetnewargs])
def test_deepcopyext_realize_runs_reduction_hooks_traced(cls, space):
    x = SymbolicInt("x")
    output = deepcopyext(cls(x), CopyMode.REALIZE, {})
    assert type(output.x) is int


class ReducesToCheckingConstructor:
    def __init__(self, s):
        if not isinstance(s, str):
            raise TypeError
        self.s = s

    def __reduce__(self):
        return (ReducesToCheckingConstructor, (self.s,))


class RestoresWithCheckingSetstate:
    def __init__(self, s):
        self.s = s

    def __setstate__(self, state):
        if not isinstance(state["s"], str):
            raise TypeError
        self.__dict__.update(state)


@pytest.mark.parametrize(
    "cls", [ReducesToCheckingConstructor, RestoresWithCheckingSetstate]
)
def test_deepcopyext_best_effort_reconstructs_traced(cls, space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        original = cls(s)
    memo = {}
    output = deepcopyext(original, CopyMode.BEST_EFFORT, memo)
    assert copy_failures(memo) == []
    assert output is not original


def test_fsum_accepts_dict_values_argument(space):
    d = {"a": proxy_for_type(int, "b")}
    realized_vals = deepcopyext(d.values(), CopyMode.REALIZE, {})
    assert type(next(iter(realized_vals))) is int


def test_stdlib_deepcopy_of_symbolic_object_in_heap():
    with standalone_statespace as space:
        with NoTracing():
            mapping = proxy_for_type(Dict[int, object], "mapping")
        space.add(len(mapping) == 1)
        value = next(iter(mapping.values()))
        deepcopy((mapping, value))


class HasBranchingDeepcopy:
    def __init__(self, x: int):
        self.x = x

    def __deepcopy__(self, memo):
        return HasBranchingDeepcopy(self.x + 1 if self.x > 0 else self.x)


@pytest.mark.parametrize("mode", [CopyMode.REGULAR, CopyMode.BEST_EFFORT])
def test_deepcopyext_runs_deepcopy_hooks_traced(mode, space):
    x = SymbolicInt("x")
    memo = {}
    output = deepcopyext(HasBranchingDeepcopy(x), mode, memo)
    assert copy_failures(memo) == []
    with ResumedTracing():
        assert not space.is_possible(output.x == 1)
