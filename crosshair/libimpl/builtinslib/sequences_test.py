import collections.abc
import copy
import sys
from array import array
from bisect import bisect_left
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

import pytest

from crosshair.behavior_compare import summarize_execution
from crosshair.core import deep_realize, proxy_for_type, realize, standalone_statespace
from crosshair.libimpl.builtinslib import SymbolicInt, smt_not
from crosshair.libimpl.builtinslib.sequences import (
    SequenceConcatenation,
    ShellMutableSequence,
    SliceView,
    SymbolicArrayBasedUniformTuple,
    SymbolicBoundedIntTuple,
    SymbolicRange,
    cut_slice,
    sequences_equal,
)
from crosshair.statespace import (
    CANNOT_CONFIRM,
    CONFIRMED,
    POST_FAIL,
    StateSpace,
)
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import CrossHairValue

_LEXICOGRAPHIC_CASES = [
    ([], []),
    ([], [1]),
    ([1], [1, 2]),
    ([1, 2], [1, 2]),
    ([1, 2], [1, 3]),
    ([2], [1, 9]),
]


def _constrain_seq(space, seq, values):
    space.add(len(seq) == len(values))
    for idx, value in enumerate(values):
        space.add(seq[idx] == value)


def test_SequenceConcatenation_comparison() -> None:
    compound = SequenceConcatenation((11, 22), (33, 44))
    assert compound == (11, 22, 33, 44)
    assert compound < (22, 33, 44)
    assert compound >= (11, 22, 33)  # type: ignore


def test_SequenceConcatenation_comparison_across_types() -> None:
    compound = SequenceConcatenation([11, 22], [33, 44])
    assert compound == array("h", [11, 22, 33, 44])
    assert compound != array("h", [11, 22, 33, 45])


def test_sequences_equal_across_types() -> None:
    shell = ShellMutableSequence([11, 22])
    assert sequences_equal(shell, array("h", [11, 22]))
    shell.append(33)
    assert sequences_equal(shell, array("h", [11, 22, 33]))
    assert not sequences_equal(shell, array("h", [11, 22, 34]))


def test_ShellMutableSequence_compares_like_a_list() -> None:
    shell = ShellMutableSequence([11, 22])
    assert shell == [11, 22]
    assert shell != (11, 22)
    assert shell != array("h", [11, 22])
    with pytest.raises(TypeError):
        shell < (11, 22)
    with pytest.raises(TypeError):
        shell + (33,)


def test_SliceView_comparison() -> None:
    sliced = SliceView((00, 11, 22, 33, 44, 55), 1, 5)
    assert sliced == (11, 22, 33, 44)
    assert sliced < (22, 33, 44)
    assert sliced >= (11, 22, 33)  # type: ignore


def test_slice_view() -> None:
    nums = ["0", "1", "2", "3", "4", "5"]
    ctr = 0
    for start in [0, 1, 2, 3, 4, 5, 6]:
        for stop in range(start, 7):
            view = SliceView(nums, start, stop)
            concrete = nums[start:stop]
            assert list(view) == concrete, (
                f"{ctr}: {start}:{stop}: {view} vs {concrete}"
            )
            if stop - start > 0:
                assert view[0] == nums[start]
            ctr += 1


def test_ShellMutableSequence_slice_assignment() -> None:
    ls = ["0", "1", "2", "3"]
    shell = ShellMutableSequence(ls)
    assert shell == shell
    assert shell == ls
    shell[1:3] = ["1", "1.5", "2"]
    assert shell == ["0", "1", "1.5", "2", "3"]
    assert shell == shell


def test_ShellMutableSequence_assignment_negative_index() -> None:
    ls = ShellMutableSequence(["a", "a"])
    ls[-1] = "b"
    assert ls == ["a", "b"]


def test_ShellMutableSequence_assignment_bad_index() -> None:
    with pytest.raises(TypeError):
        ShellMutableSequence([])["whoa"] = 3


def test_ShellMutableSequence_assignment_out_of_bounds() -> None:
    with pytest.raises(IndexError):
        ShellMutableSequence(["b", "c"])[-3] = "a"


def test_ShellMutableSequence_sort_invalid_args() -> None:
    s = ShellMutableSequence(SequenceConcatenation([], []))
    if sys.version_info < (3, 12):
        with pytest.raises(TypeError):
            s.sort(reverse="badvalue")
    else:
        s.sort(reverse="badvalue")  # no exception on 3.12


def test_ShellMutableSequence_assignment_doesnt_pollute() -> None:
    a = ShellMutableSequence([1, 2])
    b = a + ShellMutableSequence([3, 4])
    assert b == [1, 2, 3, 4]
    a.append(3)
    assert b == [1, 2, 3, 4]


def test_ShellMutableSequence_assignment_doesnt_get_polluted() -> None:
    a = [1, 2]
    b = a + ShellMutableSequence([3, 4])
    assert b == [1, 2, 3, 4]
    a.append(3)
    assert b == [1, 2, 3, 4]


def test_SequenceConcatenation_operators() -> None:
    s = SequenceConcatenation([4], [6]) + [8]
    assert s == [4, 6, 8]
    assert type(s) == SequenceConcatenation
    s = [2] + SequenceConcatenation([4], [6])
    assert s == [2, 4, 6]
    assert type(s) == SequenceConcatenation


@pytest.mark.parametrize("start", [-3, -1, 0, 1, 3, None])
@pytest.mark.parametrize("stop", [-2, -1, 0, 1, 2, None])
def test_slice_view_slice(start, stop) -> None:
    allnums = ["0", "1", "2", "3"]
    innernums = SliceView(allnums, 1, 3)
    concrete = ["1", "2"][start:stop]
    assert list(innernums[start:stop]) == concrete


@pytest.mark.parametrize("cut", [-2, 1, 3, 7])
@pytest.mark.parametrize("step", [-2, -1, 1, 2, 3])
@pytest.mark.parametrize("stop", [0, 2, 4, 6])
@pytest.mark.parametrize("start", [0, 1, 2, 3, 4, 5, 6])
def test_cut_slice(start, stop, step, cut):
    left, right = cut_slice(start, stop, step, cut)
    litems = list(range(left.start, left.stop, left.step))
    ritems = list(range(right.start, right.stop, right.step))
    expected = list(range(start, stop, step))
    assert expected == litems + ritems, f"{litems}+{ritems}, expected {expected}"


@pytest.mark.parametrize("idx", [-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6])
def test_SequenceConcatenation_indexed(idx) -> None:
    c1 = SequenceConcatenation(SequenceConcatenation((11, 22), ()), (33,))
    # c1 = SequenceConcatenation((11, 22), (33,))
    c2 = [11, 22, 33]
    r1 = summarize_execution(lambda x: c1[x], (idx,), detach_path=False)
    expected = summarize_execution(lambda x: c2[x], (idx,), detach_path=False)
    assert r1 == expected


@pytest.mark.parametrize("step", [None, -1, 1, 2, -2, 3, -3])
@pytest.mark.parametrize("stop", [None, 0, 2, 4, 6, -2, -4, -6])
@pytest.mark.parametrize("start", [None, 0, 1, 2, 3, 4, 5, 6, -1, -2, -3, -4, -5, -6])
def test_SequenceConcatenation_sliced(start, stop, step) -> None:
    c1 = SequenceConcatenation((11, 22, 33), (44, 55))
    c2 = [11, 22, 33, 44, 55]
    s = slice(start, stop, step)
    r1 = list(c1[s])
    expected = c2[s]
    assert r1 == expected


@pytest.mark.demo
def test_range() -> None:
    def f(n: int) -> Sequence[int]:
        """
        Can the length of range() be different than the integer we pass to it?

        post: len(_) == n
        """
        return range(n)

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("other", ["ab", 7, 1.5, True, [1, "a"]])
def test_symbolic_bounded_int_tuple_rejects_incompatible_unification_values(
    space, other
):
    sym = SymbolicBoundedIntTuple([(0, 255)], "sym")
    assert sym._smt_for_python_eq(other) is None


@pytest.mark.parametrize("typ", [List[int], Tuple[int, ...]])
def test_symbolic_sequences_with_equal_items_are_equal(space, typ):
    first = proxy_for_type(typ, "first")
    second = proxy_for_type(typ, "second")
    with ResumedTracing():
        space.add(len(first) == 1)
        space.add(len(second) == 1)
        space.add(first[0] == 5)
        space.add(second[0] == 5)
        assert not space.is_possible(smt_not(first == second))


def test_seq_string_deep_realize():
    with standalone_statespace as space:
        with NoTracing():
            tupl = SymbolicArrayBasedUniformTuple("s", List[str])
        space.add(len(tupl) == 2)
        with NoTracing():
            realized = deep_realize(tupl)
    assert list(map(type, realized)) == [str, str]


@pytest.mark.demo
def test_tuple___add___method():
    def f(a: Tuple[int, ...]):
        """
        Can we get this function to return (1, 2, 3, 4)?

        post: _ != (1, 2, 3, 4)
        """
        return (1,) + a + (4,)

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_tuple___getitem___method() -> None:
    def f(t: Tuple[int, ...], idx: int) -> int:
        """
        Can we find 42 in the given tuple at the given index?

        pre: idx >= 0 and idx < len(t)
        post: _ != 42
        """
        return t[idx]

    check_states(f, POST_FAIL)


@pytest.mark.parametrize(
    "start, stop, step",
    [
        (-5, 2, None),
        (-3, 3, None),
        (-10, 1, None),
        (None, None, -1),
        (None, 2, -1),
        (4, None, -1),
        (4, 1, -1),
        (1, 4, -1),
        (-1, -5, -1),
        (-5, -1, -1),
        (None, None, None),
        (None, 0, None),
        (0, None, None),
        (5, 2, None),
        (2, 5, -1),
        (None, 0, -1),
        (3, 0, -1),
        (5, 1, -2),
    ],
)
def test_symbolic_bounded_int_tuple_slice_cases(
    space, start: Optional[int], stop: Optional[int], step: Optional[int]
) -> None:
    concrete = (10, 11, 12, 13, 14, 15)
    t = SymbolicBoundedIntTuple([(0, 100)], "t")
    with ResumedTracing():
        space.add(len(t) == 6)
        sliced_symbolic = t[start:stop:step]
        for idx, val in enumerate(concrete):
            space.add(t[idx] == val)
        sliced = [realize(v) for v in sliced_symbolic]
    expected = list(concrete[start:stop:step])
    assert sliced == expected


def test_symbolic_bounded_int_tuple_empty_prefix_keeps_length_symbolic(space) -> None:
    t = SymbolicBoundedIntTuple([(0, 100)], "t")
    with ResumedTracing():
        assert t[0:0] == []
        assert space.is_possible(len(t) == 0)
        assert space.is_possible(len(t) == 5)


def test_symbolic_bounded_int_tuple_index_error_after_longer_comparison(space):
    t = SymbolicBoundedIntTuple([(0, 100)], "t")
    with ResumedTracing():
        space.add(len(t) == 2)
        t[1]
        t == (1, 2, 3, 4)
        t[0]
        with pytest.raises(IndexError):
            t[2]


@pytest.mark.demo
def test_tuple___len___method():
    def f(a: Tuple[int, ...]):
        """
        Can we find a tuple of length 8?

        post: _ != 8
        """
        return len(a)

    check_states(f, POST_FAIL)


def test_tuple___repr__symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = (x, x)
        assert repr(container) == "(4, 4)"


def test_tuple___repr__symbolic_in_concrete_namedtuple(space) -> None:
    NamedTupleClass = collections.namedtuple("NamedTupleClass", ["target"])
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        container = NamedTupleClass(target=x)
        assert repr(container) == "NamedTupleClass(target=4)"


def test_tuple_concatenation_never_equals_list(space) -> None:
    t = proxy_for_type(Tuple[int, ...], "t")
    with ResumedTracing():
        assert not ((t + (7,)) == [1, 7])


def test_tuple_step_slice(space) -> None:
    t = proxy_for_type(Tuple[int, ...], "t")
    with ResumedTracing():
        space.add(len(t) == 2)
        assert not space.is_possible(len(t[::2]) != 1)


def test_tuple_range_intersection_fail() -> None:
    def f(a: Tuple[int, int], b: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """
        pre: a[0] < a[1] and b[0] < b[1]
        post: _[0] <= _[1]
        """
        return (max(a[0], b[0]), min(a[1], b[1]))

    check_states(f, POST_FAIL)


def test_tuple_range_intersection_ok() -> None:
    def f(a: Tuple[int, int], b: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        """
        pre: a[0] < a[1] and b[0] < b[1]
        post: _ is None or _[0] <= _[1]
        """
        if a[1] > b[0] and a[0] < b[1]:  # (if the ranges overlap)
            return (max(a[0], b[0]), min(a[1], b[1]))
        else:
            return None

    check_states(f, CONFIRMED)


def test_tuple_with_uniform_values_fail(space) -> None:
    t = proxy_for_type(Tuple[int, ...], "t")
    with ResumedTracing():
        space.add(len(t) == 0)
        with pytest.raises(ZeroDivisionError):
            sum(t) / len(t)


def test_tuple_with_uniform_values_ok() -> None:
    def f(a: Tuple[int, ...]) -> Tuple[int, ...]:
        """
        pre: len(a) < 4
        post: 0 not in _
        """
        return tuple(x for x in a if x)

    check_states(f, CONFIRMED)


def test_tuple_runtime_type() -> None:
    def f(t: Tuple) -> Tuple:
        """post: t != (1, 2)"""
        return t

    check_states(f, POST_FAIL)


def test_empty_tuple(space) -> None:
    t = proxy_for_type(Tuple[()], "t")
    with ResumedTracing():
        assert type(t) is tuple
        assert t == ()


def test_tuple_isinstance_check(space: StateSpace) -> None:
    uniform_tuple = proxy_for_type(Tuple[List[int], ...], "uniform_tuple")
    basic_tuple = proxy_for_type(Tuple[int, int], "basic_tuple")
    with ResumedTracing():
        assert isinstance(uniform_tuple, tuple)
        assert isinstance(basic_tuple, tuple)


def test_range___len___method() -> None:
    for a_val in (5, 0, -3):
        with standalone_statespace as space:
            sym_a = proxy_for_type(int, "a")
            with ResumedTracing():
                space.add(sym_a == a_val)
                r = range(sym_a)
                ln = len(r)
                post = (ln == sym_a) or (sym_a < 0)
            assert realize(post) is True


def test_symbolic_range_bool_is_real_bool(space):
    empty = proxy_for_type(int, "empty")
    negative = proxy_for_type(int, "negative")
    full = proxy_for_type(int, "full")
    with ResumedTracing():
        space.add(empty == 0)
        space.add(negative == -2)
        space.add(full == 3)
        assert type(bool(range(empty))) is bool
        assert type(range(full).__bool__()) is bool
        assert bool(range(empty)) is False
        assert bool(range(negative)) is False
        assert bool(range(full)) is True
        assert (not range(empty)) is True
        assert (not range(negative)) is True
        assert (not range(full)) is False
        taken = []
        if range(empty):
            taken.append("empty")
        if range(negative):
            taken.append("negative")
        if range(full):
            taken.append("full")
        assert taken == ["full"]


class _Indexed:
    def __init__(self, value):
        self.value = value

    def __index__(self):
        return self.value


class _BadIndex:
    def __index__(self):
        return 1.5


class _NoIndex:
    pass


def test_range_accepts_symbolic_bool(space):
    n = proxy_for_type(int, "n")
    m = proxy_for_type(int, "m")
    with ResumedTracing():
        space.add(n == 8)
        assert deep_realize(list(range(n > 5))) == [0]
        assert deep_realize(list(range(n > 5, 4))) == [1, 2, 3]
        assert deep_realize(list(range(0, 4, n > 0))) == [0, 1, 2, 3]
        space.add(m == 1)
        assert deep_realize(list(range(m > 5))) == []
        with pytest.raises(ValueError):
            range(0, 3, m > 5)


def test_range_accepts___index__(space):
    n = proxy_for_type(int, "n")
    with ResumedTracing():
        space.add(n >= 0)
        space.add(n < 4)
        rng = range(_Indexed(n))
        assert space.is_possible(n == 0)
        assert space.is_possible(n == 3)
        space.add(n == 2)
        assert deep_realize(list(rng)) == [0, 1]
        assert deep_realize(list(range(_Indexed(4)))) == [0, 1, 2, 3]
        assert deep_realize(list(range(_Indexed(n)))) == [0, 1]
        assert deep_realize(list(range(_Indexed(n), _Indexed(5), _Indexed(1)))) == [
            2,
            3,
            4,
        ]
        assert deep_realize(list(range(1, 6, _Indexed(n)))) == [1, 3, 5]
        assert list(range(_Indexed(True))) == [0]


def test_range_rejects_invalid_arguments(space):
    n = proxy_for_type(int, "n")
    with ResumedTracing():
        space.add(n == 3)
        for bad in (1.5, "3", _NoIndex(), _BadIndex()):
            with pytest.raises(TypeError):
                range(bad)
        with pytest.raises(TypeError):
            range(0, _BadIndex())
        with pytest.raises(TypeError):
            range(0, 5, "x")
        assert deep_realize(list(range(_Indexed(n > 1)))) == [0]
        with pytest.raises(ValueError):
            range(0, 5, 0)
        assert list(range(True)) == [0]
        assert list(range(False)) == []


@pytest.mark.demo
def test_range___reversed___method() -> None:
    def f(start: int, stop: int, step: int) -> List[int]:
        """
        Does some reversed range equal [12, 8]?

        pre: step != 0
        post: _ != [12, 8]
        """
        return list(reversed(range(start, stop, step)))

    check_states(f, POST_FAIL)


def test_range_slicing(space) -> None:
    assert list(range(3, 40, 2)[5::-1]) == [13, 11, 9, 7, 5, 3]
    # Repeat this with a symbolic range:
    rng = proxy_for_type(range, "rng")
    newstart = proxy_for_type(int, "newstart")
    with ResumedTracing():
        space.add(rng.start == 3)  # type: ignore
        space.add(rng.stop == 40)  # type: ignore
        space.add(rng.step == 2)  # type: ignore
        space.add(newstart == 5)  # type: ignore
        assert list(rng[newstart::-1]) == [13, 11, 9, 7, 5, 3]


def test_range_realization(space) -> None:
    rng = proxy_for_type(range, "rng")
    assert isinstance(rng, SymbolicRange)
    with ResumedTracing():
        assert isinstance(rng, range)
    realized_range = realize(rng)
    assert isinstance(realized_range, range)
    with ResumedTracing():
        assert realized_range == rng
        assert hash(realized_range) == hash(rng)


def test_concrete_range_getitem_symbolic_index(space):
    rng = range(3, 103, 2)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i >= 0)
        space.add(i < 50)
        x = rng[i]
        assert space.is_possible(x == 3)
        assert space.is_possible(x == 101)
        assert not space.is_possible(x == 4)
        assert not space.is_possible(x == 103)


def test_concrete_range_getitem_symbolic_negative_index(space):
    rng = range(3, 103, 2)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i == -1)
        x = rng[i]
        assert space.is_possible(x == 101)
        assert not space.is_possible(x != 101)


def test_concrete_range_getitem_symbolic_index_out_of_bounds(space):
    rng = range(50)
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i >= 50)
        with pytest.raises(IndexError):
            rng[i]


def test_concrete_range_contains_symbolic_value(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        result = rng.__contains__(x)
        space.add(result)
        assert space.is_possible(x == 7)
        assert space.is_possible(x == 97)
        assert not space.is_possible(x == 8)
        assert not space.is_possible(x == 1)
        assert not space.is_possible(x == 100)


def test_concrete_range_contains_op_symbolic_value(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    y = proxy_for_type(int, "y")
    with ResumedTracing():
        space.add(x == 7)
        space.add(y == 8)
        assert x in rng
        assert y not in rng


def test_concrete_range_count_symbolic_value(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        ct = rng.count(x)
        assert space.is_possible((ct == 1) & (x == 7))
        assert not space.is_possible((ct == 1) & (x == 8))
        assert space.is_possible((ct == 0) & (x == 8))


def test_concrete_range_index_symbolic_value(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 10)
        idx = rng.index(x)
        assert space.is_possible(idx == 2)
        assert not space.is_possible(idx != 2)


def test_concrete_range_index_symbolic_value_not_found(space):
    rng = range(4, 100, 3)
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 9)
        with pytest.raises(ValueError):
            rng.index(x)


def test_symbolic_range_getitem_stays_symbolic(space):
    rng = proxy_for_type(range, "rng")
    with ResumedTracing():
        space.add(rng.start == 3)
        space.add(rng.stop == 40)
        space.add(rng.step == 2)
        x = rng[4]
        assert space.is_possible(x == 11)
        assert not space.is_possible(x != 11)


@pytest.mark.demo
def test_list___contains___method() -> None:
    def f(a: int, b: List[int]) -> bool:
        """
        Is full containment checking equivalent to checking the first 3 elements?

        post: _ == (a in b[:3])
        """
        return a in b

    check_states(f, POST_FAIL)


def test_list___contains___ok(space: StateSpace) -> None:
    a = proxy_for_type(int, "a")
    b = proxy_for_type(List[int], "b")
    with ResumedTracing():
        space.add(len(b) == 1)
        inn = a in b
        same = a == b[0]
        equiv = inn == same
    assert isinstance(equiv, CrossHairValue)
    assert realize(equiv) is True


@pytest.mark.demo
def test_list___add___method() -> None:
    def f(a: List[int]) -> List[int]:
        """
        Does doubling the list always make it longer?

        post: len(_) > len(a)
        """
        return a + a

    check_states(f, POST_FAIL)


def test_list___repr___symbolic_in_concrete(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 4)  # type: ignore
        continer = [x]
        assert f"{continer=}" == "continer=[4]"


def test_list_doubling_ok(space) -> None:
    a = proxy_for_type(List[int], "a")
    with ResumedTracing():
        doubled = a + a
        assert not space.is_possible((len(doubled) <= len(a)) & (len(a) > 0))


def test_list_multiply_ok(space: StateSpace) -> None:
    a = proxy_for_type(List[int], "a")
    with ResumedTracing():
        r = a * 3 + 2 * a
        ok = len(r) == len(a) * 5
    assert isinstance(ok, CrossHairValue)
    assert realize(ok) is True


@pytest.mark.xfail(
    raises=RecursionError, strict=True, reason="seq * n nests n concatenations"
)
@pytest.mark.parametrize("typ", [List[int], Tuple[int, ...]])
def test_sequence_repeated_many_times(space, typ):
    seq = proxy_for_type(typ, "seq")
    with ResumedTracing():
        space.add(len(seq) == 2)
        repeated = seq * 5001
        assert len(repeated) == 10002
        assert space.is_possible(repeated[-1] == 7)
        assert not space.is_possible(repeated[-1] != seq[1])


def test_list_average() -> None:
    def average(numbers: List[float]) -> float:
        """
        pre: len(numbers) > 0
        post: min(numbers) <= _ <= max(numbers)
        """
        return sum(numbers) / len(numbers)

    check_states(average, CANNOT_CONFIRM)


def test_list_mixed_symbolic_and_literal_concat_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i >= 0)
        space.add(len(ls) == 2)
        space.add(i == 1)
        out = ls[:i] + [42] + ls[i:]
        ok = len(out) == len(ls) + 1
    assert isinstance(ok, CrossHairValue)
    assert realize(ok) is True


def test_list_can_realize_nonzero_length_without_exhausting_other_paths() -> None:
    def f(x: int, ls: List[int]) -> list[int]:
        """
        post: len(_) < 5
        """
        lslen = len(ls)
        with NoTracing():
            realize(lslen)

        haystack = list(range(1000))
        y = bisect_left(haystack, x)
        return ls

    check_states(f, POST_FAIL)


def test_list_range_fail(space) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 3)
        n = [ls[i] + 1 for i in range(len(ls))]
        assert not space.is_possible(len(n) > len(ls))


def test_list_range_ok() -> None:
    def f(ls: List[int]) -> List[int]:
        """
        pre: ls and len(ls) < 10  # (max is to cap runtime)
        post: _[0] == ls[0] + 1
        """
        n: List[int] = []
        for i in range(len(ls)):
            n.append(ls[i] + 1)
        return n

    check_states(f, CONFIRMED)


def test_list_equality() -> None:
    def f(ls: List[int]) -> List[int]:
        """
        pre: len(ls) > 0
        post: _ != ls
        """
        # extra check for positive equality:
        assert ls == [x for x in ls], "list does not equal itself"
        nl = ls[:]
        nl[0] = 42
        return nl

    check_states(f, POST_FAIL)


def test_list_equality_mismatched_element_sorts(space) -> None:
    a = proxy_for_type(List[int], "a")
    b = proxy_for_type(List[float], "b")
    with ResumedTracing():
        for op in (lambda a, b: a == b, lambda a, b: a != b, lambda a, b: a < b):
            op(a, b)  # must not raise


def test_list_extend_literal_unknown() -> None:
    def f(ls: List[int]) -> List[int]:
        """
        post: _[:2] == [1, 2]
        """
        r = [1, 2, 3]
        r.extend(ls)
        return r

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.demo
def test_list___getitem___method() -> None:
    def f(ls: List[int], idx: int) -> int:
        """
        Can we find 42 in the given list at the given index?

        pre: idx >= 0 and idx < len(ls)
        post: _ != 42
        """
        return ls[idx]

    check_states(f, POST_FAIL)


def test_list____getitem___error(space) -> None:
    ls = proxy_for_type(List[int], "ls")
    idx = proxy_for_type(int, "idx")
    with ResumedTracing():
        space.add(len(ls) == 3)
        space.add(idx == 5)
        with pytest.raises(IndexError):
            ls[idx]


def test_list____getitem___type_error(space) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing(), pytest.raises(TypeError):
        ls[0.0:]  # type: ignore


def test_list____getitem___ok() -> None:
    def f(ls: List[int]) -> bool:
        """
        pre: len(ls) <= 3
        post: _ == (7 in ls)
        """
        try:
            return ls[ls.index(7)] == 7
            return True
        except ValueError:
            return False

    check_states(f, CONFIRMED)


def test_list_nested_lists_fail() -> None:
    def f(ls: List[List[int]]) -> int:
        """
        post: _ > 0
        """
        total = 0
        for i in ls:
            total += len(i)
        return total

    check_states(f, POST_FAIL)


def test_list_nested_lists_ok() -> None:
    def f(ls: List[List[int]]) -> int:
        """
        pre: len(ls) < 4
        post: _ >= 0
        """
        total = 0
        for i in ls:
            total += len(i)
        return total

    check_states(f, CONFIRMED)


def test_list_iterable(space: StateSpace) -> None:
    a = proxy_for_type(List[int], "a")
    with ResumedTracing():
        space.add(len(a) >= 1)
        x = next(iter(a))
        member_ok = a.__contains__(x)
    assert isinstance(member_ok, CrossHairValue)
    assert realize(member_ok)


def test_list_slice_outside_range_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(len(ls) == 2)
        space.add(ls[0] == 1)
        space.add(ls[1] == 2)
        space.add(i == 5)
        out = ls[:i]
        len_ok = len(out) == 2
        el0_ok = out[0] == ls[0]
        el1_ok = out[1] == ls[1]
    assert isinstance(len_ok, CrossHairValue)
    assert realize(len_ok)
    assert isinstance(el0_ok, CrossHairValue)
    assert realize(el0_ok)
    assert isinstance(el1_ok, CrossHairValue)
    assert realize(el1_ok)


def test_list_slice_amount(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 3)
        space.add(ls[0] == 10)
        space.add(ls[1] == 11)
        space.add(ls[2] == 12)
        frag = ls[2:3]
        frag_len_ok = len(frag) == 1
    assert isinstance(frag_len_ok, CrossHairValue)
    assert realize(frag_len_ok)


def test_list____setitem___ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 4)
        space.add(ls[0] == 0)
        space.add(ls[1] == 1)
        space.add(ls[2] == 2)
        space.add(ls[3] == 3)
        ls[1:-1] = [42, 43]
        assert not space.is_possible(len(ls) != 4)
        assert not space.is_possible(ls[1] != 42)
        assert not space.is_possible(ls[2] != 43)


def test_list___setitem___out_of_bounds() -> None:
    def f(ls: List[int], i: int) -> None:
        """
        pre: i != -1
        post: ls == __old__.ls[:i] + __old__.ls[i+1:]
        """
        ls[i : i + 1] = []

    check_states(f, CANNOT_CONFIRM)


def test_list_insert_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 4)
        ls.insert(-2, 42)
        assert not space.is_possible(len(ls) != 5)
        assert not space.is_possible(ls[2] != 42)


def test_list_insert_with_conversions(space: StateSpace) -> None:
    ls = proxy_for_type(List[Set[int]], "ls")
    a = proxy_for_type(bool, "a")
    b = proxy_for_type(int, "b")
    with ResumedTracing():
        space.add(len(ls) == 1)
        space.add(len(ls[0]) == 1)
        space.add(ls[0].__contains__(0))
        space.add(a)
        space.add(b == 10)
        ls.insert(a, b)  # type: ignore
        assert not space.is_possible(len(ls) != 2)


def test_list_pop_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 2)
        space.add(ls[0] == 4)
        space.add(ls[1] == 5)
        ls.pop()
        assert not space.is_possible(len(ls) != 1)
        assert not space.is_possible(ls[0] != 4)


def test_list_count_ok() -> None:
    def f(ls: List[Dict[int, Dict[int, int]]]) -> int:
        """
        pre: ls == [{1: {2: 3}}]
        post: _ == 1
        """
        return ls.count({1: {2: 3}})

    check_states(f, CONFIRMED)


@pytest.mark.smoke
def test_list___setitem___ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 4)
        ls[3] = 42
        assert not space.is_possible(ls[3] != 42)


@pytest.mark.demo
def test_list___delitem___method() -> None:
    def f(ls: List[int]) -> None:
        """
        Can we trim the tail two elements and have three left over?

        post[ls]: len(ls) != 3
        """
        del ls[-2:]

    check_states(f, POST_FAIL)


def test_list___delitem___ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 5)
        del ls[2]
        assert not space.is_possible(len(ls) != 4)


def test_list___delitem___type_error(space) -> None:
    ls = proxy_for_type(List[float], "ls")
    with ResumedTracing():
        space.add(len(ls) == 0)
        with pytest.raises(TypeError):
            del ls[1.0]  # type: ignore


def test_list___delitem___out_of_bounds(space) -> None:
    ls = proxy_for_type(List[float], "ls")
    with ResumedTracing():
        space.add(len(ls) == 1)
        with pytest.raises(IndexError):
            del ls[1]


def test_list_sort_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 3)
        space.add(ls[0] == 3)
        space.add(ls[1] == 1)
        space.add(ls[2] == 2)
        ls.sort()
        assert not space.is_possible(ls[0] != min(ls))


def test_list_reverse_ok(space: StateSpace) -> None:
    ls = proxy_for_type(List[int], "ls")
    with ResumedTracing():
        space.add(len(ls) == 2)
        ls.append(42)
        ls.reverse()
        assert not space.is_possible(ls[0] != 42)


def test_list_comparison_type_error(space) -> None:
    a = proxy_for_type(List[Set], "a")
    b = proxy_for_type(str, "b")
    with ResumedTracing(), pytest.raises(TypeError):
        a <= b  # type: ignore


@pytest.mark.parametrize("left,right", _LEXICOGRAPHIC_CASES)
def test_list_lexicographic_comparison(space, left, right):
    a = proxy_for_type(List[int], "a")
    b = proxy_for_type(List[int], "b")
    with ResumedTracing():
        _constrain_seq(space, a, left)
        _constrain_seq(space, b, right)
        results = (a < b, a <= b, a > b, a >= b)
    assert tuple(realize(r) for r in results) == (
        left < right,
        left <= right,
        left > right,
        left >= right,
    )


@pytest.mark.parametrize("left,right", _LEXICOGRAPHIC_CASES)
def test_tuple_lexicographic_comparison(space, left, right):
    a = proxy_for_type(Tuple[int, ...], "a")
    b = proxy_for_type(Tuple[int, ...], "b")
    with ResumedTracing():
        _constrain_seq(space, a, left)
        _constrain_seq(space, b, right)
        results = (a < b, a <= b, a > b, a >= b)
    assert tuple(realize(r) for r in results) == (
        left < right,
        left <= right,
        left > right,
        left >= right,
    )


def test_tuple_comparison_type_error(space):
    a = proxy_for_type(Tuple[int, ...], "a")
    b = proxy_for_type(List[int], "b")
    with ResumedTracing():
        with pytest.raises(TypeError):
            a < b  # type: ignore


def test_list_shallow_realization():
    with standalone_statespace as space:
        nums = proxy_for_type(List[int], "nums")
        numslen = len(nums)
        space.add(numslen == 1)
        with NoTracing():
            realized = realize(nums)
            assert type(realized) is list
            assert len(realized) == 1
            assert type(realized[0]) is SymbolicInt


def test_list_concrete_with_symbolic_slice(space):
    idx = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(1 <= idx)
        space.add(idx <= 3)
        prefix = [0, 1, 2, 3][:idx]
        prefixlen = len(prefix)
    assert isinstance(prefix, CrossHairValue)
    assert isinstance(prefixlen, CrossHairValue)
    with ResumedTracing():
        assert space.is_possible(prefixlen == 1)
        assert space.is_possible(prefixlen == 3)


def test_list_copy(space):
    lst = proxy_for_type(List[int], "lst")
    with ResumedTracing():
        # Mostly just ensure the various ways of copying don't explode
        assert lst[:] is not lst
        assert lst.copy() is not lst
        assert copy.deepcopy(lst) is not lst
        assert copy.copy(lst) is not lst


@pytest.mark.parametrize("typ", [List[int], array])
@pytest.mark.parametrize(
    "multiply",
    [lambda seq: seq * 1, lambda seq: 1 * seq, lambda seq: seq * True],
    ids=["mul", "rmul", "mul_true"],
)
def test_mutable_sequence_times_one_is_a_copy(space, multiply, typ):
    seq = proxy_for_type(typ, "seq")
    with ResumedTracing():
        space.add(len(seq) == 1)
        product = multiply(seq)
        product.append(1)
        assert len(seq) == 1
        seq.pop()
        assert len(product) == 2


def test_tuple_times_one_is_the_original(space):
    tup = proxy_for_type(Tuple[int, ...], "tup")
    with ResumedTracing():
        assert tup * 1 is tup
        assert 1 * tup is tup
        assert tup * True is tup


def test_list_copy_compare_without_forking(space):
    lst = proxy_for_type(List[int], "lst")
    with ResumedTracing():
        lst2 = copy.deepcopy(lst)
        nodes_before = len(space.choices_made)
        are_same = lst == lst2
        assert len(space.choices_made) == nodes_before
        assert not space.is_possible(smt_not(are_same))


def test_list_subscript_out_of_range_message():
    def f(items: List[int]) -> str:
        """post: _ != 'list index out of range'"""
        try:
            items[5]
        except IndexError as exc:
            return str(exc)
        return ""

    check_states(f, POST_FAIL)


@pytest.mark.parametrize(
    "typ", [List[int], Tuple[int, ...], Deque[int], bytearray, array]
)
@pytest.mark.parametrize("size", [0, 1])
@pytest.mark.parametrize(
    "access",
    [
        lambda seq: seq[5],
        lambda seq: seq[-5],
        lambda seq: (seq + seq)[5],
        lambda seq: seq.pop(5),
        lambda seq: [seq.pop(), seq.pop()],
        lambda seq: [seq.popleft(), seq.popleft()],
    ],
    ids=["subscript", "negative", "concat", "pop_index", "pop", "popleft"],
)
def test_out_of_range_message_matches_concrete(typ, size, access, space):
    symbolic = proxy_for_type(typ, "symbolic")
    with ResumedTracing():
        space.add(len(symbolic) == size)
    concrete = deep_realize(symbolic)
    with pytest.raises(Exception) as expected:
        access(concrete)
    if not isinstance(expected.value, IndexError):
        pytest.skip("operation is not supported by this type")
    with ResumedTracing():
        try:
            access(symbolic)
            message = None
        except IndexError as exc:
            message = str(exc)
    assert message == str(expected.value)


def test_bytearray_of_symbolic_list_out_of_range_message(space):
    items = proxy_for_type(List[int], "items")
    with ResumedTracing():
        space.add(len(items) == 0)
        with pytest.raises(IndexError, match="^bytearray index out of range$"):
            bytearray(items)[5]


def test_list_pop_returns_and_removes_item(space):
    items = proxy_for_type(List[int], "items")
    with ResumedTracing():
        space.add(len(items) == 3)
        first, last = items[0], items[2]
        assert not space.is_possible(items.pop() != last)
        assert not space.is_possible(items.pop(0) != first)
        assert not space.is_possible(len(items) != 1)


def test_list_index_on_concrete(space) -> None:
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(i == 5)
        with pytest.raises(ValueError):
            [0, 1, 2].index(i)


def test_list_index_on_concrete_with_start(space) -> None:
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 3)
        assert [1, 2, 3].index(x, 1) == 2


def test_list_index_keeps_bounds_symbolic(space) -> None:
    ls = proxy_for_type(List[int], "ls")
    start = proxy_for_type(int, "start")
    with ResumedTracing():
        space.add(len(ls) == 3)
        space.add(ls[2] == 7)
        space.add(start >= 0)
        space.add(start < 2)
        assert ls.index(7, start, 3) <= 2
        assert space.is_possible(start == 0)
        assert space.is_possible(start == 1)


@pytest.mark.parametrize("items", ["abc", b"abc"])
@pytest.mark.parametrize("mutate", ["extend", "iadd", "slice", "slice_all"])
def test_ShellMutableSequence_stores_items_of_str_and_bytes(items, mutate) -> None:
    shell = ShellMutableSequence(["x", "y"])
    if mutate == "extend":
        shell.extend(items)
        expected = ["x", "y", *items]
    elif mutate == "iadd":
        shell += items
        expected = ["x", "y", *items]
    elif mutate == "slice":
        shell[1:1] = items
        expected = ["x", *items, "y"]
    else:
        shell[:] = items
        expected = [*items]
    assert list(shell[1:]) == expected[1:]
    assert items[:2] not in shell


def test_list_extend_with_symbolic_str_stores_items(space) -> None:
    string = proxy_for_type(str, "string")
    shell = ShellMutableSequence(["x"])
    with ResumedTracing():
        space.add(string == "ab")
        shell.extend(string)
        assert deep_realize(shell[1:]) == ["a", "b"]
        assert "ab" not in shell


def test_list_extend_with_str_then_slice() -> None:
    def f(xs: List[str]) -> List[str]:
        """
        pre: not xs
        post: _ != ["c"]
        """
        xs.extend("abc")
        return xs[2:]

    check_states(f, POST_FAIL)


def _outcome(operation, *args):
    try:
        return operation(*args)
    except Exception as exc:
        return (type(exc), str(exc))


_LIST_MUTATIONS = {
    "nothing": lambda xs: None,
    "append": lambda xs: xs.append(9),
    "extend": lambda xs: xs.extend([8, 9]),
    "extend-empty": lambda xs: xs.extend([]),
    "insert-front": lambda xs: xs.insert(0, 9),
    "pop": lambda xs: xs.pop(),
    "pop-front": lambda xs: xs.pop(0),
    "remove": lambda xs: xs.remove(1),
    "delitem-slice": lambda xs: xs.__delitem__(slice(0, 2)),
    "delitem-step": lambda xs: xs.__delitem__(slice(None, None, 2)),
    "setitem": lambda xs: xs.__setitem__(1, 9),
    "setitem-slice": lambda xs: xs.__setitem__(slice(0, 1), [7, 8, 9]),
    "setitem-step": lambda xs: xs.__setitem__(slice(None, None, 2), [8, 9]),
    "clear": lambda xs: xs.clear(),
    "reverse": lambda xs: xs.reverse(),
    "sort": lambda xs: xs.sort(reverse=True),
    "iadd": lambda xs: xs.__iadd__([9]),
    "imul-0": lambda xs: xs.__imul__(0),
    "imul-1": lambda xs: xs.__imul__(1),
    "imul-2": lambda xs: xs.__imul__(2),
}


def _symbolic_list_of(space, contents):
    xs = proxy_for_type(List[int], "xs")
    with ResumedTracing():
        space.add(len(xs) == len(contents))
        for index, item in enumerate(contents):
            space.add(xs[index] == item)
    return xs


@pytest.mark.parametrize(
    "make_list",
    [lambda space, contents: ShellMutableSequence(contents), _symbolic_list_of],
    ids=["concrete", "symbolic"],
)
@pytest.mark.parametrize("make_iterator", [iter, reversed], ids=["iter", "reversed"])
@pytest.mark.parametrize(
    "contents, num_consumed",
    [([], 0), ([], 1), ([1, 2, 3], 0), ([1, 2, 3], 1), ([1, 2, 3], 3), ([1, 2, 3], 4)],
    ids=["empty", "empty-exhausted", "unstarted", "started", "consumed", "exhausted"],
)
@pytest.mark.parametrize("mutate", _LIST_MUTATIONS.values(), ids=_LIST_MUTATIONS)
def test_list_mutation_during_iteration(
    space, mutate, contents, num_consumed, make_iterator, make_list
):
    def consume_and_mutate(xs):
        iterator = make_iterator(xs)
        consumed = [next(iterator, None) for _ in range(num_consumed)]
        _outcome(mutate, xs)
        return (consumed, _outcome(list, iterator), list(xs))

    expected = consume_and_mutate(list(contents))
    xs = make_list(space, contents[:])
    with ResumedTracing():
        actual = deep_realize(consume_and_mutate(xs))
    assert actual == expected


def test_list_remove_during_iteration_skips_items():
    def f(xs: List[int]) -> int:
        """
        pre: len(xs) == 4
        post: _ == 2
        """
        for x in xs:
            xs.remove(x)
        return len(xs)

    check_states(f, CONFIRMED)


def test_list_append_during_iteration_visits_new_items():
    def f(xs: List[int]) -> int:
        """
        pre: 0 < len(xs) < 3
        post: _ == 4
        """
        visited = 0
        for x in xs:
            visited += 1
            if len(xs) < 4:
                xs.append(x)
        return visited

    check_states(f, CONFIRMED)
