import copy
import re
import sys
from collections import Counter, defaultdict, deque, namedtuple
from copy import deepcopy
from inspect import Parameter, Signature
from typing import Callable, Counter, DefaultDict, Deque, Dict, List, NamedTuple, Tuple
from unittest.mock import ANY

import pytest

from crosshair.core import (
    analyze_function,
    deep_realize,
    get_constructor_signature,
    proxy_for_type,
    realize,
    run_checkables,
    standalone_statespace,
)
from crosshair.libimpl.collectionslib import ListBasedDeque, PureDefaultDict
from crosshair.statespace import CANNOT_CONFIRM, CONFIRMED, POST_FAIL, MessageType
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import CrossHairValue


@pytest.fixture
def test_list():
    return ListBasedDeque([1, 2, 3, 4, 5])


def test_counter_symbolic_deep(space):
    d = proxy_for_type(Counter[int], "d")
    with ResumedTracing():
        deep_realize(d)
        deepcopy(d)


def test_counter_deep(space):
    d = Counter()
    with ResumedTracing():
        deep_realize(d)
        deepcopy(d)


def test_deque_appendleft(test_list) -> None:
    test_list.appendleft(0)
    assert test_list.popleft() == 0


def test_deque_appendleft_with_full_deque() -> None:
    temp_list = ListBasedDeque([1, 2, 3, 4, 5], maxlen=5)
    temp_list.appendleft(42)
    assert len(temp_list) == 5
    assert temp_list.popleft() == 42 and temp_list.pop() == 4


def test_deque_append(test_list) -> None:
    test_list.append(0)
    assert test_list.pop() == 0


def test_deque_append_with_full_deque() -> None:
    temp_list = ListBasedDeque([1, 2, 3, 4, 5], maxlen=5)
    temp_list.append(42)
    assert len(temp_list) == 5
    assert temp_list.pop() == 42 and temp_list.popleft() == 2


def test_deque_clear(test_list) -> None:
    test_list.clear()
    assert len(test_list) == 0


def test_deque_count(test_list) -> None:
    test_list.append(1)
    count = test_list.count(1)
    assert count == 2


def test_deque_index(test_list) -> None:
    i = test_list.index(5)
    assert i == 4


def test_deque_index_with_start_index(test_list) -> None:
    i = test_list.index(5, 1)
    assert i == 4


def test_deque_index_with_start_index_throws_correct_exception(test_list) -> None:
    with pytest.raises(ValueError) as context:
        test_list.index(1, 2)

    if sys.version_info >= (3, 14):
        assert context.match(re.escape("deque.index(x): x not in deque"))
    else:
        assert context.match("1 is not in deque")


def test_deque_index_with_start_and_end_index(test_list) -> None:
    i = test_list.index(2, 0, 3)
    assert i == 1


def test_deque_index_with_start_and_end_index_throws_correct_exception(
    test_list,
) -> None:
    with pytest.raises(ValueError) as context:
        test_list.index(6, 0, 1)

    if sys.version_info >= (3, 14):
        assert context.match(re.escape("deque.index(x): x not in deque"))
    else:
        assert context.match("6 is not in deque")


def test_deque_insert(test_list) -> None:
    test_list.insert(index=1, item=42)
    assert test_list.index(42) == 1


def test_deque_pop(test_list) -> None:
    assert test_list.pop() == 5


def test_deque_popleft(test_list) -> None:
    assert test_list.popleft() == 1


def test_deque_remove(test_list) -> None:
    original_length = len(test_list)
    test_list.remove(1)
    assert len(test_list) == original_length - 1


def test_deque_reverse(test_list) -> None:
    test_list.reverse()
    assert test_list.popleft() == 5


def test_deque_rotate(test_list) -> None:
    test_list.rotate(n=1)
    assert test_list.popleft() == 5


def test_deque_rotate_left(test_list) -> None:
    test_list.rotate(n=-1)
    assert test_list.popleft() == 2


def test_deque_maxlen() -> None:
    ls = ListBasedDeque([1, 2, 3], 5)
    assert ls.maxlen == 5


def test_deque_len_ok(space) -> None:
    ls = proxy_for_type(Deque[int], "ls")
    with ResumedTracing():
        old_len = len(ls)
        ls.append(42)
        assert not space.is_possible(len(ls) != old_len + 1)


@pytest.mark.demo
def test_deque___len___method() -> None:
    def f(ls: Deque[int]) -> int:
        """
        Can the length of a deque equal the value of its last element?

        pre: len(ls) >= 2
        post: _ != ls[-1]
        """
        return len(ls)

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_deque_extendleft_method() -> None:
    def f(ls: Deque[int]) -> None:
        """
        Can any deque be extended by itself and form this palindrome?

        post[ls]: ls != deque([1, 2, 3, 3, 2, 1])
        """
        ls.extendleft(ls)

    check_states(f, POST_FAIL)


def test_deque_add_symbolic_to_concrete():
    with standalone_statespace as space:
        d = ListBasedDeque([1, 2]) + deque([3, 4])
        assert list(d) == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "right_type,right_value",
    [(List[int], [1, 2]), (Tuple[int, ...], (1, 2)), (str, "ab")],
    ids=["list", "tuple", "str"],
)
def test_deque_inplace_add_symbolic_to_concrete(space, right_type, right_value):
    d = deque([0])
    alias = d
    right = proxy_for_type(right_type, "right")
    with ResumedTracing():
        space.add(right == right_value)
        d += right
    assert d is alias
    assert deep_realize(alias) == deque([0, *right_value])


def test_deque_eq():
    with standalone_statespace as space:
        assert ListBasedDeque([1, 2]) == ListBasedDeque([1, 2])
        assert deque([1, 2]) == ListBasedDeque([1, 2])
        assert ListBasedDeque([1, 2]) != ListBasedDeque([1, 55])
        assert deque([1, 2]) != ListBasedDeque([1, 55])


def test_defaultdict_equality() -> None:
    def f(symbolic: DefaultDict[int, int]) -> Tuple[dict, dict]:
        """post: _[0] == _[1]"""
        concrete = defaultdict(symbolic.default_factory, symbolic.items())
        return (symbolic, concrete)

    check_states(f, CANNOT_CONFIRM)


def test_defaultdict_basic_fail() -> None:
    def f(a: DefaultDict[int, int], k: int, v: int) -> None:
        """
        post[a]: a[42] != 42
        """
        a[k] = v

    check_states(f, POST_FAIL)


def test_defaultdict_default_fail() -> None:
    def f(a: DefaultDict[int, int], k: int) -> None:
        """
        pre: a.default_factory is not None
        post: a[k] <= 100
        """
        if a[k] > 100:
            del a[k]

    check_states(f, POST_FAIL)


def test_defaultdict_default_ok() -> None:
    def f(a: DefaultDict[int, int], k: int) -> DefaultDict[int, int]:
        """
        pre: len(a) == 0 and a.default_factory is not None
        post: _[k] == _[k]
        """
        return a

    check_states(f, CONFIRMED)


@pytest.mark.parametrize(
    "operation",
    [
        lambda d: 5 in d,
        lambda d: d.get(5),
        lambda d: d.setdefault(5, 9),
        lambda d: d.pop(5, "missing"),
    ],
)
def test_defaultdict_lookups_do_not_invoke_factory(space, operation):
    internal = proxy_for_type(Dict[int, int], "internal")
    concrete = defaultdict(int)
    expected = (operation(concrete), len(concrete))
    with ResumedTracing():
        space.add(len(internal) == 0)
        symbolic = PureDefaultDict(int, internal)
        assert (operation(symbolic), len(symbolic)) == expected


def test_defaultdict_realize():
    with standalone_statespace:
        with NoTracing():
            d = proxy_for_type(DefaultDict[int, int], "d")
            assert type(realize(d)) is defaultdict


#
# We don't patch namedtuple, but namedtuple performs magic dynamic type
# generation, which can interfere with CrossHair.
#


def test_namedtuple_creation():
    with standalone_statespace:
        # Ensure type creation under trace doesn't raise exception:
        Color = namedtuple("Color", ("name", "hex"))


def test_namedtuple_argument_detection_untyped():
    UntypedColor = namedtuple("UntypedColor", ("name", "hex"))
    expected_signature = Signature(
        parameters=[
            Parameter("name", Parameter.POSITIONAL_OR_KEYWORD),
            Parameter("hex", Parameter.POSITIONAL_OR_KEYWORD),
        ],
        return_annotation=Signature.empty,
    )
    assert get_constructor_signature(UntypedColor) == expected_signature


def test_namedtuple_argument_detection_typed_with_subclass():
    class ClassTypedColor(NamedTuple):
        name: str
        hex: int

    expected_parameters = {
        "name": Parameter("name", Parameter.POSITIONAL_OR_KEYWORD, annotation=str),
        "hex": Parameter("hex", Parameter.POSITIONAL_OR_KEYWORD, annotation=int),
    }
    assert get_constructor_signature(ClassTypedColor).parameters == expected_parameters


def test_namedtuple_argument_detection_typed_functionally():
    FunctionallyTypedColor = NamedTuple(
        "FunctionallyTypedColor", [("name", str), ("hex", int)]
    )
    expected_parameters = {
        "name": Parameter("name", Parameter.POSITIONAL_OR_KEYWORD, annotation=str),
        "hex": Parameter("hex", Parameter.POSITIONAL_OR_KEYWORD, annotation=int),
    }
    assert (
        get_constructor_signature(FunctionallyTypedColor).parameters
        == expected_parameters
    )


def test_namedtuple_symbolic_creation(space):
    UntypedColor = namedtuple("Color", "name hex")
    Color = NamedTuple("Color", [("name", str), ("hex", int)])
    untyped_color = proxy_for_type(UntypedColor, "color")
    assert isinstance(untyped_color.hex, CrossHairValue)
    color = proxy_for_type(Color, "color")
    with ResumedTracing():
        assert space.is_possible(color.hex == 5)
        assert space.is_possible(color.hex == 10)


def test_deque_ordering(space):
    d = proxy_for_type(Deque[int], "d")
    with ResumedTracing():
        assert (d < deque([1, 2])) != (d >= deque([1, 2]))
        assert ListBasedDeque([1, 2]) > ListBasedDeque([1])
        assert ListBasedDeque([1, 2]) <= deque([1, 2])
        with pytest.raises(TypeError):
            d < [1, 2]


def _outcome(operation, *args):
    try:
        return operation(*args)
    except Exception as exc:
        return (type(exc), str(exc))


def test_copy_of_deque_does_not_share_contents():
    def f(d: Deque[int]) -> int:
        """post: _ == len(d)"""
        original_length = len(d)
        copied = copy.copy(d)
        copied.extend([1])
        return original_length

    check_states(f, CONFIRMED)


def test_copy_keeps_maxlen(space):
    d = ListBasedDeque([1, 2], maxlen=2)
    with ResumedTracing():
        assert copy.copy(d).maxlen == 2


def test_copy_of_defaultdict_does_not_share_contents(space):
    d = PureDefaultDict(int, proxy_for_type(Dict[int, int], "internal"))
    with ResumedTracing():
        space.add(len(d) == 0)
        copied = copy.copy(d)
        copied[1] = 5
        assert len(d) == 0
        assert copied[2] == 0


def _imul(d, count):
    alias = d
    d *= count
    return (d, alias)


@pytest.mark.parametrize(
    "operation",
    [
        lambda d: 2 * d,
        lambda d: d * 0,
        lambda d: _imul(d, 2),
        lambda d: _imul(d, -1),
        lambda d: _imul(d, True),
        lambda d: d * 1.5,
        lambda d: 1.5 * d,
        lambda d: _imul(d, 1.5),
        lambda d: d + [1],
        lambda d: d + None,
        lambda d: d == [1, 2],
        lambda d: d != [1, 2],
        lambda d: (d == ANY, ANY == d, d != ANY),
    ],
)
def test_deque_operators_match_cpython(space, operation):
    expected = _outcome(operation, deque([1, 2]))
    symbolic = ListBasedDeque([1, 2])
    with ResumedTracing():
        actual = _outcome(operation, symbolic)
    assert deep_realize(actual) == expected


def test_deque_add_defers_to_right_operand(space):
    class Addable:
        def __radd__(self, other):
            return "reflected"

    with ResumedTracing():
        assert ListBasedDeque([1]) + Addable() == "reflected"


@pytest.mark.parametrize("operand_type", [float, str])
@pytest.mark.parametrize("operation", [lambda d, x: d + x, lambda d, x: d * x])
def test_deque_operator_errors_are_reported(operand_type, operation):
    def f(d: Deque[int], x: operand_type) -> None:  # type: ignore[valid-type]
        """post: True"""
        operation(d, x)

    check_states(f, MessageType.EXEC_ERR)


_MUTATIONS = {
    "nothing": lambda d: None,
    "append": lambda d: d.append(9),
    "appendleft": lambda d: d.appendleft(9),
    "clear": lambda d: d.clear(),
    "extend": lambda d: d.extend([9]),
    "extend-empty": lambda d: d.extend([]),
    "extendleft": lambda d: d.extendleft([9]),
    "extendleft-empty": lambda d: d.extendleft([]),
    "iadd": lambda d: d.__iadd__([9]),
    "imul-0": lambda d: d.__imul__(0),
    "imul-1": lambda d: d.__imul__(1),
    "imul-2": lambda d: d.__imul__(2),
    "insert": lambda d: d.insert(1, 9),
    "delitem": lambda d: d.__delitem__(0),
    "pop": lambda d: d.pop(),
    "popleft": lambda d: d.popleft(),
    "remove": lambda d: d.remove(1),
    "remove-missing": lambda d: d.remove(42),
    "reverse": lambda d: d.reverse(),
    "rotate": lambda d: d.rotate(1),
    "rotate-0": lambda d: d.rotate(0),
    "setitem": lambda d: d.__setitem__(1, 9),
}


@pytest.mark.parametrize("make_iterator", [iter, reversed], ids=["iter", "reversed"])
@pytest.mark.parametrize(
    "contents, num_consumed",
    [([], 0), ([1, 2, 3], 0), ([1, 2, 3], 1), ([1, 2, 3], 3)],
    ids=["empty", "unstarted", "started", "exhausted"],
)
@pytest.mark.parametrize("mutate", _MUTATIONS.values(), ids=_MUTATIONS)
def test_deque_mutation_during_iteration(
    space, mutate, contents, num_consumed, make_iterator
):
    def consume_and_mutate(d):
        iterator = make_iterator(d)
        consumed = [next(iterator, None) for _ in range(num_consumed)]
        _outcome(mutate, d)
        return (consumed, _outcome(list, iterator))

    expected = consume_and_mutate(deque(contents))
    symbolic = ListBasedDeque(contents[:])
    with ResumedTracing():
        actual = consume_and_mutate(symbolic)
    assert actual == expected


def test_deque_append_during_iteration_terminates():
    def f(d: Deque[int]) -> None:
        """
        pre: len(d) > 0
        post: True
        """
        for item in d:
            d.append(item)

    messages = run_checkables(analyze_function(f))
    assert [m.state for m in messages] == [MessageType.EXEC_ERR]
    assert "deque mutated during iteration" in messages[0].message


def _ior(d, other):
    alias = d
    d |= other
    return (d, alias)


@pytest.mark.parametrize(
    "operation",
    [
        lambda d: d.copy(),
        lambda d: d | {1: 9, 3: 4},
        lambda d: {1: 9, 3: 4} | d,
        lambda d: defaultdict(list, {3: 4}) | d,  # type: ignore[arg-type]
        lambda d: _ior(d, {1: 9, 3: 4}),
        lambda d: _ior(d, [(1, 9)]),
        lambda d: _ior(d, None),
        lambda d: list(reversed(d)),
        lambda d: d.fromkeys([3, 4], 5),
        lambda d: d.fromkeys([3, 4]),
    ],
)
def test_defaultdict_operations_match_cpython(space, operation):
    contents = {1: 2, 5: 6}
    expected = _outcome(operation, defaultdict(int, contents))
    symbolic = PureDefaultDict(int, contents.copy())
    with ResumedTracing():
        actual = _outcome(operation, symbolic)
    actual = deep_realize(actual)
    assert actual == expected
    # Compares default factories, too:
    assert repr(actual) == repr(expected)


@pytest.mark.parametrize("operation", [lambda d: d | [], lambda d: [] | d])
def test_defaultdict_or_rejects_non_mappings(space, operation):
    with ResumedTracing():
        with pytest.raises(TypeError):
            operation(PureDefaultDict(int, {}))


def test_deque_plus_non_deque_matches_cpython(space):
    class AddsDeques:
        def __radd__(self, other):
            return "reflected"

    d = ListBasedDeque([1])
    with ResumedTracing():
        assert d + AddsDeques() == "reflected"
        with pytest.raises(
            TypeError, match='can only concatenate deque \\(not "int"\\)'
        ):
            d + 1


def test_rotating_a_single_item_deque_while_iterating(space):
    d = ListBasedDeque([1])
    with ResumedTracing():
        for _ in d:
            d.rotate(1)
