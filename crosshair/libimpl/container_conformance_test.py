"""
Symbolic containers must behave like the builtin types they model.

Each case runs a hand-written operation on a symbolic input of size 0, 1 and 2
(the values stay free), and compares how the *unrealized* result behaves against
the same operation's result on the concrete input.

``crosshair/fuzz_core_test.py`` applies the same probes to every catalogued
operation that returns a container, on inputs pinned to concrete values.
"""

import copy
from array import array
from typing import Dict, FrozenSet, List, Set, Tuple

import pytest

import crosshair.core_and_libs  # noqa: F401
from crosshair.behavior_compare import (
    containers_with_same_contents,
    probe_container_behavior,
)
from crosshair.core import deep_realize, proxy_for_type
from crosshair.tracers import ResumedTracing


def _append_seven(container):
    container.append(7)
    return container


def _inner_values(container):
    return container.values() if isinstance(container, dict) else container


def _append_seven_inside(container):
    for inner in _inner_values(container):
        inner.append(7)
    return container


def _pop_inside(container):
    for inner in _inner_values(container):
        if inner:
            inner.pop()
    return container


def _toggle_seven_inside(container):
    for inner in _inner_values(container):
        inner ^= {7}
    return container


def _repeat_through_alias(container):
    alias = container
    alias *= 2
    return container


def _extend_through_alias(container):
    alias = container
    alias += [7]
    return container


_FROZEN_SEVEN = frozenset({7})


def _extend_literal_through_alias(container):
    literal = [7]
    alias = literal
    literal += container
    return alias


def _union_into_literal_through_alias(container):
    literal = {7}
    alias = literal
    literal |= container
    return alias


CASES = [
    ("tuple", Tuple[int, ...], lambda t: t),
    ("tuple + tuple", Tuple[int, ...], lambda t: t + (7,)),
    ("tuple radd", Tuple[int, ...], lambda t: (7,) + t),
    ("tuple * int", Tuple[int, ...], lambda t: t * 2),
    ("tuple slice", Tuple[int, ...], lambda t: t[1:]),
    ("tuple step slice", Tuple[int, ...], lambda t: t[::2]),
    ("tuple concat slice", Tuple[int, ...], lambda t: (t + (7,))[1:]),
    ("list", List[int], lambda ls: ls),
    ("list + list", List[int], lambda ls: ls + [7]),
    ("list radd", List[int], lambda ls: [7] + ls),
    ("list * int", List[int], lambda ls: ls * 2),
    ("list slice", List[int], lambda ls: ls[1:]),
    ("list append", List[int], _append_seven),
    ("list *= via alias", List[int], _repeat_through_alias),
    ("list += via alias", List[int], _extend_through_alias),
    ("list literal += list via alias", List[int], _extend_literal_through_alias),
    ("array", array, lambda a: a),
    ("array slice", array, lambda a: a[1:]),
    ("array append", array, _append_seven),
    ("str + str", str, lambda s: s + "x"),
    ("str slice", str, lambda s: s[1:]),
    ("bytes + bytes", bytes, lambda b: b + b"x"),
    ("bytes slice", bytes, lambda b: b[1:]),
    ("bytearray append", bytearray, _append_seven),
    ("set", Set[int], lambda s: s),
    ("set | set", Set[int], lambda s: s | {7}),
    ("set & set", Set[int], lambda s: s & {7}),
    ("set - set", Set[int], lambda s: s - {7}),
    ("frozenset", FrozenSet[int], lambda s: s),
    ("set ror", Set[int], lambda s: {7} | s),
    ("set ror frozenset", Set[int], lambda s: _FROZEN_SEVEN | s),
    ("set literal |= set via alias", Set[int], _union_into_literal_through_alias),
    ("frozenset | frozenset", FrozenSet[int], lambda s: s | frozenset({7})),
    ("frozenset ror", FrozenSet[int], lambda s: _FROZEN_SEVEN | s),
    ("frozenset ror set", FrozenSet[int], lambda s: {7} | s),
    ("dict", Dict[int, int], lambda d: d),
    ("dict copy", Dict[int, int], lambda d: d.copy()),
    ("nested list", List[List[int]], lambda ls: ls),
    ("nested list inner append", List[List[int]], _append_seven_inside),
    ("nested list inner pop", List[List[int]], _pop_inside),
    ("tuple of lists inner append", Tuple[List[int], ...], _append_seven_inside),
    ("list of sets inner toggle", List[Set[int]], _toggle_seven_inside),
    ("dict of lists inner append", Dict[int, List[int]], _append_seven_inside),
    ("dict of sets inner toggle", Dict[int, Set[int]], _toggle_seven_inside),
]


@pytest.mark.parametrize("size", [0, 1, 2])
@pytest.mark.parametrize(
    "input_type,operation",
    [(typ, op) for (_, typ, op) in CASES],
    ids=[case_id for (case_id, _, _) in CASES],
)
def test_result_behaves_like_modeled_type(space, input_type, operation, size):
    symbolic_input = proxy_for_type(input_type, "x")
    with ResumedTracing():
        space.add(len(symbolic_input) == size)
        input_snapshot = copy.deepcopy(symbolic_input)
        symbolic_result = operation(symbolic_input)
    concrete_result = operation(deep_realize(input_snapshot))
    comparands = containers_with_same_contents(concrete_result)

    concrete_outcomes = probe_container_behavior(concrete_result, comparands)
    with ResumedTracing():
        symbolic_outcomes = probe_container_behavior(symbolic_result, comparands)
    symbolic_outcomes = deep_realize(symbolic_outcomes)
    symbolic_outcomes["realized type"] = type(deep_realize(symbolic_result)).__name__
    concrete_outcomes["realized type"] = type(concrete_result).__name__

    mismatches = [
        f"  {probe}: symbolic {symbolic_outcomes[probe]!r}, concrete {expected!r}"
        for probe, expected in concrete_outcomes.items()
        if symbolic_outcomes[probe] != expected
    ]
    assert not mismatches, "\n" + "\n".join(mismatches)
