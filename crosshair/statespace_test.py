import copy
import re
import time

import pytest

from crosshair import smt
from crosshair.core import CallAnalysis, Patched, deep_realize, proxy_for_type
from crosshair.statespace import (
    HeapRef,
    RootNode,
    SimpleStateSpace,
    StateSpace,
    StateSpaceContext,
    SymbolicHeap,
    VerificationStatus,
    prefer_true,
)
from crosshair.tracers import COMPOSITE_TRACER, DeadlineCheck, NoTracing, ResumedTracing
from crosshair.util import (
    CrossHairInternal,
    IgnoreAttempt,
    PathTimeout,
    UnknownSatisfiability,
)


def test_find_key_in_heap():
    space = SimpleStateSpace()
    listref = smt.const("listref", HeapRef)
    listval1 = space.find_key_in_heap(listref, list, lambda t: [], space.heap)
    assert isinstance(listval1, list)
    listval2 = space.find_key_in_heap(listref, list, lambda t: [], space.heap)
    assert listval1 is listval2
    dictref = smt.const("dictref", HeapRef)
    dictval = space.find_key_in_heap(dictref, dict, lambda t: {}, space.heap)
    assert dictval is not listval1
    assert isinstance(dictval, dict)


def test_solver_check_stops_at_path_deadline() -> None:
    space = StateSpace(time.process_time() + 0.2, RootNode())
    x, y, z = (smt.const(name, smt.int_sort) for name in "xyz")
    space.solver.assert_(
        smt.eq(
            smt.add(smt.mul(x, smt.mul(x, x)), smt.mul(y, smt.mul(y, y))),
            smt.mul(z, smt.mul(z, z)),
        ),
        smt.gt(x, smt.int_val(0)),
        smt.gt(y, smt.int_val(0)),
    )
    start = time.monotonic()
    with pytest.raises(UnknownSatisfiability):
        space.solver.is_sat()
    assert time.monotonic() - start < 1


def test_timeout_during_nonbranching_traced_code() -> None:
    space = StateSpace(time.process_time() + 10_000, RootNode())

    def noop(x):
        return x

    def run():
        with DeadlineCheck(space.check_timeout), ResumedTracing():
            space.execution_deadline = time.process_time() - 1
            for i in range(10_000):
                noop(i)

    with pytest.raises(PathTimeout):
        _run_in_space(space, run)


def test_timeout_during_realization() -> None:
    space = StateSpace(time.process_time() + 10_000, RootNode())

    def run():
        with ResumedTracing():
            ints = [proxy_for_type(int, f"i{i}") for i in range(10)]
        space.execution_deadline = time.process_time() - 1
        deep_realize(ints)

    with pytest.raises(PathTimeout):
        _run_in_space(space, run)


def test_abort_survives_timeout_extension() -> None:
    space = StateSpace(time.process_time() + 10_000, RootNode())
    space.check_timeout()
    space.abort()
    space.extend_timeouts(constant_factor=10_000, smt_multiple=10)
    with pytest.raises(PathTimeout):
        space.check_timeout()


def test_accepts_hypothesis_crosshair_arguments() -> None:
    space = StateSpace(
        execution_deadline=time.process_time() + 10,
        model_check_timeout=5,
        search_root=RootNode(),
    )
    space.extend_timeouts(constant_factor=30.0, smt_multiple=10.0)


def test_aborted_space_cuts_solver_checks_short() -> None:
    space = StateSpace(time.process_time() + 10_000, RootNode())
    x, y, z = (smt.const(name, smt.int_sort) for name in "xyz")
    space.solver.assert_(
        smt.eq(
            smt.add(smt.mul(x, smt.mul(x, x)), smt.mul(y, smt.mul(y, y))),
            smt.mul(z, smt.mul(z, z)),
        ),
        smt.gt(x, smt.int_val(0)),
        smt.gt(y, smt.int_val(0)),
    )
    space.abort()
    start = time.monotonic()
    with pytest.raises(UnknownSatisfiability):
        space.solver.is_sat()
    assert time.monotonic() - start < 1


def test_interrupted_path_does_not_extend_timeouts() -> None:
    space = StateSpace(time.process_time() + 60, RootNode())
    deadline = space.execution_deadline
    with StateSpaceContext(space), COMPOSITE_TRACER:
        space.detach_path(PathTimeout())
    assert space.execution_deadline == deadline


def test_timeout_away_from_frontier_leaves_tree_unchanged() -> None:
    root = RootNode()
    x = smt.const("x", smt.bool_sort)
    space = StateSpace(time.process_time() + 60, root)
    with StateSpaceContext(space):
        space.choose_possible(x)
        space.bubble_status(VerificationStatus.CONFIRMED)
    stats_before = root.stats()
    space = StateSpace(time.process_time() + 60, root)
    with StateSpaceContext(space):
        space.abort()
        with pytest.raises(PathTimeout):
            space.check_timeout()
        _, exhausted = space.bubble_status(VerificationStatus.UNKNOWN)
    assert not exhausted
    assert root.stats() == stats_before


def test_heap_deepcopy() -> None:
    space = SimpleStateSpace()
    ref = smt.const("ref", HeapRef)

    def find_key(heap):
        return space.find_key_in_heap(ref, list, lambda t: [], heap)

    orig_heap = space.heap
    listval = find_key(orig_heap)
    listval.append(42)
    with NoTracing():
        heap_copy = copy.deepcopy(orig_heap)

    copied_listval = find_key(heap_copy)
    assert copied_listval == [42]
    assert copied_listval is not listval
    assert find_key(orig_heap) is listval
    assert find_key(heap_copy) is copied_listval


def test_heap_lookup_after_mutation_in_other_heap() -> None:
    space = SimpleStateSpace()
    ref = smt.const("ref", HeapRef)

    def find_key(heap):
        return space.find_key_in_heap(ref, list, lambda t: [], heap)

    other_heap = SymbolicHeap()
    find_key(other_heap).append(42)
    assert find_key(space.heap) == []


def test_smt_fanout(space: SimpleStateSpace):
    option1 = smt.const("option1", smt.bool_sort)
    option2 = smt.const("option2", smt.bool_sort)
    space.add(smt.xor(option1, option2))  # Ensure exactly one option can be set
    exprs_and_results = [(option1, "result1"), (option2, "result2")]

    result = space.smt_fanout(exprs_and_results, desc="choose_one")
    assert result in ("result1", "result2")
    if result == "result1":
        assert space.is_possible(option1)
        assert not space.is_possible(option2)
    else:
        assert not space.is_possible(option1)
        assert space.is_possible(option2)


def test_realization_unsat_debug_reports_core(space: SimpleStateSpace):
    x = smt.const("x", smt.int_sort)
    space.solver.assert_(x > 5)
    space.solver.assert_(x < 3)
    with pytest.raises(CrossHairInternal) as exc_info:
        space._raise_unexpected_realization_unsat(x, None)
    message = str(exc_info.value)
    assert "x > 5" in message
    assert "x < 3" in message


def _run_in_space(space, fn):
    with Patched(), StateSpaceContext(space), COMPOSITE_TRACER, NoTracing():
        return fn()


@pytest.mark.parametrize(
    "add_constraint",
    [
        lambda space, x, v: space.add(x != v),
        lambda space, x, v: space.solver.assert_(x != v),
    ],
)
def test_nondeterministic_realization_is_detected(add_constraint):
    root = RootNode()
    x, y = smt.const("x", smt.int_sort), smt.const("y", smt.int_sort)

    def first_iteration():
        return space1.find_model_value(x)

    space1 = StateSpace(time.monotonic() + 1000, root)
    realized_x = _run_in_space(space1, first_iteration)

    def second_iteration():
        assert space2.witness() is not None
        add_constraint(space2, x, realized_x)
        assert space2.find_model_value(x) == realized_x
        space2.find_model_value(y)

    space2 = StateSpace(time.monotonic() + 1000, root)
    with pytest.raises(CrossHairInternal, match="Unexpected unsat"):
        _run_in_space(space2, second_iteration)


def test_deferred_assumption_branches_are_explored():
    root = RootNode()
    flag = smt.const("flag", smt.bool_sort)
    outcomes = set()
    exhausted = False
    for _ in range(10):
        space = StateSpace(time.process_time() + 10, root)

        def checker():
            with NoTracing():
                return space.choose_possible(flag)

        def run():
            space.defer_assumption("flag is set", checker)
            with ResumedTracing():
                try:
                    space.detach_path()
                    return VerificationStatus.REFUTED
                except IgnoreAttempt:
                    return None

        status = _run_in_space(space, run)
        outcomes.add(status)
        top_status, exhausted = space.bubble_status(status)
        if exhausted:
            break
    assert exhausted
    assert outcomes == {None, VerificationStatus.REFUTED}
    assert top_status == VerificationStatus.REFUTED


def _count_solver_checks(space):
    checks = []
    solver_is_sat = space.solver.is_sat

    def is_sat(*exprs):
        checks.append(exprs)
        return solver_is_sat(*exprs)

    space.solver.is_sat = is_sat
    return checks


def test_detached_realization_follows_the_model():
    x = smt.const("x", smt.int_sort)
    space = SimpleStateSpace()

    def run():
        space.add(smt.gt(x, smt.int_val(0)))
        with ResumedTracing():
            space.detach_path()
        model_x = smt.to_python(smt.model_eval(space.witness(), x))
        checks = _count_solver_checks(space)
        assert space.find_model_value(x) == model_x
        assert checks == []

    _run_in_space(space, run)


@pytest.mark.parametrize("required", [True, False])
def test_detached_branch_takes_a_required_side_over_the_model(required):
    x = smt.const("x", smt.int_sort)
    space = SimpleStateSpace()

    def run():
        with ResumedTracing():
            space.detach_path()
        is_seven = smt.eq(x, smt.int_val(7))
        model_says_seven = smt.model_satisfies(space.witness(), is_seven)
        expr = is_seven if model_says_seven != required else smt.not_(is_seven)
        assert space.choose_possible(expr, float(required)) == required

    _run_in_space(space, run)


def test_is_possible_does_not_affect_realization():
    x = smt.const("x", smt.int_sort)

    def realize(check_first):
        space = SimpleStateSpace()

        def run():
            if check_first:
                assert space.is_possible(x == 7)
            return space.find_model_value(x)

        return _run_in_space(space, run)

    assert realize(check_first=True) == realize(check_first=False)


def test_approximate_path_prevents_confirmation() -> None:
    root = RootNode()
    x = smt.const("x", smt.bool_sort)
    exhausted = False
    num_paths = 0
    while not exhausted:
        space = StateSpace(time.process_time() + 60, root)
        with StateSpaceContext(space):
            space.choose_possible(x)
            if num_paths == 0:
                space.mark_approximate()
            top, exhausted = space.bubble_status(VerificationStatus.CONFIRMED)
        num_paths += 1
    assert num_paths == 2
    assert top == VerificationStatus.UNKNOWN


@pytest.mark.parametrize("detach", [False, True])
def test_approximate_path_stats_keep_original_status(detach) -> None:
    root = RootNode()
    x = smt.const("x", smt.bool_sort)
    exhausted = False
    num_paths = 0
    while not exhausted:
        space = StateSpace(time.process_time() + 60, root)
        with StateSpaceContext(space):
            if num_paths == 0:
                space.mark_approximate()
            if space.choose_possible(x):
                status = VerificationStatus.CONFIRMED
            else:
                status = None
            if detach:
                with COMPOSITE_TRACER:
                    space.detach_path()
            _, exhausted = space.bubble_status(status)
        num_paths += 1
    assert num_paths == 2
    stats = root.stats()
    assert stats[VerificationStatus.CONFIRMED] == 1
    assert stats[None] == 1
    assert stats[VerificationStatus.UNKNOWN] == 0


def test_bubble_status_accepts_call_analysis() -> None:
    # hypothesis-crosshair passes a CallAnalysis here.
    root = RootNode()
    x = smt.const("x", smt.bool_sort)
    exhausted = False
    while not exhausted:
        space = StateSpace(time.process_time() + 60, root)
        with StateSpaceContext(space):
            space.choose_possible(x)
            top, exhausted = space.bubble_status(
                CallAnalysis(VerificationStatus.CONFIRMED)  # type: ignore[arg-type]
            )
    assert top == VerificationStatus.CONFIRMED


def test_prefer_true_on_concrete_values_without_bool() -> None:
    assert prefer_true(re.match("a", "a")) is True
    assert prefer_true([]) is False
