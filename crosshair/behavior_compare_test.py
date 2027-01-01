import ipaddress
import itertools
from collections import Counter
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from math import inf, nextafter

import pytest

from crosshair.behavior_compare import (
    IEEE_FLOAT_MODEL,
    REAL_FLOAT_MODEL,
    UNREALIZABLE,
    CallSpec,
    SkipReason,
    compare_results,
    compare_returns,
    containers_with_same_contents,
    flexible_equal,
    probe_container_behavior,
    run_differential,
    run_symbolic_pinned,
    safe_deep_realize,
    summarize_execution,
)
from crosshair.core import deep_realize, proxy_for_type
from crosshair.core_and_libs import standalone_statespace
from crosshair.libimpl.iolib import BackedStringIO
from crosshair.statespace import optional_context_statespace
from crosshair.tracers import ResumedTracing, is_tracing
from crosshair.util import CrossHairInternal


def test_flexible_equal():
    assert float("nan") != float("nan")
    assert flexible_equal(float("nan"), float("nan"))
    assert flexible_equal((42, float("nan")), (42, float("nan")))
    assert not flexible_equal([float("nan"), 11], [float("nan"), 22])

    def gen():
        yield 11
        yield 22

    assert flexible_equal(gen(), iter([11, 22]))
    assert not flexible_equal(gen(), iter([11, 22, 33]))
    assert not flexible_equal(gen(), iter([11]))

    all_addresses = ipaddress.ip_network("::/0")  # iterable, but not sized
    assert flexible_equal(all_addresses, ipaddress.ip_network("::/0"))
    assert not flexible_equal(all_addresses, ipaddress.ip_network("::/1"))

    ordered_set_1 = {10_000, 20_000} | {30_000}
    ordered_set_2 = {30_000, 20_000} | {10_000}
    assert list(ordered_set_1) != list(ordered_set_2)  # (different orderings)
    assert flexible_equal(ordered_set_1, ordered_set_2)

    ordered_dict_1 = {1: 2, 3: 4}
    ordered_dict_2 = {3: 4, 1: 2}
    assert ordered_dict_1 == ordered_dict_2
    assert not flexible_equal(ordered_dict_1, ordered_dict_2)

    assert flexible_equal({float("nan"): 1, 2: 3}, {float("nan"): 1, 2: 3})


def test_summarize_execution_realizes_post_args_on_exception():
    def raiser(x):
        raise ValueError

    with standalone_statespace:
        symbolic_int = proxy_for_type(int, "i")
        with ResumedTracing():
            result = summarize_execution(raiser, (symbolic_int,))
    assert type(result.exc) is ValueError
    assert type(result.post_args[0]) is int


def test_compare_returns_handles_closed_stream_post_args():
    """End-to-end smoke test: a function that closes its IO stream and then
    raises during a follow-up operation should still produce a clean
    comparison via `compare_returns` (which discards post_args)."""

    def close_and_truncate(s: BackedStringIO):
        s.close()
        return s.truncate()

    with standalone_statespace:
        stream = BackedStringIO("abc")
        with ResumedTracing():
            result = compare_returns(close_and_truncate, stream)
    assert bool(result)


def test_summarize_execution_uses_sentinel_for_unrealizable_post_args():
    class Stubborn:
        def __reduce__(self):
            raise RuntimeError("intentionally unrealizable")

    def consume(s):
        return None

    with standalone_statespace:
        with ResumedTracing():
            result = summarize_execution(consume, (Stubborn(),))
    assert result.post_args[0] is UNREALIZABLE


def test_safe_deep_realize_returns_sentinel_on_failure():
    class Stubborn:
        def __reduce__(self):
            raise RuntimeError("nope")

    assert safe_deep_realize(Stubborn()) is UNREALIZABLE


def test_flexible_equal_with_float_tolerance():
    assert not flexible_equal(0.1 + 0.2, 0.3)
    assert flexible_equal(0.1 + 0.2, 0.3, max_ulps=1)
    assert flexible_equal({"k": [0.1 + 0.2]}, {"k": [0.3]}, max_ulps=1)
    assert not flexible_equal(1.0, nextafter(nextafter(1.0, 2.0), 2.0), max_ulps=1)
    assert flexible_equal(-5e-324, 5e-324, max_ulps=2)
    assert flexible_equal(complex(0.1 + 0.2, 1), complex(0.3, 1), max_ulps=1)
    assert not flexible_equal(complex(0.1 + 0.2, 1), complex(0.3, 1))


def test_flexible_equal_distinguishes_builtin_scalar_types():
    assert not flexible_equal(-3, -3.0)
    assert not flexible_equal(True, 1)
    assert not flexible_equal(0.0, False)
    assert not flexible_equal(2.0, complex(2.0, 0.0))
    assert not flexible_equal([1], [1.0])
    assert not flexible_equal((1, (2, True)), (1, (2, 1)))
    assert not flexible_equal({"k": 1}, {"k": 1.0})
    assert not flexible_equal({1: "v"}, {1.0: "v"})
    assert not flexible_equal(1, 1.0, max_ulps=4)
    assert not flexible_equal(1.0, complex(1.0, 0.0), max_ulps=4)
    assert flexible_equal(-3, -3)
    assert flexible_equal(-3.0, -3.0)
    assert flexible_equal(True, True)
    assert flexible_equal(complex(1, 2), complex(1, 2))
    assert flexible_equal([1, 2.0, False], [1, 2.0, False])
    assert flexible_equal(1, Fraction(1))
    assert flexible_equal(1.5, Decimal("1.5"))


def test_flexible_equal_treats_unrealizable_as_equal():
    assert flexible_equal(UNREALIZABLE, 42)
    assert flexible_equal("anything", UNREALIZABLE)
    assert flexible_equal((1, UNREALIZABLE, 3), (1, "different", 3))
    assert flexible_equal({"k": UNREALIZABLE}, {"k": object()})


# Nested/heap-backed containers whose elements cannot be reduced to a single SMT
# equality: ``run_symbolic_pinned`` must still drive a symbolic proxy to each,
# pinning it by structural descent rather than spinning until the budget runs out.
# (A dict backed by an SMT array stores nested values behind HeapRefs, so
# ``smt_for_unification`` returns None and pinning has to fork.)
@pytest.mark.parametrize(
    "value",
    [
        {1: {2: 3}},
        {"a": [1, 2]},
        [[1, 2], [3]],
        ([1], [2]),
        [(1, 2), (3, 4)],
    ],
)
def test_run_symbolic_pinned_descends_into_nested_containers(value):
    captured = []

    def grab(x):
        captured.append(deep_realize(x))
        return x

    result = run_symbolic_pinned(grab, ["x"], [value])
    assert not isinstance(result, SkipReason)
    assert captured[-1] == value


@pytest.mark.parametrize(
    "value",
    [
        -0.0,
        float("nan"),
        [1.0],
        (True,),
        [1, 2],
        {4: 1, 3: 2, 2: 3, 1: 4, 0: 5},
        {"b": 1, "a": 2},
    ],
)
def test_run_symbolic_pinned_preserves_repr(value):
    captured = []

    def grab(x):
        captured.append(repr(deep_realize(x)))
        return x

    result = run_symbolic_pinned(grab, ["x"], [value])
    assert not isinstance(result, SkipReason)
    assert captured[-1] == repr(value)


def test_run_differential_reports_pin_budget_exhaustion():
    call = CallSpec(abs, "abs(a)", ("a",), {}, 0)
    result = run_differential(call, [(-1,), (0,), (1,)], max_pin_iters=0)
    assert result.checked == 0
    assert result.skipped == Counter({SkipReason.UNPINNED: 3})
    assert result.divergence is None


def test_run_differential_keeps_counts_before_divergence(monkeypatch):
    from crosshair import behavior_compare

    call = CallSpec(abs, "abs(a)", ("a",), {}, 0)
    wrong = summarize_execution(lambda a: 99, [1], detach_path=False)
    results = iter([SkipReason.UNPINNED, SkipReason.UNSUPPORTED, wrong])
    monkeypatch.setattr(
        behavior_compare, "run_symbolic_pinned", lambda *args: next(results)
    )
    result = run_differential(call, [(1,), (1,), (1,), (1,)])
    assert result.checked == 1
    assert result.skipped == Counter(
        {SkipReason.UNPINNED: 1, SkipReason.UNSUPPORTED: 1}
    )
    assert result.divergence is not None
    assert result.divergence.args == (1,)


def _raise_internal_symbolically(a):
    if optional_context_statespace() is not None:
        raise CrossHairInternal("boom")


def _exhaust_stack_symbolically(a):
    if optional_context_statespace() is not None:
        raise RecursionError


class _FailsRealization:
    def __init__(self, exc_type=ValueError, message="cannot realize"):
        self.exc_type, self.message = exc_type, message

    def __ch_realize__(self):
        raise self.exc_type(self.message)


_OPAQUE = object()
_COUNTER = itertools.count()


@pytest.mark.parametrize(
    "fn,reason",
    [
        (_raise_internal_symbolically, SkipReason.ERRORED),
        (_exhaust_stack_symbolically, SkipReason.EXHAUSTED),
        (lambda a: next(_COUNTER), SkipReason.NONDETERMINISTIC),
        (lambda a: _OPAQUE, SkipReason.OPAQUE),
        (lambda a: _FailsRealization(), SkipReason.OPAQUE),
    ],
)
def test_run_differential_counts_skip_reasons(fn, reason):
    call = CallSpec(fn, "f(a)", ("a",), {"f": fn}, 0)
    result = run_differential(call, [(1,), (2,)])
    assert result.checked == 0
    assert result.skipped == Counter({reason: 2})
    assert result.divergence is None


def _fail_realization_when_tracing(a, exc_type=ValueError, message=""):
    if is_tracing():
        return _FailsRealization(exc_type, message)
    raise exc_type("from the call")


def test_summarize_execution_records_where_the_error_came_from():
    from_call = summarize_execution(
        _fail_realization_when_tracing, [1], detach_path=False
    )
    from_realization = summarize_execution(_FailsRealization, detach_path=False)
    assert type(from_call.exc) is ValueError
    assert type(from_realization.exc) is ValueError
    assert not from_call.realization_raised
    assert from_realization.realization_raised
    assert not from_realization.matches(from_call)
    assert "raised while realizing the result" in from_realization.describe()


def test_compare_results_fails_on_error_from_realizing_the_result():
    with standalone_statespace:
        x = proxy_for_type(int, "x")
        with ResumedTracing():
            comparison = compare_results(_fail_realization_when_tracing, x)
    assert comparison.left.realization_raised
    assert not comparison.right.realization_raised
    assert not comparison


def test_compare_results_fails_when_both_sides_fail_to_realize():
    with standalone_statespace:
        x = proxy_for_type(int, "x")
        with ResumedTracing():
            comparison = compare_results(lambda a: _FailsRealization(), x)
    assert comparison.left.realization_raised
    assert comparison.right.realization_raised
    assert not comparison


@pytest.mark.parametrize(
    "exc_type,message",
    [(ValueError, "cannot realize"), (TypeError, "SymbolicInt cannot realize")],
)
def test_run_differential_reports_error_from_realizing_the_result(exc_type, message):
    def fn(a):
        return _fail_realization_when_tracing(a, exc_type, message)

    call = CallSpec(fn, "f(a)", ("a",), {"f": fn}, 0)
    result = run_differential(call, [(1,)])
    assert result.divergence is not None
    assert "raised while realizing the result" in result.divergence.describe()


def _pinned_concretely(corrupt_probes):
    """A ``run_symbolic_pinned`` stand-in: runs concretely, then corrupts probes."""

    def fake(applier, arg_names, vals, *budget):
        result = summarize_execution(applier, deepcopy(list(vals)), detach_path=False)
        if isinstance(result.ret, dict):
            corrupt_probes(result)
        return result

    return fake


def _misrepr(result):
    result.ret["repr"] = ("returns", "bogus")


def _raise_while_probing(result):
    result.exc = TypeError("probing failed")


_LIST_COPY = CallSpec(list.copy, "a.copy()", ("a",), {}, 0)


def test_run_differential_reports_probe_divergence(monkeypatch):
    from crosshair import behavior_compare

    monkeypatch.setattr(
        behavior_compare, "run_symbolic_pinned", _pinned_concretely(_misrepr)
    )
    result = run_differential(_LIST_COPY, [([1, 2],)])
    assert result.checked == 1
    assert result.probes_checked == 1
    assert result.divergence is not None
    assert result.divergence.probes == ("repr",)
    assert "repr: symbolic ('returns', 'bogus')" in result.divergence.describe()


def test_run_differential_reports_raise_while_probing(monkeypatch):
    from crosshair import behavior_compare

    monkeypatch.setattr(
        behavior_compare,
        "run_symbolic_pinned",
        _pinned_concretely(_raise_while_probing),
    )
    result = run_differential(_LIST_COPY, [([1, 2],)])
    assert result.divergence is not None
    assert "repr" in result.divergence.probes
    assert "probing it raised" in result.divergence.describe()


def test_run_differential_records_tolerated_probe_divergence(monkeypatch):
    from crosshair import behavior_compare

    monkeypatch.setattr(
        behavior_compare, "run_symbolic_pinned", _pinned_concretely(_misrepr)
    )
    result = run_differential(_LIST_COPY, [([1, 2],)], tolerated_probes={"repr"})
    assert result.divergence is None
    assert result.probes_checked == 1
    assert result.tolerated_probe_divergences == {"repr"}


def test_probe_container_behavior_ignores_set_order():
    resized = {-5, 5, -10}.symmetric_difference([8, 5, 4])
    fresh = {8, -5, 4, -10}
    assert repr(resized) != repr(fresh)
    comparands = containers_with_same_contents(fresh)
    assert probe_container_behavior(resized, comparands) == probe_container_behavior(
        fresh, comparands
    )


def test_run_differential_probes_only_container_results():
    call = CallSpec(abs, "abs(a)", ("a",), {}, 0)
    result = run_differential(call, [(-1,)])
    assert result.checked == 1
    assert result.probes_checked == 0
    assert result.divergence is None


def test_run_differential_probes_container_results():
    result = run_differential(_LIST_COPY, [([1, 2],)])
    assert result.divergence is None
    assert result.checked == 1
    assert result.probes_checked == 1
    assert result.tolerated_probe_divergences == set()


def _pinned_with_float_error(diverging_model):
    """A ``run_symbolic_pinned`` stand-in: runs concretely, nudging float results
    under ``diverging_model``."""

    def fake(applier, arg_names, vals, max_pin_iters, pin_timeout, float_model):
        result = summarize_execution(applier, deepcopy(list(vals)), detach_path=False)
        if float_model == diverging_model:
            result.ret = nextafter(result.ret, inf)
        return result

    return fake


_ADD_FLOAT = CallSpec(float.__add__, "a + 0.1", ("a",), {}, 0)


def test_run_differential_runs_floats_under_each_model():
    result = run_differential(_ADD_FLOAT, [(0.2,)])
    assert result.divergence is None
    assert result.checked == 2


def test_run_differential_runs_complex_results_under_each_model():
    make_complex = CallSpec(complex, "complex(a, 1)", ("a",), {}, 0)
    result = run_differential(make_complex, [(2,)])
    assert result.divergence is None
    assert result.checked == 2


@pytest.mark.parametrize(
    "diverging_model,diverges",
    [(IEEE_FLOAT_MODEL, True), (REAL_FLOAT_MODEL, False)],
)
def test_run_differential_float_tolerance_by_model(
    monkeypatch, diverging_model, diverges
):
    from crosshair import behavior_compare

    monkeypatch.setattr(
        behavior_compare,
        "run_symbolic_pinned",
        _pinned_with_float_error(diverging_model),
    )
    result = run_differential(_ADD_FLOAT, [(0.2,)])
    assert (result.divergence is not None) == diverges


def test_run_differential_runs_floats_under_given_models_only(monkeypatch):
    from crosshair import behavior_compare

    monkeypatch.setattr(
        behavior_compare,
        "run_symbolic_pinned",
        _pinned_with_float_error(REAL_FLOAT_MODEL),
    )
    result = run_differential(_ADD_FLOAT, [(0.2,)], float_models=(IEEE_FLOAT_MODEL,))
    assert result.divergence is None
    assert result.checked == 1
