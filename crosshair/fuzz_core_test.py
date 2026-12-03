"""
Differential correctness test for CrossHair's symbolic operations.

For every builtin operation we draw concrete, valid inputs (typeshed-driven, from
``crosshair.inputgen``), pin a fresh symbolic value to each, run the SINGLE
operation symbolically, and assert the outcome -- return value, exception type,
and any in-place mutation -- matches running the same operation concretely.  When
the concrete result is a container, a second pinned run also probes the
*unrealized* symbolic result (iteration, repr, equality and arithmetic against
builtin containers, ...) and asserts it behaves like the concrete one.  When
floats are involved, the symbolic run happens once under each float model: IEEE
results must match exactly, and real-number results must match within a relative
tolerance.  A divergence is a soundness bug in CrossHair's model of that operation.

This is the thorough form of the support matrix's "black" check (see
``crosshair/tools/measure_support.py``): "black" detects the cheap proxy
(CrossHair falsely *confirms* that no input yields a known-reachable output);
this test catches *any* symbolic-vs-concrete divergence, including bogus
witnesses.

Deliberately NOT a wide fuzz: inputs are bounded and each is checked on a single
pinned execution path, so the suite is fast enough for CI.  Known soundness gaps
live in ``KNOWN_FAILURES`` and are xfail'd NON-strict (their reproduction varies
by Python version and solver timing -- see the note there); known probe
divergences live in ``KNOWN_PROBE_DIVERGENCES``, and known divergences under one
float model in ``KNOWN_FLOAT_MODEL_DIVERGENCES``.
"""

import sys
from collections import Counter

import pytest

pytest.importorskip("hypothesis")  # imported by crosshair.inputgen

import crosshair.core_and_libs  # noqa: F401  -- ensure patches/plugins load
from crosshair.behavior_compare import (
    REAL_FLOAT_MODEL,
    SkipReason,
    run_differential,
)
from crosshair.inputgen import catalog, inputs_for

# Inputs checked per operation (each pinned symbolic-vs-concrete).  Small for CI.
INPUTS_PER_OP = 3

# Per-input pin budget for the differential.  Deliberately small: an input that
# pins at all does so on the first iteration in well under a second, so the only
# effect of a larger budget is to slow the inputs that never pin (an op CrossHair
# can't model, or a value it can't match) -- pure waste in a CI gate that just
# needs one pinned path per op.  The thorough support measurement keeps the larger
# default (crosshair.behavior_compare).
PIN_ITERS = 12
PIN_TIMEOUT = 4.0

# Operations whose symbolic model diverges from concrete execution -- real
# soundness bugs surfaced by this test (forward-computation divergences; distinct
# from the support matrix's "black", which is *inverse*-search unsoundness).
# xfail'd NON-strict: which bugs reproduce varies by Python version (e.g.
# int.to_bytes args are optional only on 3.11+) and by solver timing, so a strict
# xfail would flake; run `pytest -rX crosshair/fuzz_core_test.py` to spot fixes
# (XPASS) and prune this list.
KNOWN_FAILURES = {
    "str.__format__": "format(symbolic_str) diverges from concrete",
    # Symbolic float arithmetic diverges from concrete.
    "float.__divmod__": "symbolic divmod(float, float) returns an int quotient instead of a float",
    "float.__mod__": "symbolic float % float diverges from concrete on extreme values",
    "float.__round__": "symbolic round(float, ndigits) overflows (int too large to convert to float)",
    # Methods added in newer Python versions, unmodeled on the symbolic type.
    "bytearray.resize": "[3.14+] resize() is new in 3.14 and unmodeled on SymbolicByteArray -> AttributeError",
    "bytearray.take_bytes": "[3.15+] take_bytes() is new in 3.15 and unmodeled on SymbolicByteArray -> AttributeError",
    # The differential pins each argument to its own symbolic proxy, so an aliased
    # `(x, x)` input becomes two distinct objects.
    "operator.is_": "symbolic `x is x` returns False (argument aliasing unmodeled)",
    "operator.is_not": "symbolic `x is not x` returns True (argument aliasing unmodeled)",
    # A C function rejects a symbolic value instead of realizing it.
    "marshal.dumps": "symbolic value reported unmarshallable (realizing changes refcount-dependent output)",
    "codecs.escape_encode": "symbolic bytes rejected (should realize first)",
    "heapq.heappush_max": "[3.14+] C helper rejects SymbolicList (should realize first)",
    "heapq.heappushpop_max": "[3.14+] C helper rejects SymbolicList (should realize first)",
    "decimal.IEEEContext": "[3.14+] symbolic int rejected by the C context helper",
    # Symbolic str operations diverge from concrete.
    "urllib.parse.unquote": "symbolic str percent-decoding diverges",
    "inspect.getblock": "symbolic source tokenization diverges (TypeError)",
    "urllib.parse.quote": "[3.10] CrossHairInternal: numeric op on symbolic while not tracing",
    "urllib.parse.quote_from_bytes": "[3.10] CrossHairInternal: numeric op on symbolic while not tracing",
    "urllib.parse.quote_plus": "[3.10] CrossHairInternal: numeric op on symbolic while not tracing",
    "urllib.parse.unquote_plus": "CrossHairInternal: numeric op on symbolic while not tracing",
    "urllib.parse.urlencode": "[3.10] CrossHairInternal: numeric op on symbolic while not tracing",
    "difflib.ndiff": "SymbolicBool leaks through __bool__ (TypeError in difflib.compare)",
    # seq * n nests n concatenations; large n exceeds the recursion limit.
    "list.__mul__": "symbolic list * large int raises RecursionError (Python 3.10-3.12)",
    "traceback.StackSummary.__mul__": "symbolic list * large int raises RecursionError (Python 3.10-3.12)",
}

# Container probes (see behavior_compare.probe_container_behavior) on which an
# op's unrealized result is known to diverge.  A divergence on any other probe
# fails the test; a divergence only on these xfails it.
KNOWN_PROBE_DIVERGENCES = {
    # The merged dict iterates in a solver-chosen order, not insertion order.
    "dict.__or__": frozenset({"iter", "reversed", "repr"}),
    # Symbolic sets don't reproduce CPython's hash-table iteration order.
    "frozenset.copy": frozenset({"repr"}),
    "frozenset.symmetric_difference": frozenset({"repr"}),
    "set.symmetric_difference": frozenset({"repr"}),
    "site.addusersitepackages": frozenset({"repr"}),
}

# Float models (see behavior_compare.run_differential) under which an op's result
# is known to diverge.  A divergence under any other model fails the test; a
# divergence only under these xfails it.
KNOWN_FLOAT_MODEL_DIVERGENCES = {
    # Exact reals don't absorb small values the way IEEE rounding does:
    # `(x - 0.5) + 0.5` is 0.0 under IEEE but stays x under reals.
    "statistics.median_grouped": frozenset({REAL_FLOAT_MODEL}),
}

# Divergences that surface only on Windows (issue #467, the Windows op triage).
# Scoped to win32 -- not folded into KNOWN_FAILURES -- so they don't muddy the
# Linux signal, where these ops pass (the Linux differential draws different
# inputs and/or these are genuinely platform-specific). xfail NON-strict like
# KNOWN_FAILURES; prune with `pytest -rX` on Windows as models catch up. These
# reproduce with AND without the CI rlimit budget, so they're real model gaps,
# not solver-budget artifacts.
WINDOWS_KNOWN_FAILURES = {
    # Windows-only C surface: symbolic int/handle rejected or wrong value returned.
    "msvcrt.SetErrorMode": "[win32] symbolic msvcrt.SetErrorMode returns the wrong mode",
    "msvcrt.open_osfhandle": "[win32] symbolic open_osfhandle raises TypeError vs concrete OSError",
    "ctypes.set_last_error": "[win32] symbolic ctypes.set_last_error returns 0, not the prior error",
    # os.*_handle_inheritable are Windows-only (operate on handles, not fds); the
    # symbolic int isn't realized before the C helper, same as waitstatus below.
    "os.get_handle_inheritable": "[win32] symbolic int rejected by the C helper ('an integer is required')",
    "os.set_handle_inheritable": "[win32] symbolic int rejected by the C helper ('an integer is required')",
    # Platform-divergent ops (behave differently / only on Windows).
    "select.select": "[win32] select() rejects non-socket fds (WinError 10038); symbolic raises TypeError",
    "os.waitstatus_to_exitcode": "symbolic int rejected by the C helper ('an integer is required')",
    # Cross-platform ops that only DIVERGE on Windows here (pass on Linux CI).
    "operator.pow": "[win32] symbolic pow() of large ints returns None (unmodeled)",
    "operator.ipow": "[win32] symbolic ipow() of large ints returns None (unmodeled)",
    "statistics.linear_regression": "[win32] symbolic float arithmetic diverges (last-ULP)",
}

# Ops SKIPPED (not xfail'd) on Windows: these CRASH the interpreter/worker, so an
# xfail is unsafe -- they must not run at all. Keyed by module prefix so sibling
# ops can't flake in. NOT fuzzable value functions in any case.
#   - turtle.*: drives a live Tk canvas; raises CrossHairInternal / a Tcl error
#     or crashes the xdist worker (turtle.pencolor).
#   - msilib.*: Windows-only native MSI library (removed in 3.13, PEP 594); the
#     C functions access-violate on fuzzed args (msilib.CreateRecord). Only
#     reachable on the <3.13 Windows job; on 3.13 the module is gone.
WINDOWS_SKIP_PREFIXES = {
    "turtle.": "windows: turtle drives a live Tk canvas (crashes/diverges; not fuzzable)",
    "msilib.": "windows: msilib native calls access-violate on fuzzed args (crash)",
}


def _windows_skip_reason(seedkey):
    if sys.platform == "win32":
        for prefix, reason in WINDOWS_SKIP_PREFIXES.items():
            if seedkey.startswith(prefix):
                return reason
    return None


def _check(label, op, record_property):
    """Assert symbolic == concrete across this op's valid inputs, for EVERY overload
    shape it offers.  An op whose overloads differ in argument count needs one drive
    per shape (`pow(base, exp)` is a different code path from
    `pow(base, exp, mod)`), and the interesting behavior often lives outside the
    primary sig.  Records the checked, probed, and per-reason skipped counts with
    ``record_property``, whether the op passes, skips, or diverges."""
    checked = 0
    probes_checked = 0
    skipped: Counter = Counter()
    tolerated: set = set()
    tolerated_float_models: set = set()
    try:
        for call in op.drives():
            inputs = inputs_for(call, k=INPUTS_PER_OP, seedkey=op.seedkey)
            result = run_differential(
                call,
                inputs,
                max_pin_iters=PIN_ITERS,
                pin_timeout=PIN_TIMEOUT,
                tolerated_probes=KNOWN_PROBE_DIVERGENCES.get(op.seedkey, frozenset()),
                tolerated_float_models=KNOWN_FLOAT_MODEL_DIVERGENCES.get(
                    op.seedkey, frozenset()
                ),
            )
            checked += result.checked
            probes_checked += result.probes_checked
            skipped += result.skipped
            tolerated |= result.tolerated_probe_divergences
            tolerated_float_models |= result.tolerated_float_model_divergences
            assert result.divergence is None, (
                f"{label} diverges on `{call.expr}` {result.divergence.describe()}"
            )
        if tolerated:
            pytest.xfail(f"known probe divergence on: {sorted(tolerated)}")
        if tolerated_float_models:
            models = sorted(m.symbolic_type.__name__ for m in tolerated_float_models)
            pytest.xfail(f"known divergence under float models: {models}")
        if checked == 0:
            pytest.skip(f"no drivable inputs for {label}")
    finally:
        record_property("differential_checked", checked)
        record_property("differential_probes_checked", probes_checked)
        for reason in SkipReason:
            record_property(f"differential_{reason.value}", skipped[reason])


def _op_marks(op):
    """Marks for one catalogued op.  Skip what we can't/shouldn't fuzz -- out of
    scope (OS handle), a probe hazard (blocks/crashes), a side effect (real I/O),
    or an op whose output isn't a comparable value function (order/identity/
    reflection) -- and xfail known soundness gaps.  The skip reasons come straight
    off the catalog's classification (crosshair.inputgen), the same fields the
    support map reads.  The whole surface -- builtin AND stdlib -- is a gate: a
    divergence on any catalogued op is a soundness bug, so it either fails the
    suite or is enumerated (with its root cause) in ``KNOWN_FAILURES``."""
    marks = []
    if op.out_of_scope:
        marks.append(pytest.mark.skip(reason=f"out of scope: {op.out_of_scope}"))
    elif op.no_inputs:
        marks.append(pytest.mark.skip(reason=f"no inputs: {op.no_inputs}"))
    elif op.probe_hazard:
        marks.append(pytest.mark.skip(reason=f"probe hazard: {op.probe_hazard}"))
    elif op.side_effect:
        marks.append(pytest.mark.skip(reason=f"side effect: {op.side_effect}"))
    elif op.not_value_function:
        marks.append(
            pytest.mark.skip(reason=f"not a value function: {op.not_value_function}")
        )
    elif _windows_skip_reason(op.seedkey) is not None:
        marks.append(pytest.mark.skip(reason=_windows_skip_reason(op.seedkey)))
    elif op.seedkey in KNOWN_FAILURES:
        marks.append(pytest.mark.xfail(reason=KNOWN_FAILURES[op.seedkey], strict=False))
    elif sys.platform == "win32" and op.seedkey in WINDOWS_KNOWN_FAILURES:
        marks.append(
            pytest.mark.xfail(reason=WINDOWS_KNOWN_FAILURES[op.seedkey], strict=False)
        )
    return marks


# Enumerate the ONE canonical surface (crosshair.inputgen.catalog) -- the same set
# the support map measures, so the test and the map can't drift.  Static
# classification only (probe=False): fast, and complete here since this pure
# surface reaches for no live-probed side effects.  Keyed by the rendered key; the
# test looks the Operation back up, so params stay picklable (xdist-safe).
_CATALOG = {
    op.key: op
    for op in catalog(probe=False)
    if op.call is not None and not op.no_inputs
}


def _catalog_params():
    # sorted() so collection order is deterministic across processes. catalog()'s
    # yield order isn't stable process-to-process (it iterates object-keyed
    # collections whose order depends on address/ASLR), and pytest-xdist aborts
    # the run if its workers collect tests in different orders. Parametrization
    # order has no bearing on outcomes (each op is checked independently).
    for key in sorted(_CATALOG):
        yield pytest.param(key, id=key, marks=_op_marks(_CATALOG[key]))


@pytest.mark.parametrize("key", list(_catalog_params()))
def test_op(key, record_property):
    """Symbolic-vs-concrete differential for one catalogued operation."""
    _check(key, _CATALOG[key], record_property)


@pytest.mark.parametrize("checked", [0, 2])
def test_input_counts_reported_even_when_skipped(monkeypatch, checked):
    from types import SimpleNamespace

    from crosshair import behavior_compare

    call = SimpleNamespace(expr="a", arg_names=("a",))
    op = SimpleNamespace(drives=lambda: [call, call], seedkey="counts")
    monkeypatch.setattr(__name__ + ".inputs_for", lambda *args, **kw: [])
    monkeypatch.setattr(
        __name__ + ".run_differential",
        lambda *args, **kw: behavior_compare.DiffResult(
            checked,
            None,
            Counter({SkipReason.UNSUPPORTED: 3, SkipReason.UNPINNED: 4}),
            probes_checked=checked,
        ),
    )
    properties = {}
    if checked:
        _check("counts", op, properties.__setitem__)
    else:
        with pytest.raises(pytest.skip.Exception):
            _check("counts", op, properties.__setitem__)
    assert properties == {
        "differential_checked": checked * 2,
        "differential_probes_checked": checked * 2,
        "differential_unpinned": 8,
        "differential_unsupported": 6,
        "differential_errored": 0,
        "differential_nondeterministic": 0,
        "differential_opaque": 0,
    }
