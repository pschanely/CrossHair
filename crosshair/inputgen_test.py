"""Tests for crosshair.inputgen -- the operation catalog and input generation."""

import array
import ast
import datetime
import fractions
import gettext
import importlib
import multiprocessing
import os
import re
import signal
import subprocess
import sys
import tempfile
import textwrap
from fractions import Fraction
from statistics import NormalDist

import pytest

pytest.importorskip("hypothesis")  # imported by crosshair.inputgen

from crosshair.inputgen import (
    _OS_HANDLE_PARAMS,
    GLOBAL_STATE_OVERRIDES,
    NOT_VALUE_FUNCTION,
    SIDE_EFFECT_OVERRIDES,
    Arg,
    _callable_choices,
    _candidate_sigs,
    _func_candidate_sigs,
    _literal_const,
    _literal_values,
    _map_ann,
    _method_owner,
    _shapes,
    _sig_for,
    _Unsupported,
    call_expr,
    can_synthesize_inputs,
    catalog,
    catalog_modules,
    documented_stdlib_modules,
    func_call,
    inputs_for,
    op_call,
    op_shapes,
    valid_inputs,
)


@pytest.fixture(scope="module")
def catalog_ops():
    return {op.key: op for op in catalog(probe=False)}


def test_catalog_surface_is_documented_only():
    """The exclusion-model surface enumerates DOCUMENTED stdlib modules only.  Two
    guards on the derivation: every enumerated module's top-level name is documented
    (catches a denylist/extra-module slip), and the undocumented internals that used
    to leak onto hand-maintained inclusion lists stay OFF -- they have no stable
    public contract to differentially test against."""
    documented = documented_stdlib_modules()
    surface = set(catalog_modules())
    tops = {m.split(".")[0] for m in surface}
    undocumented = sorted(t for t in tops if t not in documented)
    assert not undocumented, f"undocumented modules on the surface: {undocumented!r}"
    for internal in (
        "sre_parse",
        "sre_compile",
        "opcode",
        "nturl2path",
        "genericpath",
        "posixpath",
        "ntpath",
        "antigravity",
        "this",
    ):
        assert internal not in tops, f"{internal} is undocumented; keep it off surface"
    for public in ("math", "json", "stat", "os"):  # sanity: documented ones present
        assert public in tops, f"expected documented module {public} on the surface"


@pytest.mark.parametrize(
    "annotation, message",
    [
        ("Optional[bool]", "union"),
        ("Union[int, None]", "union"),
        ("Optional[NotSupported]", "union"),
        ("Optional[None]", "union"),
        ("Union[NotSupported]", "union"),
        ("Optional[()]", "Optional"),
        ("Optional[int, Callable[[int], bool]]", "Optional"),
    ],
)
def test_typing_unions_do_not_admit_non_callable_arguments(annotation, message):
    node = ast.parse(annotation, mode="eval").body

    with pytest.raises(_Unsupported, match=message):
        _map_ann(node, {})


@pytest.mark.parametrize(
    "annotation",
    [
        "Optional[Callable[[int], bool]]",
        "Union[Callable[[int], bool], None]",
    ],
)
def test_typing_unions_admit_optional_callable_arguments(annotation):
    node = ast.parse(annotation, mode="eval").body

    assert _map_ann(node, {}) == "Callable[[int], bool]"


@pytest.mark.parametrize(
    "annotation, expected",
    [
        ("int | None", "int"),
        ("int | Callable[[int], bool]", "int"),
        ("Callable[[int], bool] | int", "Callable[[int], bool]"),
        ("Callable[[int], bool] | None", "Callable[[int], bool]"),
        ("None | Callable[[int], bool]", "Callable[[int], bool]"),
        ("Callable[[int], bytes] | int", "int"),
        (
            "Union[int, Callable[[int], bool], None]",
            "Callable[[int], bool]",
        ),
        (
            "typing.Union[int, typing.Callable[[int], bool], None]",
            "Callable[[int], bool]",
        ),
        (
            "Callable[[int], bytes] | Callable[[int], int]",
            "Callable[[int], int]",
        ),
        (
            "Union[int, Optional[Callable[[int], bool]]]",
            "Callable[[int], bool]",
        ),
        ("int | (Callable[[int], bool] | None)", "int"),
    ],
)
def test_union_annotation_mapping_preserves_syntax_policies(annotation, expected):
    node = ast.parse(annotation, mode="eval").body

    assert _map_ann(node, {}) == expected


@pytest.mark.parametrize(
    "annotation, message",
    [
        ("Optional[Callable[[int], bytes]]", "union"),
        ("Callable[[int], bytes] | None", "union"),
        ("Union[int, Callable[[int], bytes]]", "union"),
    ],
)
def test_union_annotations_without_supported_callable_remain_unsupported(
    annotation, message
):
    node = ast.parse(annotation, mode="eval").body

    with pytest.raises(_Unsupported, match=message):
        _map_ann(node, {})


def test_unresolved_non_callable_annotation_does_not_look_like_a_callable():
    assert _callable_choices("UnknownAnnotation") is None


def test_unresolved_annotation_keeps_dis_code_info_drivable():
    call = func_call("dis", "code_info")

    assert call is not None
    assert call.arg_names == ("x",)
    assert call.signature == (None, "dis", "code_info")


def test_dis_stack_effect_jump_shape_is_synthesizable():
    call = func_call("dis", "stack_effect", 1)
    if call is None:
        pytest.skip("typeshed does not expose this optional shape")

    assert call.signature == (None, "dis", "stack_effect")
    assert can_synthesize_inputs(call)


def test_reexported_function_generates_inputs_from_its_catalog_signature():
    call = func_call("builtins", "open")
    assert call is not None
    assert call.fn.__module__ != "builtins"

    assert call.signature == (None, "builtins", "open")
    assert can_synthesize_inputs(call)
    assert inputs_for(call, k=1)


@pytest.mark.parametrize(
    "typ,method,module",
    [(bool, "__add__", "builtins"), (array.array, "__str__", "array")],
)
def test_method_call_generates_receivers_of_its_own_type(typ, method, module):
    call = op_call(typ, method, module)
    assert call is not None
    assert call.signature == (typ, module, method)
    receivers = [t[0] for t in inputs_for(call, k=3)]
    assert receivers and all(type(r) is typ for r in receivers)


@pytest.mark.parametrize(
    "typ,method,expr_prefix",
    [
        (dict, "fromkeys", "_cls.fromkeys(iterable"),
        (str, "maketrans", "_cls.maketrans(x"),
        (re.RegexFlag, "from_bytes", "_cls.from_bytes(bytes"),
    ],
)
def test_class_bound_method_is_called_on_its_class(typ, method, expr_prefix):
    call = op_call(typ, method, typ.__module__)
    assert call is not None
    assert call.expr.startswith(expr_prefix)
    assert "a" not in call.arg_names
    inputs = inputs_for(call, k=2)
    assert inputs
    call.invoke(inputs[0])


def test_class_bound_method_without_arguments_is_not_driven():
    assert op_call(datetime.datetime, "now", "datetime") is None


def test_inherited_method_of_an_unconstructable_type_has_no_inputs():
    call = op_call(re.RegexFlag, "__add__", "re")
    assert call is not None
    assert not can_synthesize_inputs(call)


@pytest.mark.parametrize(
    "call,expect_expr",
    [
        (lambda: func_call("os", "listdir"), "_fn(path)"),
        (lambda: op_call(list, "sort"), "a.sort()"),
        (lambda: func_call("heapq", "nlargest"), "_fn(n, iterable)"),
        (
            lambda: func_call("functools", "reduce"),
            "_fn(lambda left, right: left + right, iterable, initial)",
        ),
        (lambda: func_call("builtins", "sorted"), "_fn(iterable)"),
    ],
    ids=["os.listdir", "list.sort", "heapq.nlargest", "functools.reduce", "sorted"],
)
def test_primary_shape(call, expect_expr):
    spec = call()
    assert spec is not None and spec.expr == expect_expr


def test_varargs_expansion_is_primary_when_required_args_are_all_callables():
    overload = ast.parse(
        "def f(func: Callable[[int], int], *values: int) -> int: ..."
    ).body[0]
    primary = _shapes([overload], {}, "builtins", False)[0]
    assert primary.arg_names == ("values",)


@pytest.mark.parametrize(
    "annotation,expect_sources",
    [
        ("Callable[[object], bool]", ["bool"]),
        ("Callable[[object], object]", ["lambda value: value", "bool", "str"]),
        ("Callable[[int], bytes]", []),
        (
            "Callable[[int], int]",
            ["abs", "lambda value: -value", "lambda value: value", "bool"],
        ),
    ],
)
def test_callable_choices_accept_the_parameters_and_return_the_result(
    annotation, expect_sources
):
    choices = _callable_choices(annotation)
    assert [choice.source for choice in choices] == expect_sources


def test_callback_object_parameters_are_not_mapped_to_int():
    node = ast.parse("Callable[[Any], bool]", mode="eval").body
    assert _map_ann(node, {}) == "Callable[[object], bool]"


def test_private_callable_parameters_are_left_out():
    shapes = _candidate_sigs(fractions.Fraction, "__int__", "fractions")
    assert not any(shape.has_fixed_callable for shape in shapes)


def test_callable_slots_share_a_choice_rather_than_multiplying():
    assert len(_func_candidate_sigs("json", "loads")) < 10


def test_callable_choices_keep_distinct_shape_identities():
    shapes = _func_candidate_sigs("builtins", "sorted")
    keyed = [
        shape
        for shape in shapes
        if shape.has_fixed_callable and shape.arg_names == ("iterable", "reverse")
    ]
    assert len(keyed) == len({shape.identity for shape in keyed}) > 1
    assert len({shape.call_form for shape in keyed}) == 1


def test_every_callable_parameter_is_fixed_within_a_shape():
    for module, name in (
        ("builtins", "sorted"),
        ("functools", "reduce"),
        ("heapq", "nlargest"),
    ):
        callable_args = [
            arg
            for shape in _func_candidate_sigs(module, name)
            for variant in shape.variants
            for arg in variant
            if arg.annotation.startswith("Callable[")
        ]
        assert callable_args
        assert all(arg.fixed_callable is not None for arg in callable_args)


def test_callable_only_required_shape_does_not_hide_heapq_merge_inputs():
    call = func_call("heapq", "merge")

    assert call is not None
    assert call.arg_names == ("iterables",)
    assert call.expr == "_fn(iterables)"


def test_pydoc_pager_aliases_are_classified_as_side_effects(catalog_ops):
    for key in ("pydoc.pipe_pager", "pydoc.tempfile_pager"):
        assert key in SIDE_EFFECT_OVERRIDES
        if key in catalog_ops:
            op = catalog_ops[key]
            assert (
                op.no_inputs
                or op.out_of_scope
                or op.probe_hazard
                or op.side_effect == SIDE_EFFECT_OVERRIDES[key]
            )


def test_turtle_gui_operations_are_probe_hazards(catalog_ops):
    operations = [
        op
        for op in catalog_ops.values()
        if op.seedkey.startswith("turtle.")
        and op.seedkey != "turtle.Vec2D"
        and not op.seedkey.startswith("turtle.Vec2D.")
        and op.call is not None
        and not op.no_inputs
        and not op.out_of_scope
    ]

    if not operations:
        pytest.skip("this interpreter has no drivable turtle operations")
    assert all(
        op.probe_hazard == "uses the Tk turtle GUI (blocks in headless probes)"
        for op in operations
    )


def test_fileinput_input_is_not_fuzzed(catalog_ops):
    op = catalog_ops["fileinput.input"]
    assert op.side_effect == GLOBAL_STATE_OVERRIDES["fileinput.input"]


@pytest.mark.parametrize(
    "key", ("signal.alarm", "signal.setitimer", "signal.siginterrupt")
)
def test_signal_configuration_mutators_are_not_fuzzed(catalog_ops, key):
    if key not in catalog_ops:
        pytest.skip(f"{key} is not available on this platform")
    op = catalog_ops[key]
    assert op.side_effect == GLOBAL_STATE_OVERRIDES[key]


@pytest.mark.parametrize("key", ("ctypes.set_last_error", "msvcrt.SetErrorMode"))
def test_windows_state_mutators_are_not_fuzzed(catalog_ops, key):
    if key not in catalog_ops:
        pytest.skip(f"{key} is not available on this platform")
    op = catalog_ops[key]
    assert op.side_effect == GLOBAL_STATE_OVERRIDES[key]


@pytest.mark.parametrize(
    "key",
    (
        "msvcrt.open_osfhandle",
        "os.get_handle_inheritable",
        "os.set_handle_inheritable",
    ),
)
def test_windows_handle_operations_are_out_of_scope(catalog_ops, key):
    if key not in catalog_ops:
        pytest.skip(f"{key} is not available on this platform")
    assert catalog_ops[key].out_of_scope == _OS_HANDLE_PARAMS["handle"]


def test_winreg_operations_are_side_effects(catalog_ops):
    operations = [
        op
        for op in catalog_ops.values()
        if op.seedkey.startswith("winreg.")
        and op.seedkey != "winreg.ExpandEnvironmentStrings"
        and op.call is not None
        and not op.no_inputs
        and not op.out_of_scope
    ]

    if not operations:
        pytest.skip("this platform has no drivable winreg operations")
    for op in operations:
        assert op.side_effect == SIDE_EFFECT_OVERRIDES.get(op.seedkey)


@pytest.mark.parametrize(
    "key",
    ("decimal.setcontext", "pydoc.plain_pager", "pydoc.tty_pager"),
)
def test_state_and_terminal_operations_are_not_fuzzed(catalog_ops, key):
    if key not in catalog_ops:
        pytest.skip(f"{key} is not available on this Python version")
    op = catalog_ops[key]
    assert op.side_effect or op.probe_hazard


def test_difflib_ndiff_is_not_fuzzed_as_a_value_function():
    assert NOT_VALUE_FUNCTION["difflib.ndiff"]


# The sweep runs in ONE clean subprocess, not in pytest's process: it runs ops
# concretely with the auditwall engaged, and pytest's multithreading + its
# breakpoint/capture hooks would perturb that (and ops like builtins.breakpoint).
# Within that subprocess it probes each op IN-PROCESS (probe_side_effect, no per-op
# fork) -- ~40x faster than isolating every op.  The surface is vetted, so we don't
# expect a hang/crash; if one slips in it wedges or kills the sweep rather than
# being caught-and-named, and the caller falls back to the isolated probe to debug.
#
# Everything crosses back to the parent via FILES, not pipes: the heartbeat file
# (argv[1]) names the in-flight op, the offenders file (argv[2]) collects results.
# A pipe would let a stray grandchild hold its write-end open and wedge the parent's
# drain read past the kill -- turning a 5-min named timeout into a 6h CI ceiling.
# Some hangs (e.g. aifc.open) don't even yield to an in-process SIGALRM, so the
# parent's process-group kill is the only reliable backstop; files survive it.
_SWEEP = textwrap.dedent("""
    import sys, time
    from crosshair.inputgen import catalog, probe_side_effect
    heartbeat, offenders = sys.argv[1], sys.argv[2]
    # Skip what the sweep never runs forward: undrivable, no synthesizable inputs,
    # or already excluded as out-of-scope / a side effect / a probe hazard.
    # not_value_function ops ARE run (measured, black-suppressed), so they stay in.
    ops = [op for op in catalog(probe=False)
           if not (op.call is None or op.out_of_scope or op.no_inputs
                   or op.side_effect or op.probe_hazard)]
    total = len(ops)
    start = time.time()
    bad = []
    for i, op in enumerate(ops, 1):
        # Heartbeat to a file BEFORE probing, flushed: since ops run in-process, a
        # blocking/crashing op wedges or kills the whole sweep -- so the last line
        # names the culprit and survives a hard process-group kill of the child.
        with open(heartbeat, "w") as fh:
            fh.write(f"{i}/{total} {time.time()-start:.0f}s {op.key}\\n")
        for call in op.drives():
            reason = probe_side_effect(call, seedkey=None)
            if reason is not None:
                bad.append(f"{op.key} [{call.expr}]: {reason}")
                break
    with open(offenders, "w") as fh:
        fh.write("\\n".join(bad))
    """)


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="probe_side_effect_isolated relies on a fork context (absent on Windows). "
    "The Windows-only op surface (msvcrt/winreg/winsound) still needs this guard via "
    "a fork-free probe -- deferred with the Windows op triage.",
)
def test_uncategorized_ops_probe_cleanly():
    """One-sided guard on the classification exclusion lists.

    Every op the concrete support sweep runs forward -- i.e. every drivable op we
    DON'T already classify away -- must run under the side-effect probe cleanly, in
    each of its call shapes:
    without blocking, crashing the interpreter, or reaching for I/O.  A non-clean
    result names an op the sweep would run for real (wedging a worker, or doing
    actual I/O), so it must be categorized:

    * a blocking / crashing op -> ``PROBE_HAZARD_OVERRIDES``
    * an I/O op                -> ``SIDE_EFFECT_OVERRIDES``
    * an OS-handle op          -> ``_OS_HANDLE_PARAMS`` (out_of_scope)

    Deliberately one-sided: already-excluded ops are NOT re-checked (an
    input-dependent hang would only flake, and they already read as grey TODO cells
    on the support grid).  We assert only that nothing NEW slips through
    uncategorized -- which is what a Python / typeshed bump can introduce.

    Per-platform: this sweep only sees the surface of the interpreter it runs on --
    a module enumerates its ops only where it imports (winreg / winsound / msvcrt on
    Windows; os.lchmod / chflags on macOS/BSD).  Run it on each major platform; a
    new offender goes into the SAME tables as everything else.  Today the known
    off-Linux entrypoints are HAND-classified (the Linux sweep can't run them), so
    on a fresh platform expect this to name any we mis-judged -- fix the table, same
    workflow as a version bump.

    Fast path: ops are probed IN-PROCESS with the auditwall (no per-op fork), which
    detects an I/O offender directly (~20s for the whole surface).  A hang or crash
    is NOT expected on this vetted surface; if one occurs it wedges or kills the
    sweep instead of being caught-and-named, and the heartbeat file plus
    ``probe_side_effect_isolated`` (per-op fork isolation) pin it for debugging.
    """

    def _read(path: str) -> str:
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                return fh.read().strip()
        except OSError:
            return ""

    with tempfile.TemporaryDirectory() as tmp:
        heartbeat = os.path.join(tmp, "heartbeat")
        offenders_path = os.path.join(tmp, "offenders")
        # start_new_session=True puts the child in its own process group so a hang can
        # be killed group-wide (child + any stray grandchild).  stdout/stderr go to
        # DEVNULL -- all diagnostics travel through files, so no inherited pipe can
        # hold the parent hostage past the kill (the bug that turned a hang into a 6h
        # CI ceiling).  A blocked op that ignores SIGALRM still dies to the group kill.
        proc = subprocess.Popen(
            [sys.executable, "-c", _SWEEP, heartbeat, offenders_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            proc.wait(timeout=300)
        except subprocess.TimeoutExpired:
            # The in-process sweep takes ~20s; a 300s overrun means an op BLOCKED.
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait()
            raise AssertionError(
                "op probe sweep timed out (an op blocked in-process); the heartbeat "
                "below names the in-flight op. Confirm with probe_side_effect_"
                "isolated, then add it to PROBE_HAZARD_OVERRIDES:\n  "
                + (_read(heartbeat) or "(no heartbeat written)")
            )
        offenders_text = _read(offenders_path)
        last_heartbeat = _read(heartbeat)

    offenders = [line for line in offenders_text.splitlines() if line.strip()]
    detail = "\n  ".join(offenders)
    if proc.returncode != 0:
        # The sweep process died -- an op crashed the interpreter (the auditwall
        # can't isolate that in-process).  The heartbeat names the in-flight op.
        detail += (
            f"\n[sweep exited {proc.returncode}: an op crashed the interpreter; the "
            "heartbeat names the in-flight op -- confirm with "
            f"probe_side_effect_isolated]\n  {last_heartbeat}"
        )
    assert proc.returncode == 0 and not offenders, (
        "uncategorized ops don't probe cleanly (I/O side effect, or a hang/crash); "
        "categorize them so the concrete sweep skips them:\n  " + detail
    )


# Receivers typeshed doesn't name `self`: fractions.pyi writes its operators as
# `def __add__(a, b: int | Fraction)`, so a name-based receiver rule reads `a` as an
# unannotated argument and discards the whole operator surface.


@pytest.mark.parametrize(
    "typ,method,module,expr",
    [
        (Fraction, "__neg__", "fractions", "-a"),
        (Fraction, "__add__", "fractions", "a + b"),
        (Fraction, "__mod__", "fractions", "a % b"),
        (NormalDist, "__mul__", "statistics", "a * x2"),
    ],
)
def test_ops_with_unconventional_receivers_resolve(typ, method, module, expr):
    call = op_call(typ, method, module)
    assert call is not None, f"{typ.__name__}.{method} resolved no signature"
    assert call.expr == expr


def test_free_function_parameter_named_cls_is_not_dropped():
    """In builtins.issubclass(cls, class_or_tuple), `cls` is an argument."""
    call = func_call("builtins", "issubclass")
    assert call is not None
    assert call.arg_names == ("cls", "class_or_tuple")


def test_undrivable_zero_arg_call_is_not_synthesized():
    """functools.total_ordering(cls) takes a required argument, so a zero-arg
    candidate would only raise; it reports as undrivable instead."""
    assert func_call("functools", "total_ordering") is None


# Correlated CUSTOM_INPUTS: the transforming regime should dominate, while the
# blend still leaves some plain no-op draws.


def _fraction(tuples, predicate):
    ok = sum(1 for t in tuples if predicate(t))
    return ok / len(tuples) if tuples else 0.0


def test_replace_inputs_mostly_match():
    # `old` is usually an actual substring of the receiver, so replace transforms.
    tuples = valid_inputs(str.replace, k=40, seed=3, seedkey="str.replace")
    assert tuples
    assert _fraction(tuples, lambda t: len(t) >= 2 and t[1] in t[0]) >= 0.6


def test_pad_inputs_mostly_widen():
    # width is usually greater than len(receiver), so ljust actually pads.
    tuples = valid_inputs(str.ljust, k=40, seed=3, seedkey="str.ljust")
    assert tuples
    assert _fraction(tuples, lambda t: len(t) >= 2 and t[1] > len(t[0])) >= 0.6


def test_strip_inputs_mostly_trim():
    # the receiver usually carries surrounding whitespace, so strip() changes it.
    tuples = valid_inputs(str.strip, k=40, seed=3, seedkey="str.strip")
    assert tuples
    assert _fraction(tuples, lambda t: t[0].strip() != t[0]) >= 0.6


@pytest.mark.parametrize(
    "module,func",
    [
        ("inspect", "isclass"),
        ("inspect", "ismethod"),
        ("inspect", "isgeneratorfunction"),
        ("builtins", "callable"),
        ("dataclasses", "is_dataclass"),
        ("typing", "get_args"),
    ],
)
def test_kind_test_inputs_give_truthy_outputs(module, func):
    fn = getattr(importlib.import_module(module), func)
    tuples = valid_inputs(fn, k=10, seed=3, seedkey=f"{module}.{func}")
    assert tuples
    assert all(fn(*t) for t in tuples)
    assert func_call(module, func) is not None
    assert [
        a.annotation for a in _func_candidate_sigs(module, func)[0].variants[0]
    ] == ["object"]


def test_blend_keeps_some_plain_draws():
    # the blend keeps some plain no-op draws (doesn't fully replace independent fuzz)
    tuples = valid_inputs(str.replace, k=60, seed=7, seedkey="str.replace")
    assert _fraction(tuples, lambda t: len(t) >= 2 and t[1] not in t[0]) > 0.0


def test_custom_inputs_ignored_without_seedkey():
    # A caller that omits the seedkey (patch_equivalence_test) gets plain fuzzing,
    # unchanged by the override -- so those clients are unaffected.
    with_key = valid_inputs(str.replace, k=40, seed=1, seedkey="str.replace")
    without_key = valid_inputs(str.replace, k=40, seed=1)
    match = lambda t: len(t) >= 2 and t[1] in t[0]  # noqa: E731
    assert _fraction(with_key, match) > _fraction(without_key, match)


@pytest.mark.parametrize(
    "fn,seedkey",
    [(bytes.replace, "bytes.replace"), (bytearray.replace, "bytearray.replace")],
)
def test_bytes_replace_inputs_mostly_match(fn, seedkey):
    # the byte-string variants correlate the needle the same way str does.
    tuples = valid_inputs(fn, k=40, seed=3, seedkey=seedkey)
    assert tuples
    assert _fraction(tuples, lambda t: len(t) >= 2 and t[1] in t[0]) >= 0.6


@pytest.mark.parametrize(
    "fn,seedkey", [(bytes.strip, "bytes.strip"), (bytearray.strip, "bytearray.strip")]
)
def test_bytes_strip_inputs_mostly_trim_and_keep_type(fn, seedkey):
    # the receiver carries surrounding whitespace AND keeps its type (a bytearray
    # receiver must not silently become bytes, or the method dispatches wrong).
    tuples = valid_inputs(fn, k=40, seed=3, seedkey=seedkey)
    assert tuples
    recv_type = type(tuples[0][0])
    assert all(isinstance(t[0], recv_type) for t in tuples)
    assert _fraction(tuples, lambda t: bytes(t[0]).strip() != bytes(t[0])) >= 0.6


# Call shapes: an op is driven once per shape, so behavior in a non-primary overload
# (pow's 2-arg form) or behind a defaulted argument (subn's ``count``) isn't hidden.


def test_shapes_list_primary_first():
    # pow's primary shape is the 3-argument (base, exp, mod) form; the 2-argument
    # shape carries the float/complex bases and the negative-exponent Literals.
    assert [len(s.key) for s in _func_candidate_sigs("builtins", "pow")] == [3, 2]


def test_optional_positional_arg_gets_a_maximal_shape():
    # str.center(width, fillchar=' '): the required shape passes only ``width``; the
    # maximal shape also fills the defaulted ``fillchar`` (positionally).
    shapes = _candidate_sigs(str, "center")
    assert [s.arg_names for s in shapes] == [("width",), ("width", "fillchar")]


def test_keyword_only_arg_is_rendered_by_keyword():
    # int.to_bytes(length, byteorder, *, signed=False): the optional keyword-only
    # ``signed`` is filled as ``signed=signed`` in the maximal shape.
    call = op_call(int, "to_bytes", "builtins", 1)
    assert call is not None and call.expr.endswith("signed=signed)")


@pytest.mark.parametrize(
    "shape,expect_expr",
    [(0, "_fn(base, exp, mod)"), (1, "_fn(base, exp)")],
)
def test_func_call_builds_the_requested_shape(shape, expect_expr):
    call = func_call("builtins", "pow", shape)
    assert call is not None and call.expr == expect_expr


def test_required_callable_is_baked_into_reduce_call():
    shapes = _func_candidate_sigs("functools", "reduce")
    calls = [func_call("functools", "reduce", i) for i in range(len(shapes))]
    call = next(
        call
        for call in calls
        if call is not None
        and call.arg_names == ("iterable",)
        and "lambda left, right: left + right" in call.expr
    )
    assert call.expr == "_fn(lambda left, right: left + right, iterable)"
    assert call.signature == (None, "functools", "reduce")
    assert call.invoke(([1, 2, 3],)) == 6
    assert inputs_for(call, k=3, seedkey="functools.reduce")


@pytest.mark.parametrize(
    "key,expr,args,result",
    [
        ("builtins.filter", "list(_fn(abs, iterable))", ([0, -2, 3],), [-2, 3]),
        ("builtins.enumerate", "list(_fn(iterable))", ([7],), [(0, 7)]),
        ("itertools.pairwise", "list(_fn(iterable))", ([1, 2, 3],), [(1, 2), (2, 3)]),
    ],
)
def test_catalog_drives_iterator_class_constructors(
    catalog_ops, key, expr, args, result
):
    op = catalog_ops[key]
    assert op.drivable and op.call is not None
    assert op.call.expr == expr
    assert op.call.invoke(args) == result
    assert inputs_for(op.call, k=3, seedkey=op.seedkey)


def test_catalog_lists_only_iterator_classes_as_functions(catalog_ops):
    assert "itertools.chain" in catalog_ops
    assert "builtins.range" not in catalog_ops
    assert "builtins.int" not in catalog_ops


def test_optional_callable_is_baked_into_sorted_key_call():
    shapes = _func_candidate_sigs("builtins", "sorted")
    keyed_calls = []
    for i in range(len(shapes)):
        call = func_call("builtins", "sorted", i)
        if (
            call is not None
            and call.arg_names == ("iterable", "reverse")
            and "key=abs" in call.expr
        ):
            keyed_calls.append(call)
    assert keyed_calls
    call = keyed_calls[0]
    assert call.invoke(([-3, 1, 2], False)) == [1, 2, -3]
    assert call.signature == (None, "builtins", "sorted")


@pytest.mark.parametrize("func", ("nlargest", "nsmallest"))
def test_heapq_callable_inputs_select_a_nonempty_prefix(func):
    fn = getattr(importlib.import_module("heapq"), func)
    tuples = valid_inputs(fn, k=8, seed=3, seedkey=f"heapq.{func}")
    assert tuples
    assert all(
        n > 0 and len(values) > n and values[0] < 0 < values[1] for n, values in tuples
    )
    reverse = func == "nlargest"
    assert all(
        fn(n, values, key=abs) == sorted(values, key=abs, reverse=reverse)[:n]
        for n, values in tuples
    )
    calls = [
        func_call("heapq", func, i)
        for i in range(len(_func_candidate_sigs("heapq", func)))
    ]
    call = next(
        call for call in calls if call is not None and call.expr.endswith(", abs)")
    )
    inputs = inputs_for(call, k=4, seed=3, seedkey=f"heapq.{func}")
    assert inputs and all(len(call.invoke(values)) == values[0] for values in inputs)


def test_unknown_shape_is_not_drivable():
    assert func_call("builtins", "pow", 7) is None


@pytest.mark.parametrize("shape,width", [(1, 2), (0, 3)])
def test_valid_inputs_matches_the_requested_shape(shape, width):
    tuples = valid_inputs(pow, k=6, shape=shape)
    assert tuples and all(len(t) == width for t in tuples)


def test_two_argument_pow_reaches_negative_exponents():
    """The 2-arg shape carries Literal[-1..-20]; 3-arg pow rejects a negative
    exponent outright, so this coverage exists only off the primary shape."""
    exponents = [t[1] for t in valid_inputs(pow, k=60, seed=1, shape=1)]
    assert any(isinstance(e, int) and e < 0 for e in exponents)
    # and the complex/float bases that only the 2-arg shape declares
    bases = [t[0] for t in valid_inputs(pow, k=60, seed=1, shape=1)]
    assert any(isinstance(b, (float, complex)) for b in bases)


def test_catalog_drives_every_call_shape(catalog_ops):
    ops = catalog_ops
    assert [c.expr for c in ops["builtins.pow"].alt_calls] == ["_fn(base, exp)"]
    assert [c.shape for c in ops["builtins.pow"].drives()] == [0, 1]
    # getattr's optional `default` lives in a 3-argument overload.
    assert [c.expr for c in ops["builtins.getattr"].alt_calls] == [
        "_fn(o, name, default)"
    ]
    # re.Pattern.subn's ``count`` is a defaulted argument (one overload), reached
    # only via the maximal shape -- the coverage this refactor adds.
    assert [c.expr for c in ops["re.Pattern_subn_method"].alt_calls] == [
        "a.subn(repl, string, count)"
    ]


def test_catalog_uses_one_callable_per_input_shape(catalog_ops):
    calls = catalog_ops["builtins.sorted"].drives()
    keyed = [call.expr for call in calls if "key=" in call.expr]
    assert keyed == [
        "_fn(iterable, key=abs)",
        "_fn(iterable, key=abs, reverse=reverse)",
    ]


def test_every_drive_consumes_all_of_its_arguments(catalog_ops):
    """A generated argument the expression can't place would be silently discarded,
    so every argument name must appear in the expression that drives it."""
    unplaced = []
    for op in catalog_ops.values():
        for call in op.drives():
            if any(name not in call.expr for name in call.arg_names):
                unplaced.append((op.key, call.expr, call.arg_names))
    assert not unplaced, f"arguments generated but never passed: {unplaced[:5]}"


def test_call_spec_arg_names_include_a_methods_receiver():
    """A method's arg_names lead with the synthesized receiver; a free function's
    don't -- so both line up with what valid_inputs generates for the shape."""
    method = op_call(dict, "get", "builtins")
    assert method.arg_names == ("a", "key") and method.shape == 0
    free = func_call("builtins", "pow")
    assert free.arg_names == ("base", "exp", "mod") and free.shape == 0


def test_call_spec_invokes_its_expression():
    assert func_call("builtins", "pow").invoke((2, 10, 1000)) == 24
    assert op_call(dict, "get", "builtins").invoke(({"k": 7}, "k")) == 7
    assert op_call(int, "__add__").invoke((2, 3)) == 5


@pytest.mark.parametrize("shape,width", [(1, 2), (0, 3)])
def test_call_spec_generates_inputs_its_expression_accepts(shape, width):
    """A spec supplies its own inputs, so the shape it drives and the shape it
    generates for can't drift apart."""
    call = func_call("builtins", "pow", shape)
    tuples = inputs_for(call, k=6)
    assert tuples and all(len(t) == width and call.accepts(t) for t in tuples)


def test_method_spec_generates_a_receiver_plus_its_arguments():
    call = op_call(dict, "get", "builtins")
    tuples = inputs_for(call, k=4)
    assert tuples
    assert all(len(t) == 2 and isinstance(t[0], dict) for t in tuples)


def test_method_does_not_borrow_a_same_named_module_function():
    """A module often exports a function sharing a method's name.  Resolving the
    method to that function would bind the RECEIVER to the function's first argument
    -- driving ``NullTranslations.install()`` on a plain ``str``.  An unconstructable
    receiver yields no signature at all instead."""
    assert _method_owner(gettext.NullTranslations.install) is gettext.NullTranslations
    assert _sig_for(gettext.NullTranslations.install) is None
    assert valid_inputs(gettext.NullTranslations.install, k=3) == []
    call = op_call(gettext.NullTranslations, "install", "gettext")
    assert call.expr == "a.install()" and call.arg_names == ("a",)
    assert not can_synthesize_inputs(call)
    # the module-level function of the same name is itself resolvable
    assert _sig_for(gettext.install).owner is None
    assert valid_inputs(gettext.install, k=3)


def test_method_owner_found_through_a_closure_qualname():
    """fractions.Fraction's operators are built by a closure, so their qualname is
    ``Fraction._operator_fallbacks.<locals>.forward``.  The owner is the longest
    leading prefix that resolves to a type."""
    assert _method_owner(Fraction.__add__) is Fraction
    assert _method_owner(Fraction.__neg__) is Fraction
    receivers = [t[0] for t in valid_inputs(Fraction.__add__, k=3)]
    assert receivers and all(isinstance(r, Fraction) for r in receivers)


def test_local_function_has_no_method_owner():
    def outer():
        def inner():
            pass

        return inner

    assert _method_owner(outer()) is None


def test_can_synthesize_inputs_reports_unconstructable_arguments(catalog_ops):
    assert can_synthesize_inputs(func_call("builtins", "pow"))
    # A receiver CrossHair has no construction strategy for yields no inputs.
    unconstructable = [
        op for op in catalog_ops.values() if op.no_inputs and op.call is not None
    ]
    assert unconstructable, "expected some ops with unconstructable arguments"
    assert not can_synthesize_inputs(unconstructable[0].call)


def test_operator_syntax_yields_to_the_dunder_form_when_it_cannot_place_args():
    # `a ** x` has room for one operand; int.__pow__'s (value, mod) overload needs
    # the explicit form rather than dropping `mod`.
    assert call_expr("__pow__", _positional("x")) == "a ** x"
    assert call_expr("__pow__", _positional("value", "mod")) == "a.__pow__(value, mod)"
    assert call_expr("__pow__", []) is None  # no operand to apply


def _positional(*names):
    return [Arg(name, "int", (), False) for name in names]


def test_call_expr_places_keyword_arguments_after_positional_ones():
    args = [Arg("prefix_chars", "str", (), True), *_positional("title")]
    assert call_expr("add_argument_group", args) == (
        "a.add_argument_group(title, prefix_chars=prefix_chars)"
    )


# Literal[...] elements that aren't bare constants.


def test_literal_const_reads_negated_numerics():
    node = ast.parse("-3", mode="eval").body
    assert _literal_const(node) == -3


def test_literal_const_resolves_a_dotted_member():
    node = ast.parse("RegexFlag.IGNORECASE", mode="eval").body
    assert _literal_const(node, "re") is re.RegexFlag.IGNORECASE


def test_literal_values_reads_enum_members():
    src = "Literal[RegexFlag.IGNORECASE, RegexFlag.MULTILINE]"
    node = ast.parse(src, mode="eval").body
    assert _literal_values(node, "re") == (
        re.RegexFlag.IGNORECASE,
        re.RegexFlag.MULTILINE,
    )


def test_literal_values_drops_a_member_the_runtime_lacks():
    """typeshed models dataclasses._MISSING_TYPE as an Enum with a MISSING member;
    the runtime class has no such attribute, so no value can be produced."""
    node = ast.parse("Literal[_MISSING_TYPE.MISSING]", mode="eval").body
    assert _literal_values(node, "dataclasses") == ()


def test_purely_variadic_op_offers_only_its_expanded_form():
    """`s.difference_update()` passes nothing to a *args-only op, exercising none of
    it, so the expanded form replaces the bare one rather than joining it."""
    assert [len(s.key) for s in _candidate_sigs(set, "difference_update")] == [1]
    assert [len(s.key) for s in _func_candidate_sigs("math", "gcd")] == [1]


def test_declared_zero_arg_overload_is_still_driven():
    """re.Match.group()'s no-argument form is a real overload (not a *args artifact),
    and returns the whole match rather than a group -- worth driving."""
    arg_counts = [len(s.key) for s in _candidate_sigs(re.Match, "group", "re")]
    assert 0 in arg_counts
    zero_shape = arg_counts.index(0)
    assert op_call(re.Match, "group", "re", zero_shape).expr == "a.group()"
