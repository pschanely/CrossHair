"""Tests for the demo-readability (``_noise``/``_pair_noise``), echo-detection
(``_is_echo``), and echo-witness-upgrade (``_upgrade_echo_witness``) helpers that
shape the support map's generated demo links."""

import argparse
import ast
import functools

import pytest

pytest.importorskip("hypothesis")  # imported by crosshair.tools.measure_support

from crosshair.tools.measure_support import (
    _func_candidates,
    _is_echo,
    _noise,
    _pair_noise,
    _synth_candidates,
    _upgrade_echo_witness,
)


def test_noise_ranks_plain_ascii_below_escapes_below_astral():
    plain = _noise("abcde")
    escapes = _noise("\x00\x01\x02")
    astral = _noise("𰄜i\x13ât")
    assert plain < escapes < astral


def test_noise_prefers_shorter_when_both_plain():
    assert _noise("ab") < _noise("abcdef")


def test_noise_handles_non_string_values():
    # ints / containers render via repr; small + ASCII scores low
    assert _noise(5) < _noise(10**40)
    assert _noise([0, 0, 0]) < _noise(["𰄜", "𝤬"])


def test_pair_noise_sums_inputs_and_output():
    readable = (("abc",), "abc")
    noisy = (("𰄜i\x13ât",), "𰄜i")
    assert _pair_noise(readable) < _pair_noise(noisy)


def test_is_echo_true_when_output_equals_that_argument():
    # list.copy: output equals the receiver (argument 0)
    assert _is_echo(([1, 2, 3],), [1, 2, 3], 0) is True


def test_is_echo_false_when_output_differs():
    # a + a doubles the list -- not identity in the receiver
    assert _is_echo(([1, 2, 3],), [1, 2, 3, 1, 2, 3], 0) is False


def test_is_echo_targets_the_named_argument_only():
    # output equals argument 1, not argument 0
    assert _is_echo((7, 3), 3, 0) is False
    assert _is_echo((7, 3), 3, 1) is True


def test_is_echo_swallows_uncomparable_values():
    class _Boom:
        def __eq__(self, other):
            raise RuntimeError("no compare")

    assert _is_echo((_Boom(),), _Boom(), 0) is False


def test_upgrade_echo_witness_gives_up_on_identity():
    # A genuinely identity-in-that-arg op yields no non-echo sample, so the demo-only
    # upgrade returns None (the cell keeps its correctly-flagged echo demo) WITHOUT
    # ever reaching the expensive CrossHair inversion.
    params = [("a", "str", str)]
    identity = lambda a: a  # noqa: E731  -- every sample echoes
    assert (
        _upgrade_echo_witness(
            "", params, "a", identity, 0, None, 3, "builtins", "x.identity"
        )
        is None
    )


def test_synth_candidates_drives_method_call_shapes():
    exprs = [expr for _params, expr, _header in _synth_candidates(str, "split")]
    assert exprs == ["a.split()", "a.split(sep, maxsplit)"]
    params, _expr, _header = _synth_candidates(str, "split")[1]
    assert [(n, ann) for n, ann, _spec in params] == [
        ("a", "str"),
        ("sep", "str"),
        ("maxsplit", "int"),
    ]


def test_func_candidates_cover_each_overload_variant():
    sigs = [
        (expr, [ann for _n, ann, _spec in params])
        for params, expr in _func_candidates("re", "sub")
    ]
    assert ("re.sub(pattern, repl, string)", ["str", "str", "str"]) in sigs
    assert ("re.sub(pattern, repl, string)", ["bytes", "bytes", "bytes"]) in sigs


def test_func_candidates_render_keyword_only_arguments():
    exprs = [expr for _params, expr in _func_candidates("builtins", "sorted")]
    assert "builtins.sorted(iterable, reverse=reverse)" in exprs


def test_func_candidates_try_the_plain_form_before_callable_forms():
    _params, expr = _func_candidates("builtins", "sorted")[0]
    assert expr == "builtins.sorted(iterable)"


def test_support_measurement_keeps_the_callable_pool():
    candidates = _func_candidates("builtins", "sorted")
    key_exprs = [expr for _params, expr in candidates if "key=" in expr]
    assert "builtins.sorted(iterable, key=lambda value: -value)" in key_exprs


def test_iterator_class_measurement_consumes_the_iterator():
    candidates = _func_candidates("builtins", "filter")
    assert {tuple(name for name, _, _ in params) for params, _ in candidates} == {
        ("iterable",)
    }
    exprs = {expr for _params, expr in candidates}
    assert "list(builtins.filter(bool, iterable))" in exprs
    assert "list(builtins.filter(abs, iterable))" in exprs


def test_synth_candidates_place_keyword_arguments_after_positional_ones():
    for _params, expr, _header in _synth_candidates(
        argparse.ArgumentParser, "add_argument_group", "argparse"
    ):
        ast.parse(expr, mode="eval")


def test_callable_keyword_follows_optional_positionals_in_source():
    _params, expr = next(
        candidate
        for candidate in _func_candidates("bisect", "insort_left")
        if "key=abs" in candidate[1] and "lo" in candidate[1]
    )
    assert expr == "bisect.insort_left(a, x, lo, hi, key=abs)"
    ast.parse(expr, mode="eval")


def test_callable_parameter_is_rendered_as_a_concrete_expression():
    candidates = _func_candidates("functools", "reduce")
    params, expr = next(
        candidate
        for candidate in candidates
        if "lambda left, right: left + right" in candidate[1]
        and [name for name, _annotation, _spec in candidate[0]] == ["iterable"]
    )
    assert [name for name, _annotation, _spec in params] == ["iterable"]
    assert eval(expr, {"functools": functools}, {"iterable": [1, 2, 3]}) == 6
