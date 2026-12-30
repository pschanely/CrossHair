import unicodedata
from typing import *

import pytest

from crosshair.core_and_libs import NoTracing, proxy_for_type, standalone_statespace
from crosshair.libimpl.builtinslib import typeable_value
from crosshair.libimpl.builtinslib.strings import LazyIntSymbolicStr
from crosshair.statespace import MessageType
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing

NUMERIC_FNS = [unicodedata.decimal, unicodedata.digit, unicodedata.numeric]


def test_numeric():
    with standalone_statespace as space:
        with NoTracing():
            fourstr = LazyIntSymbolicStr(list(map(ord, "4")))
            halfstr = LazyIntSymbolicStr(list(map(ord, "\u00bd")))  # (1/2 character)
        four = unicodedata.numeric(fourstr)
        half = unicodedata.numeric(halfstr)
        assert type(four) is float
        assert four == 4.0
        assert half == 0.5


def test_decimal():
    with standalone_statespace as space:
        with NoTracing():
            thai4 = LazyIntSymbolicStr(list(map(ord, "\u0e54")))  # (Thai numerial 4)
            super4 = LazyIntSymbolicStr(list(map(ord, "\u2074")))  # (superscript 4)
        four = unicodedata.decimal(thai4)
        assert type(four) is int
        assert four == 4
        with pytest.raises(ValueError) as err:
            unicodedata.decimal(super4)
        assert str(err.value) == "not a decimal"


def test_digit():
    with standalone_statespace as space:
        with NoTracing():
            thai4 = LazyIntSymbolicStr(list(map(ord, "\u0e54")))  # (Thai numerial 4)
            super4 = LazyIntSymbolicStr(list(map(ord, "\u2074")))  # (superscript 4)
        four = unicodedata.digit(thai4)
        assert type(four) is int
        assert four == 4
        assert unicodedata.digit(super4) == 4


@pytest.mark.parametrize("fn", NUMERIC_FNS)
def test_does_not_realize(space, fn):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(len(s) == 1)
        space.add(ord(s) >= ord("0"))
        space.add(ord(s) <= ord("9"))
        res = fn(s)
        assert space.is_possible(s == "1")
        assert space.is_possible(s == "2")
        assert space.is_possible(res == 1)
        assert space.is_possible(res == 2)
        res_with_default = fn(s, -1)
        assert space.is_possible(s == "1")
        assert space.is_possible(s == "2")
        assert space.is_possible(res_with_default == 1)
        assert space.is_possible(res_with_default == 2)


@pytest.mark.parametrize("fn", NUMERIC_FNS)
def test_miss_with_default_does_not_realize(space, fn):
    s = proxy_for_type(str, "s")
    sentinel = object()
    with ResumedTracing():
        space.add(len(s) == 1)
        space.add(ord(s) >= ord("a"))
        space.add(ord(s) <= ord("z"))
        res = fn(s, sentinel)
        assert res is sentinel
        assert space.is_possible(s == "b")
        assert space.is_possible(s == "c")


@pytest.mark.parametrize("fn", NUMERIC_FNS)
@pytest.mark.parametrize("ch", ["4", "\u0e54", "\u2074", "\u00bd", "a"])
@pytest.mark.parametrize("args", [(), (None,), (-1,), ("fallback",)])
def test_numeric_concrete_under_tracing_matches_cpython(space, fn, ch, args):
    try:
        expected = fn(ch, *args)
    except Exception as native_error:
        with ResumedTracing():
            with pytest.raises(type(native_error)) as symbolic_error:
                fn(ch, *args)
        assert str(symbolic_error.value) == str(native_error)
    else:
        with ResumedTracing():
            actual = fn(ch, *args)
        assert type(actual) is type(expected)
        assert actual == expected


@pytest.mark.parametrize("fn", NUMERIC_FNS)
@pytest.mark.parametrize("ch", ["4", "\u0e54", "\u2074", "\u00bd", "a"])
@pytest.mark.parametrize("args", [(), (None,), (-1,), ("fallback",)])
def test_numeric_symbolic_char_matches_cpython(space, fn, ch, args):
    try:
        expected = fn(ch, *args)
    except Exception as native_error:
        s = proxy_for_type(str, "s")
        with ResumedTracing():
            space.add(s == ch)
            with pytest.raises(type(native_error)) as symbolic_error:
                fn(s, *args)
        assert str(symbolic_error.value) == str(native_error)
    else:
        s = proxy_for_type(str, "s")
        with ResumedTracing():
            space.add(s == ch)
            actual = fn(s, *args)
            assert type(actual) is type(expected)
            assert actual == expected


@pytest.mark.parametrize("fn", NUMERIC_FNS)
def test_numeric_default_returns_exact_sentinel_on_miss(space, fn):
    sentinel = object()
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        assert fn("a", sentinel) is sentinel
        space.add(s == "a")
        assert fn(s, sentinel) is sentinel


@pytest.mark.parametrize("fn", NUMERIC_FNS)
def test_numeric_symbolic_default_preserved_on_miss(space, fn):
    s = proxy_for_type(str, "s")
    default = proxy_for_type(int, "default")
    with ResumedTracing():
        space.add(s == "a")
        res = fn(s, default)
        with NoTracing():
            assert res is default
        assert space.is_possible(res == 1)
        assert space.is_possible(res == 2)


@pytest.mark.parametrize(
    "fn,ch",
    [
        (unicodedata.decimal, "4"),
        (unicodedata.decimal, "\u0e54"),
        (unicodedata.digit, "4"),
        (unicodedata.digit, "\u0e54"),
        (unicodedata.digit, "\u2074"),
        (unicodedata.numeric, "4"),
        (unicodedata.numeric, "\u0e54"),
        (unicodedata.numeric, "\u2074"),
        (unicodedata.numeric, "\u00bd"),
    ],
)
def test_numeric_symbolic_default_ignored_on_match(space, fn, ch):
    expected = fn(ch)
    s = proxy_for_type(str, "s")
    default = proxy_for_type(int, "default")
    with ResumedTracing():
        space.add(s == ch)
        actual = fn(s, default)
        assert type(actual) is type(expected)
        assert actual == expected


def test_digit_default_finds_counterexample():
    def f(s: str) -> int:
        """
        pre: len(s) == 1
        post: _ != -1
        """
        return unicodedata.digit(s, -1)

    check_states(f, MessageType.POST_FAIL)


@pytest.mark.parametrize("fn", NUMERIC_FNS)
@pytest.mark.parametrize("bad_ch", ["", "ab", 4, b"4", None])
@pytest.mark.parametrize("extra_args", [(), (-1,)])
def test_numeric_invalid_arg_type_or_length_matches_cpython(
    space, fn, bad_ch, extra_args
):
    with pytest.raises(Exception) as native_error:
        fn(bad_ch, *extra_args)
    with ResumedTracing():
        with pytest.raises(native_error.type) as symbolic_error:
            fn(bad_ch, *extra_args)
    assert str(symbolic_error.value) == str(native_error.value)


@pytest.mark.parametrize("fn", NUMERIC_FNS)
@pytest.mark.parametrize("bad_ch", ["", "ab"])
@pytest.mark.parametrize("extra_args", [(), (-1,)])
def test_numeric_symbolic_bad_length_matches_cpython(space, fn, bad_ch, extra_args):
    with pytest.raises(TypeError) as native_error:
        fn(bad_ch, *extra_args)
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        space.add(s == bad_ch)
        with pytest.raises(TypeError) as symbolic_error:
            fn(s, *extra_args)
    assert str(symbolic_error.value) == str(native_error.value)


@pytest.mark.parametrize("fn", NUMERIC_FNS)
@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((), {}),
        (("4", 1, 2), {}),
        (("4",), {"default": -1}),
    ],
)
def test_numeric_bad_arity_or_kwargs_matches_cpython(space, fn, args, kwargs):
    with pytest.raises(TypeError) as native_error:
        fn(*args, **kwargs)
    with ResumedTracing():
        with pytest.raises(TypeError) as symbolic_error:
            fn(*args, **kwargs)
    assert str(symbolic_error.value) == str(native_error.value)


def test_numeric_symbolic_bad_arity_with_symbolic_char(space):
    s = proxy_for_type(str, "s")
    with pytest.raises(TypeError) as kw_native:
        unicodedata.decimal("4", default=-1)
    with pytest.raises(TypeError) as arity_native:
        unicodedata.decimal("4", 1, 2)
    with ResumedTracing():
        space.add(s == "4")
        with pytest.raises(TypeError) as kw_sym:
            unicodedata.decimal(s, default=-1)
        with pytest.raises(TypeError) as arity_sym:
            unicodedata.decimal(s, 1, 2)
    assert str(kw_sym.value) == str(kw_native.value)
    assert str(arity_sym.value) == str(arity_native.value)


def test_numeric_symbolic_object_str(space):
    obj = proxy_for_type(object, "obj")
    with ResumedTracing():
        space.add(isinstance(obj, str))
        with NoTracing():
            inner = typeable_value(obj)
        space.add(len(inner) == 1)
        space.add(ord(inner) >= ord("0"))
        space.add(ord(inner) <= ord("9"))
        res = unicodedata.decimal(obj)
        assert space.is_possible(res == 1)
        assert space.is_possible(res == 2)


@pytest.mark.parametrize("fn", NUMERIC_FNS)
def test_numeric_symbolic_object_int(space, fn):
    obj = proxy_for_type(object, "obj")
    with pytest.raises(TypeError) as native_error:
        fn(4)
    with ResumedTracing():
        space.add(isinstance(obj, int))
        with pytest.raises(TypeError) as symbolic_error:
            fn(obj)
    assert str(symbolic_error.value) == str(native_error.value)


class _SubStr(str):
    pass


@pytest.mark.parametrize("fn", NUMERIC_FNS)
def test_numeric_str_subclass_matches_cpython(space, fn):
    with ResumedTracing():
        assert fn(_SubStr("4")) == fn("4")
        with pytest.raises(TypeError) as symbolic_error:
            fn(_SubStr("ab"))
    with pytest.raises(TypeError) as native_error:
        fn(_SubStr("ab"))
    assert str(symbolic_error.value) == str(native_error.value)


def test_ucd_3_2_0_uses_3_2_0_tables_and_intercepts_methods(space):
    ucd = unicodedata.ucd_3_2_0
    sym_sup2 = proxy_for_type(str, "sym_sup2")
    sym_balinese0 = proxy_for_type(str, "sym_balinese0")
    sym_dcurl = proxy_for_type(str, "sym_dcurl")
    with ResumedTracing():
        space.add(sym_sup2 == "\u00b2")
        space.add(sym_balinese0 == "\u1b50")
        space.add(sym_dcurl == "\u0221")
        # Fresh attribute access, saved bound method, and unbound descriptor all work.
        assert ucd.decimal(sym_sup2) == 2
        bound_decimal = ucd.decimal
        assert bound_decimal(sym_sup2) == 2
        assert unicodedata.UCD.decimal(ucd, sym_sup2) == 2
        # Module-level functions still use the current Unicode tables.
        with pytest.raises(ValueError) as mod_err:
            unicodedata.decimal(sym_sup2)
        assert str(mod_err.value) == "not a decimal"
        assert ucd.category(sym_balinese0) == "Cn"
        assert unicodedata.category(sym_balinese0) == "Nd"
        with pytest.raises(ValueError) as ucd_err:
            ucd.decimal(sym_balinese0)
        assert str(ucd_err.value) == "not a decimal"
        assert ucd.decimal(sym_balinese0, -1) == -1
        assert unicodedata.decimal(sym_balinese0) == 0
        assert ucd.name(sym_dcurl, None) is None
        assert unicodedata.name(sym_dcurl) == "LATIN SMALL LETTER D WITH CURL"


@pytest.mark.parametrize(
    "name,args",
    [
        ("lookup", ("SPACE",)),
        ("name", ("A",)),
        ("decimal", ("4",)),
        ("digit", ("\u2074",)),
        ("numeric", ("\u00bd",)),
        ("category", ("A",)),
        ("bidirectional", ("A",)),
        ("combining", ("\u0301",)),
        ("east_asian_width", ("A",)),
        ("mirrored", ("(",)),
        ("decomposition", ("\u00e9",)),
        ("normalize", ("NFC", "e\u0301")),
        ("is_normalized", ("NFC", "\u00e9")),
    ],
)
def test_ucd_3_2_0_and_module_methods_with_symbolic_args(space, name, args):
    ucd = unicodedata.ucd_3_2_0
    expected_ucd = getattr(ucd, name)(*args)
    expected_mod = getattr(unicodedata, name)(*args)
    sym_args = []
    for idx, arg in enumerate(args):
        sym = proxy_for_type(str, f"{name}_{idx}")
        sym_args.append((sym, arg))
    with ResumedTracing():
        for sym, arg in sym_args:
            space.add(sym == arg)
        call_args = [sym for sym, _ in sym_args]
        assert getattr(ucd, name)(*call_args) == expected_ucd
        assert getattr(unicodedata, name)(*call_args) == expected_mod
