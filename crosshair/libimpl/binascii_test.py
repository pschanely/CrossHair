import base64
import binascii
import sys
from array import array

import pytest

from crosshair.behavior_compare import summarize_execution
from crosshair.core import proxy_for_type
from crosshair.libimpl.builtinslib import SymbolicBool
from crosshair.tracers import ResumedTracing, is_tracing


class _BytesSubclass(bytes):
    pass


class _ByteArraySubclass(bytearray):
    pass


def _make_released_memoryview():
    mv = memoryview(b"QUJD")
    mv.release()
    return mv


def _assert_matches_cpython(fn, args, kw=None):
    kw = {} if kw is None else kw
    concrete_result = summarize_execution(fn, args, kw, detach_path=False)
    with ResumedTracing():
        symbolic_result = summarize_execution(fn, args, kw, detach_path=False)
    assert concrete_result == symbolic_result
    if concrete_result.exc is not None:
        assert str(concrete_result.exc) == str(symbolic_result.exc)


_BUFFER_INPUTS = [
    _BytesSubclass(b"QUJD"),
    _ByteArraySubclass(b"QUJD"),
    array("B", b"QUJD"),
    array("i", [0x01020304]),
    array("i", [0x444A5551]),
    memoryview(b"abcd").cast("I"),
    memoryview(b"QUJD").cast("I"),
    memoryview(b"a_b_c_d")[::2],
    memoryview(b"QUJD").cast("B", (2, 2)),
    [65],
    123,
    None,
    "QUJD",
    "\u2165",
]


@pytest.mark.parametrize(
    "input_bytes",
    [
        b"",  # empty
        b"//==",  # padding 2
        b"AAA=",  # padding 1
        b"9999",  # no padding
        b"=",
        b"==",
        b"====",
        b"A=",
        b"=A",
        b"QUJD=",
        b"QUJD==",
        b"QUJD=QUJD",
        b"QUJDQUJD=",
        b"Q=UJD",
        b"QU=JD",
        b"QUJ=D",
        b"AAA=A",
        b"AAA==A",
        b"AAA=AA",
        b"AA===",
        b"AAA==",
        b"AA==QUJD",
        b"AA==AA==",
        b"AA==!",
        b"AA+=a",
        b"!QUJD",
        b"Q\nUJD",
        b"QUJDQ=!",
        b"3=4=",  # discontinuous padding
        b"34=&=",  # unexpected chars in padding
        b"34=",  # wrong padding
        b"333====",  # over-padding
        b"This/12+yearOld/Fox=",  # valid, long
        "",  # empty string
        "9009",  # nonempty string
        "\u2165",  # unicode string
    ],
)
@pytest.mark.parametrize("strict_mode", [True, False])
def test_base64_decode(space, input_bytes, strict_mode):
    kw = {"strict_mode": strict_mode} if sys.version_info >= (3, 11) else {}
    _assert_matches_cpython(binascii.a2b_base64, (input_bytes,), kw)


@pytest.mark.parametrize("input_obj", _BUFFER_INPUTS)
def test_base64_decode_buffers(space, input_obj):
    _assert_matches_cpython(binascii.a2b_base64, (input_obj,))


def test_base64_decode_released_memoryview(space):
    _assert_matches_cpython(binascii.a2b_base64, (_make_released_memoryview(),))


@pytest.mark.parametrize("newline", [True, False])
@pytest.mark.parametrize(
    "input_bytes",
    [
        b"",  # empty
        b"H",
        b"Ha",
        b"Hai",
        b"Hair",
        "",  # empty string
        "Hair",  # nonempty string
        "\u2165",  # unicode string
        bytearray(b"Hair"),  # bytearray
        memoryview(b"Hair"),  # memoryview
        array("B", b"Hair"),  # array
    ],
)
def test_base64_encode(space, input_bytes, newline):
    _assert_matches_cpython(binascii.b2a_base64, (input_bytes,), {"newline": newline})


@pytest.mark.parametrize("input_obj", _BUFFER_INPUTS)
def test_base64_encode_buffers(space, input_obj):
    _assert_matches_cpython(binascii.b2a_base64, (input_obj,))


def test_base64_encode_released_memoryview(space):
    _assert_matches_cpython(binascii.b2a_base64, (_make_released_memoryview(),))


@pytest.mark.parametrize("input_obj", _BUFFER_INPUTS)
def test_base32_encode_buffers(space, input_obj):
    fn = binascii.b2a_base32 if sys.version_info >= (3, 15) else base64.b32encode
    _assert_matches_cpython(fn, (input_obj,))


@pytest.mark.skipif(sys.version_info < (3, 15), reason="a2b_base32 is new in 3.15")
@pytest.mark.parametrize("input_obj", _BUFFER_INPUTS)
def test_base32_decode_buffers(space, input_obj):
    _assert_matches_cpython(binascii.a2b_base32, (input_obj,))


# b2a_base64 gained wrapcol/padded/alphabet keywords in 3.15 (base64.b64encode &
# friends now route through them), so power those paths.
@pytest.mark.skipif(
    sys.version_info < (3, 15), reason="wrapcol/padded/alphabet are new in 3.15"
)
@pytest.mark.parametrize("wrapcol", [0, 4, 5, 8, 76])
@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize(
    "alphabet",
    [
        None,  # default alphabet
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_",  # urlsafe
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789@$",  # altchars
    ],
)
def test_base64_encode_315_kwargs(space, wrapcol, padded, alphabet):
    input_bytes = b"\xc2\xe3k" * 9 + b"\xff"  # spans several wrap lines, uneven tail
    kw = {"wrapcol": wrapcol, "padded": padded}
    if alphabet is not None:
        kw["alphabet"] = alphabet
    concrete_result = summarize_execution(
        binascii.b2a_base64, (input_bytes,), kw, detach_path=False
    )
    with ResumedTracing():
        symbolic_result = summarize_execution(
            binascii.b2a_base64, (input_bytes,), kw, detach_path=False
        )
    assert concrete_result == symbolic_result


@pytest.mark.skipif(sys.version_info < (3, 15), reason="a2b_base32 is new in 3.15")
@pytest.mark.parametrize(
    "alphabet",
    [
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZ234567",
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZ23456=",  # padding character in alphabet
        b"AACDEFGHIJKLMNOPQRSTUVWXYZ234567",  # repeated character
    ],
)
@pytest.mark.parametrize(
    "input_bytes", [b"", b"MFRGG===", b"MFRG====", b"MF=RGG==", b"MFRGGZD=", b"AAAA"]
)
def test_base32_decode_alphabet(space, input_bytes, alphabet):
    kw = {"alphabet": alphabet}
    _assert_matches_cpython(binascii.a2b_base32, (input_bytes,), kw)


@pytest.mark.skipif(sys.version_info < (3, 15), reason="a2b_base32 is new in 3.15")
@pytest.mark.parametrize(
    "fn_name,data",
    [
        ("a2b_base64", b"QU\nJD"),
        ("a2b_base32", b"MFR\nGG==="),
    ],
)
@pytest.mark.parametrize("ignorechars_val", [b"\n", b""])
@pytest.mark.parametrize("canonical_val", [True, False])
@pytest.mark.parametrize("padded_val", [True, False])
def test_fallback_realizes_symbolic_bool_args(
    space, monkeypatch, fn_name, data, ignorechars_val, canonical_val, padded_val
):
    if not ignorechars_val and not canonical_val:
        return
    fn = getattr(binascii, fn_name)
    untraced_calls = []
    orig_bool = SymbolicBool.__bool__

    def spy_bool(self):
        if not is_tracing():
            untraced_calls.append(self)
        return orig_bool(self)

    monkeypatch.setattr(SymbolicBool, "__bool__", spy_bool)
    ignorechars = proxy_for_type(bytes, "ignorechars")
    canonical = proxy_for_type(bool, "canonical")
    padded = proxy_for_type(bool, "padded")
    strict_mode = proxy_for_type(bool, "strict_mode")
    with ResumedTracing():
        space.add(ignorechars == ignorechars_val)
        space.add(canonical == canonical_val)
        space.add(padded == padded_val)
        space.add(strict_mode == canonical_val)
    kw = {"ignorechars": ignorechars, "canonical": canonical, "padded": padded}
    concrete_kw = {
        "ignorechars": ignorechars_val,
        "canonical": canonical_val,
        "padded": padded_val,
    }
    if fn is binascii.a2b_base64:
        kw["strict_mode"] = strict_mode
        concrete_kw["strict_mode"] = canonical_val
    concrete_result = summarize_execution(fn, (data,), concrete_kw, detach_path=False)
    with ResumedTracing():
        symbolic_result = summarize_execution(fn, (data,), kw, detach_path=False)
    assert untraced_calls == []
    assert concrete_result == symbolic_result
    if concrete_result.exc is not None:
        assert str(concrete_result.exc) == str(symbolic_result.exc)


def test_symbolic_buffers_stay_symbolic(space):
    for idx, typ in enumerate((bytes, bytearray, memoryview)):
        obj = proxy_for_type(typ, f"sym_{idx}")
        with ResumedTracing():
            space.add(len(obj) == 3)
            space.add(obj[0] < 16)
            encoded = binascii.b2a_base64(obj, newline=False)
            assert len(encoded) == 4
            assert space.is_possible(encoded[0] == ord("A"))
            assert space.is_possible(encoded[0] == ord("B"))
            decoded = binascii.a2b_base64(encoded)
            assert len(decoded) == 3
            assert space.is_possible(decoded[0] < 8)
            assert space.is_possible(decoded[0] >= 8)
