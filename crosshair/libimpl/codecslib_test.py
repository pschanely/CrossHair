import codecs
import io

import pytest

from crosshair.core import deep_realize, proxy_for_type
from crosshair.core_and_libs import ResumedTracing, standalone_statespace
from crosshair.libimpl.builtinslib import SymbolicInt
from crosshair.libimpl.builtinslib.byteslike import SymbolicBytes
from crosshair.libimpl.builtinslib.strings import LazyIntSymbolicStr
from crosshair.options import AnalysisOptionSet
from crosshair.statespace import POST_FAIL, MessageType
from crosshair.test_util import check_states


def test_encode_strict(space):
    with ResumedTracing():
        with pytest.raises(UnicodeError):
            codecs.encode("Â", "ascii")


def test_encode_utf8_literal(space):
    with ResumedTracing():
        assert codecs.encode("Â", "utf-8") == b"\xc3\x82"


def _replace_with_surrogate(exc):
    return ("\ud800", exc.end)


codecs.register_error("crosshair_test_surrogate", _replace_with_surrogate)

_ERROR_HANDLERS = [
    "strict",
    "ignore",
    "replace",
    "backslashreplace",
    "surrogateescape",
    "surrogatepass",
    "crosshair_test_surrogate",
]
_ENCODINGS = ["utf-8", "ascii", "latin-1"]


def _outcome(fn, *args):
    try:
        return fn(*args)
    except UnicodeError as exc:
        return (type(exc), exc.args)


def _encode_incrementally(chunks, encoding, errors):
    encoder = codecs.getincrementalencoder(encoding)(errors)
    return [encoder.encode(c, i == len(chunks)) for i, c in enumerate(chunks, 1)]


def _decode_incrementally(chunks, encoding, errors):
    decoder = codecs.getincrementaldecoder(encoding)(errors)
    return [decoder.decode(c, i == len(chunks)) for i, c in enumerate(chunks, 1)]


class _Sink:
    def __init__(self):
        self.written = []

    def write(self, data):
        self.written.append(data)


def _write_stream(chunks, encoding, errors):
    sink = _Sink()
    writer = codecs.getwriter(encoding)(sink, errors)
    for chunk in chunks:
        writer.write(chunk)
    return sink.written


def _read_stream(chunks, encoding, errors):
    return codecs.getreader(encoding)(io.BytesIO(b"".join(chunks)), errors).read()


@pytest.mark.parametrize("errors", _ERROR_HANDLERS)
@pytest.mark.parametrize("encoding", _ENCODINGS)
@pytest.mark.parametrize(
    "chunks",
    [
        ["abc", "é€😀"],
        ["a\ud800\udfffb", "zz"],
        ["a\x80\ud800b"],
        ["a\u0100\ud800b"],
        ["a\udcff\x80b"],
        ["a\udcff\ud800b"],
        ["a", "\udcff"],
    ],
)
def test_encode_matches_native(space, chunks, encoding, errors):
    for fn, arg in [
        (codecs.encode, "".join(chunks)),
        (_encode_incrementally, chunks),
        (_write_stream, chunks),
    ]:
        expected = _outcome(fn, arg, encoding, errors)
        with ResumedTracing():
            actual = _outcome(fn, arg, encoding, errors)
        assert deep_realize(actual) == expected


@pytest.mark.parametrize("errors", _ERROR_HANDLERS)
@pytest.mark.parametrize("encoding", _ENCODINGS)
@pytest.mark.parametrize(
    "chunks",
    [
        [b"abc", b"\xc3\xa9\xe2\x82\xac\xf0\x9f\x98\x80"],
        [b"ab\xe2\x82", b"\xacz"],
        [b"a\xe2\x82"],
        [b"\xe2\x82x"],
        [b"abc\xffd", b"e"],
        [b"\xed\xa0\x80"],
        [b"\xed\xa0", b"\x80"],
        [b"\xc0", b"\x80"],
        [b"\xe0\x80", b"\x80"],
        [b"\xf0\x80", b"\x80\x80"],
        [b"\xf4\x90", b"\x80\x80"],
        [b"\xf5", b"\x80\x80\x80"],
        [b"\x80"],
    ],
)
def test_decode_matches_native(space, chunks, encoding, errors):
    for fn, arg in [
        (codecs.decode, b"".join(chunks)),
        (_decode_incrementally, chunks),
        (_read_stream, chunks),
    ]:
        expected = _outcome(fn, arg, encoding, errors)
        with ResumedTracing():
            actual = _outcome(fn, arg, encoding, errors)
        assert deep_realize(actual) == expected


def test_encode_utf8_symbolic_surrogate(space):
    cp = SymbolicInt("cp")
    with ResumedTracing():
        space.add(cp >= 0xD800)
        space.add(cp <= 0xDFFF)
        with pytest.raises(UnicodeEncodeError):
            codecs.encode(chr(cp), "utf-8")


def test_encode_utf8_symbolic_char(space):
    cp = SymbolicInt("cp")
    with ResumedTracing():
        space.add(cp >= ord("a"))
        space.add(cp <= ord("z"))
        encoded = codecs.encode(chr(cp), "utf-8")
        assert space.is_possible(encoded[0] == ord("a"))
        assert space.is_possible(encoded[0] == ord("b"))


def test_decode_utf8_symbolic_char(space):
    cp = SymbolicInt("cp")
    with ResumedTracing():
        space.add(cp >= ord("a"))
        space.add(cp <= ord("z"))
        decoded = codecs.decode(SymbolicBytes([cp]), "utf-8")
        assert space.is_possible(decoded == "a")
        assert space.is_possible(decoded == "b")


@pytest.mark.parametrize(
    "fn, args",
    [
        (codecs.encode, ("a", 5)),
        (codecs.encode, ("a", None)),
        (codecs.encode, ("a", "ascii\x00")),
        (codecs.encode, ("a", "ascii", 5)),
        (codecs.encode, ("a", "ascii", "x\x00")),
        (codecs.decode, (b"a", 5)),
        (codecs.decode, (b"a", "ascii", None)),
        (codecs.decode, (b"a", "ascii", "x\x00")),
        (codecs.lookup, (5,)),
        (codecs.lookup, ("ascii\x00",)),
        (codecs.getencoder, (5,)),
    ],
)
def test_invalid_arguments_match_native(space, fn, args):
    with pytest.raises((TypeError, ValueError)) as expected:
        fn(*args)
    with ResumedTracing():
        with pytest.raises(expected.type) as actual:
            fn(*args)
    assert str(actual.value) == str(expected.value)


def test_unsupported_codec_classes_are_stable(space):
    with ResumedTracing():
        first = codecs.lookup("cp858")
        second = codecs.lookup("CP858")
    assert first.incrementalencoder is second.incrementalencoder
    assert first.streamreader is second.streamreader


def test_unsupported_codec_encode(space):
    s = proxy_for_type(str, "s")
    with ResumedTracing():
        s.encode("cp858")


def test_unsupported_codec_streamwriter(space):
    s = proxy_for_type(str, "s")
    buf = bytearray()
    with ResumedTracing():
        codecs.getwriter("cp858")(io.BytesIO(buf)).write(s)


def test_supported_codec_streamwriter(space):
    s = proxy_for_type(str, "s")
    sink = _Sink()
    with ResumedTracing():
        space.add(len(s) == 1)
        space.add(ord(s[0]) < 0x80)
        codecs.getwriter("ascii")(sink).write(s)
        assert space.is_possible(sink.written[0][0] == ord("x"))
        assert space.is_possible(sink.written[0][0] != ord("x"))


def test_decode_e2e():
    def f(byts: bytes) -> str:
        """
        post: _ != 'Â'
        raises: UnicodeDecodeError
        """
        return byts.decode("utf-8", errors="strict")

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("encoding", [*_ENCODINGS, "cp858"])
def test_write_symbolic_str_to_native_stream(space, encoding):
    s = proxy_for_type(str, "s")
    stream = io.BytesIO()
    with ResumedTracing():
        space.add(len(s) == 1)
        space.add(ord(s[0]) < 0x80)
        writer = codecs.getwriter(encoding)(stream)
        writer.write("x")
        writer.write(s)
        realized = deep_realize(s)
    assert stream.getvalue() == ("x" + realized).encode(encoding)


def test_write_to_text_stream_is_rejected(space):
    with pytest.raises(TypeError) as expected:
        codecs.getwriter("utf-8")(io.StringIO()).write("x")
    with ResumedTracing():
        with pytest.raises(expected.type):
            codecs.getwriter("utf-8")(io.StringIO()).write("x")


@pytest.mark.parametrize("encoding", _ENCODINGS)
def test_read_symbolic_bytes(space, encoding):
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 1)
        space.add(byts[0] < 0x80)
        text = codecs.getreader(encoding)(io.BytesIO(byts)).read()
        actual, realized = deep_realize((text, byts))
    assert actual == realized.decode(encoding)


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_read_symbolic_invalid_bytes(space, encoding):
    byts = proxy_for_type(bytes, "byts")
    with ResumedTracing():
        space.add(len(byts) == 1)
        space.add(byts[0] == 0xFF)
        with pytest.raises(UnicodeDecodeError):
            codecs.getreader(encoding)(io.BytesIO(byts)).read()
