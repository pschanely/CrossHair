import codecs
import functools

from crosshair import NoTracing, register_patch
from crosshair.core import class_with_realized_methods, realize, with_realized_args
from crosshair.libimpl.encodings import codec_search


@functools.lru_cache(maxsize=None)
def _with_realized_codec_args(c: codecs.CodecInfo) -> codecs.CodecInfo:
    return codecs.CodecInfo(
        with_realized_args(c.encode),
        with_realized_args(c.decode),
        streamreader=class_with_realized_methods(c.streamreader),
        streamwriter=class_with_realized_methods(c.streamwriter),
        incrementalencoder=class_with_realized_methods(c.incrementalencoder),
        incrementaldecoder=class_with_realized_methods(c.incrementaldecoder),
        name=c.name,
    )


def _realize_codec_arg(value: str, description: str) -> str:
    """Realize a string argument, validating it like the native codec functions."""
    with NoTracing():
        value = realize(value)
        if not isinstance(value, str):
            typename = "None" if value is None else type(value).__name__
            raise TypeError(f"{description} must be str, not {typename}")
        if "\x00" in value:
            raise ValueError("embedded null character")
        return value


def _decode(obj, encoding="utf-8", errors="strict"):
    encoding = _realize_codec_arg(encoding, "decode() argument 'encoding'")
    errors = _realize_codec_arg(errors, "decode() argument 'errors'")
    out, _len_consumed = _getdecoder(encoding)(obj, errors)
    return out


def _encode(obj, encoding="utf-8", errors="strict"):
    encoding = _realize_codec_arg(encoding, "encode() argument 'encoding'")
    errors = _realize_codec_arg(errors, "encode() argument 'errors'")
    out, _len_consumed = _getencoder(encoding)(obj, errors)
    return out


def _getencoder(encoding):
    return _lookup(encoding).encode


def _getdecoder(encoding):
    return _lookup(encoding).decode


def _getincrementaldecoder(encoding):
    return _lookup(encoding).incrementaldecoder


def _getincrementalencoder(encoding):
    return _lookup(encoding).incrementalencoder


def _getreader(encoding):
    return _lookup(encoding).streamreader


def _getwriter(encoding):
    return _lookup(encoding).streamwriter


def _lookup(encoding: str) -> codecs.CodecInfo:
    encoding = _realize_codec_arg(encoding, "lookup() argument")
    with NoTracing():
        try:
            return codecs.lookup("crosshair_" + encoding)
        except LookupError:
            return _with_realized_codec_args(codecs.lookup(encoding))  # type: ignore[arg-type]


def make_registrations() -> None:
    codecs.register(codec_search)
    register_patch(codecs.decode, _decode)
    register_patch(codecs.getencoder, _getencoder)
    register_patch(codecs.getdecoder, _getdecoder)
    register_patch(codecs.getincrementalencoder, _getincrementalencoder)
    register_patch(codecs.getincrementaldecoder, _getincrementaldecoder)
    register_patch(codecs.getreader, _getreader)
    register_patch(codecs.getwriter, _getwriter)
    register_patch(codecs.encode, _encode)
    register_patch(codecs.lookup, _lookup)
