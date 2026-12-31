import zlib

import pytest

from crosshair.core import proxy_for_type
from crosshair.tracers import ResumedTracing


def _compress_streamed(data, zdict=b""):
    compressor = zlib.compressobj(zdict=zdict)
    return compressor.compress(data) + compressor.flush()


def _decompress_streamed(data, zdict=b""):
    decompressor = zlib.decompressobj(zdict=zdict)
    return decompressor.decompress(data) + decompressor.flush()


_DATA = b"crosshair crosshair"
_ZDICT = b"crosshair"
_COMPRESSED = zlib.compress(_DATA)
_COMPRESSED_WITH_ZDICT = _compress_streamed(_DATA, _ZDICT)


@pytest.mark.parametrize("buffer_type", [bytes, bytearray])
@pytest.mark.parametrize(
    "operation, data",
    [
        (zlib.adler32, _DATA),
        (zlib.crc32, _DATA),
        (zlib.compress, _DATA),
        (zlib.decompress, _COMPRESSED),
        (_compress_streamed, _DATA),
        (_decompress_streamed, _COMPRESSED),
        (lambda zdict: _compress_streamed(_DATA, zdict), _ZDICT),
        (lambda zdict: _decompress_streamed(_COMPRESSED_WITH_ZDICT, zdict), _ZDICT),
    ],
    ids=[
        "adler32",
        "crc32",
        "compress",
        "decompress",
        "Compress.compress",
        "Decompress.decompress",
        "compressobj-zdict",
        "decompressobj-zdict",
    ],
)
def test_zlib_on_symbolic_buffer(space, operation, data, buffer_type):
    expected = operation(buffer_type(data))
    buffer = proxy_for_type(buffer_type, "buffer")
    with ResumedTracing():
        space.add(buffer == buffer_type(data))
        result = operation(buffer)
    assert result == expected
