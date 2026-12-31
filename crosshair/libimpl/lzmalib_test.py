import io

import pytest

from crosshair.core import proxy_for_type, realize
from crosshair.tracers import ResumedTracing

lzma = pytest.importorskip("lzma")


@pytest.fixture
def three(space):
    value = proxy_for_type(int, "three")
    with ResumedTracing():
        space.add(value == 3)
    return value


def test_compressor_accepts_symbolic_preset(three):
    with ResumedTracing():
        compressor = lzma.LZMACompressor(preset=three)
        compressed = compressor.compress(b"hello") + compressor.flush()
    assert lzma.decompress(compressed) == b"hello"


def test_decompressor_accepts_symbolic_options(space):
    compressed = lzma.compress(b"hello")
    memlimit = proxy_for_type(int, "memlimit")
    max_length = proxy_for_type(int, "max_length")
    with ResumedTracing():
        space.add(memlimit == 2**27)
        space.add(max_length == 2)
        decompressor = lzma.LZMADecompressor(memlimit=memlimit)
        assert decompressor.decompress(compressed, max_length) == b"he"


def test_file_accepts_symbolic_preset(three):
    buffer = io.BytesIO()
    with ResumedTracing():
        with lzma.LZMAFile(buffer, "wb", preset=three) as f:
            f.write(b"hello")
    assert lzma.decompress(buffer.getvalue()) == b"hello"


def test_filters_accept_nested_symbolics(three):
    filters = [{"id": lzma.FILTER_LZMA2, "preset": 3}]
    symbolic_filters = [{"id": lzma.FILTER_LZMA2, "preset": three}]
    with ResumedTracing():
        compressed = lzma.compress(
            b"hello", format=lzma.FORMAT_RAW, filters=symbolic_filters
        )
        decompressed = lzma.decompress(
            compressed, format=lzma.FORMAT_RAW, filters=symbolic_filters
        )
    assert compressed == lzma.compress(
        b"hello", format=lzma.FORMAT_RAW, filters=filters
    )
    assert decompressed == b"hello"


def test_round_trip_of_symbolic_bytes(space):
    data = proxy_for_type(bytes, "data")
    with ResumedTracing():
        space.add(len(data) == 2)
        result = lzma.decompress(lzma.compress(data))
    assert result == realize(data)
