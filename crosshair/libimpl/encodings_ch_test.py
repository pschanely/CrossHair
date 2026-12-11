import codecs
import sys
from io import BytesIO

import pytest  # type: ignore

from crosshair.behavior_compare import ResultComparison, compare_results
from crosshair.test_util import assert_comparisons_hold

_ERROR_HANDLERS = ["strict", "replace", "ignore"]

# crosshair: max_iterations=20


def check_encode_ascii(string: str, errors: str) -> ResultComparison:
    """
    pre: errors in _ERROR_HANDLERS
    post: _
    """
    return compare_results(lambda s, e: s.encode("ascii", e), string, errors)


def check_encode_latin1(string: str, errors: str) -> ResultComparison:
    """
    pre: errors in _ERROR_HANDLERS
    post: _
    """
    return compare_results(lambda s, e: s.encode("latin1", e), string, errors)


def check_encode_utf8(string: str, errors: str) -> ResultComparison:
    """
    pre: errors in _ERROR_HANDLERS
    post: _
    """
    return compare_results(lambda s, e: s.encode("utf8", e), string, errors)


def check_encode_utf8_surrogates(string: str, errors: str) -> ResultComparison:
    """
    pre: errors in _ERROR_HANDLERS + ["surrogateescape", "surrogatepass"]
    pre: any(0xD800 <= ord(c) <= 0xDFFF for c in string)
    post: _
    """
    # crosshair: max_iterations=100
    return compare_results(lambda s, e: s.encode("utf8", e), string, errors)


def check_decode_ascii(bytestring: bytes, errors: str) -> ResultComparison:
    """
    pre: errors in _ERROR_HANDLERS
    post: _
    """
    return compare_results(lambda b, e: b.decode("ascii", e), bytestring, errors)


def check_decode_latin1(bytestring: bytes, errors: str) -> ResultComparison:
    """
    pre: errors in _ERROR_HANDLERS
    post: _
    """
    return compare_results(lambda b, e: b.decode("latin1", e), bytestring, errors)


def check_decode_utf8(bytestring: bytes, errors: str) -> ResultComparison:
    """
    pre: errors in _ERROR_HANDLERS
    post: _
    """
    # crosshair: max_iterations=200
    return compare_results(lambda b, e: b.decode("utf8", e), bytestring, errors)


# TODO add handling for BytesIO(SymbolicBytes())
# def check_stream_decode_utf8(bytestring: bytes, errors: str) -> ResultComparison:
#     """
#     pre: errors in _ERROR_HANDLERS
#     post: _
#     """
#     def read_stream(b, e):
#         return codecs.getreader("utf8")(BytesIO(b), e).read()
#     return compare_results(read_stream, bytestring, errors)


# This is the only real test definition.
# It runs crosshair on each of the "check" functions defined above.
@pytest.mark.parametrize("fn_name", [fn for fn in dir() if fn.startswith("check_")])
def test_builtin(fn_name: str) -> None:
    fn = getattr(sys.modules[__name__], fn_name)
    assert_comparisons_hold(fn)
