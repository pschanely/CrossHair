import binascii
import sys

import pytest

from crosshair.behavior_compare import compare_results
from crosshair.options import AnalysisOptionSet
from crosshair.test_util import assert_comparisons_hold


def check_b2a_base64(byts: bytes, newline: bool):
    """post: _"""
    return compare_results(binascii.b2a_base64, byts, newline=newline)


def check_a2b_base64(byts: bytes, strict_mode: bool):
    """post: _"""
    kw = {"strict_mode": strict_mode} if sys.version_info >= (3, 11) else {}
    return compare_results(binascii.a2b_base64, byts, **kw)


if sys.version_info >= (3, 11):

    def check_a2b_base64_strict(byts: bytes):
        """post: _"""
        return compare_results(binascii.a2b_base64, byts, strict_mode=True)


if sys.version_info >= (3, 15):

    def check_a2b_base64_unpadded(byts: bytes):
        """post: _"""
        return compare_results(binascii.a2b_base64, byts, padded=False)

    def check_a2b_base64_alphabet(byts: bytes):
        """post: _"""
        return compare_results(
            binascii.a2b_base64, byts, alphabet=binascii.URLSAFE_BASE64_ALPHABET
        )

    def check_b2a_base32(byts: bytes):
        """post: _"""
        return compare_results(binascii.b2a_base32, byts)

    def check_b2a_base32_unpadded(byts: bytes):
        """post: _"""
        return compare_results(binascii.b2a_base32, byts, padded=False)

    def check_b2a_base32_wrapped(byts: bytes):
        """post: _"""
        return compare_results(binascii.b2a_base32, byts, wrapcol=8)

    def check_a2b_base32(byts: bytes):
        """post: _"""
        return compare_results(binascii.a2b_base32, byts)

    def check_a2b_base32_unpadded(byts: bytes):
        """post: _"""
        return compare_results(binascii.a2b_base32, byts, padded=False)

    def check_a2b_base32_hex_alphabet(byts: bytes):
        """post: _"""
        return compare_results(
            binascii.a2b_base32, byts, alphabet=binascii.BASE32HEX_ALPHABET
        )


# This is the only real test definition.
# It runs crosshair on each of the "check" functions defined above.
@pytest.mark.parametrize("fn_name", [fn for fn in dir() if fn.startswith("check_")])
def test_builtin(fn_name: str) -> None:
    fn = getattr(sys.modules[__name__], fn_name)
    assert_comparisons_hold(fn, AnalysisOptionSet(max_uninteresting_iterations=50))
