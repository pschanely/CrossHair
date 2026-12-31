import ipaddress
import sys

import pytest

from crosshair.behavior_compare import compare_results
from crosshair.options import AnalysisOptionSet
from crosshair.test_util import assert_comparisons_hold


def check_ip_network(address: int):
    """post: _"""
    return compare_results(ipaddress.ip_network, address)


def check_ip_interface(address: int):
    """post: _"""
    return compare_results(ipaddress.ip_interface, address)


def check_ip_network_with_prefix(prefix: int):
    """post: _"""
    return compare_results(ipaddress.ip_network, ("0.0.0.0", prefix))


def check_ipv4_network_prefix(prefix: str):
    """
    pre: len(prefix) <= 2
    post: _
    """
    return compare_results(lambda p: ipaddress.IPv4Network("0.0.0.0/" + p), prefix)


def check_ipv6_network_prefix(prefix: str):
    """
    pre: len(prefix) <= 2
    post: _
    """
    return compare_results(lambda p: ipaddress.IPv6Network("::/" + p), prefix)


def check_ipv4_address_add(address: int, offset: int):
    """post: _"""
    return compare_results(lambda a, o: ipaddress.IPv4Address(a) + o, address, offset)


# This is the only real test definition.
# It runs crosshair on each of the "check" functions defined above.
@pytest.mark.parametrize("fn_name", [fn for fn in dir() if fn.startswith("check_")])
def test_builtin(fn_name: str) -> None:
    fn = getattr(sys.modules[__name__], fn_name)
    assert_comparisons_hold(fn, AnalysisOptionSet(max_uninteresting_iterations=50))
