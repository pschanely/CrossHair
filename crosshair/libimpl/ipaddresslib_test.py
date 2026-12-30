import ipaddress

import pytest

from crosshair.core import proxy_for_type
from crosshair.core_and_libs import standalone_statespace
from crosshair.statespace import CANNOT_CONFIRM, CONFIRMED, POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing

_ADDRESS = "10.0.0.1"
_ADDRESS_INT = int(ipaddress.ip_address(_ADDRESS))


def test_address_arithmetic(space):
    number = proxy_for_type(int, "number")
    with ResumedTracing():
        space.add(0 <= number)
        space.add(number < 100)
        address = ipaddress.IPv4Address(number)
        assert space.is_possible(int(address) == 5)
        assert space.is_possible(int(address) == 6)
        assert not space.is_possible(int(address + 1) != number + 1)
        assert not space.is_possible(int(address - 1) != number - 1)


@pytest.mark.parametrize(
    "make, value",
    [
        (ipaddress.IPv4Network, _ADDRESS),
        (ipaddress.IPv4Network, _ADDRESS_INT),
        (ipaddress.IPv6Network, _ADDRESS_INT),
        (ipaddress.IPv6Network, "2001:db8::/32"),
        (ipaddress.IPv4Interface, _ADDRESS),
        (ipaddress.ip_network, "10.0.0.0/8"),
        (ipaddress.ip_network, _ADDRESS_INT),
        (ipaddress.ip_interface, _ADDRESS_INT),
        (lambda v: ipaddress.ip_network((v, 32)), _ADDRESS_INT),
        (lambda v: ipaddress.ip_interface((v, 24)), _ADDRESS),
        (lambda v: ipaddress.ip_network(("10.0.0.0", v)), 8),
    ],
)
def test_networks_from_symbolics(space, make, value):
    symbolic = proxy_for_type(type(value), "symbolic")
    with ResumedTracing():
        space.add(symbolic == value)
        assert make(symbolic) == make(value)


def test_network_address_stays_symbolic(space):
    number = proxy_for_type(int, "number")
    with ResumedTracing():
        space.add(0 <= number)
        space.add(number < 2**32)
        address = ipaddress.ip_network(number).network_address
        assert space.is_possible(int(address) == 5)
        assert space.is_possible(int(address) == 6)


@pytest.mark.parametrize(
    "network_type, address, prefixlen, masks",
    [
        (ipaddress.IPv4Network, "10.0.0.0", 24, ["24", "255.255.255.0", "0.0.0.255"]),
        (ipaddress.IPv6Network, "2001:db8::", 64, ["64"]),
    ],
)
def test_symbolic_masks_are_not_cached(network_type, address, prefixlen, masks):
    original_cache = dict(network_type._netmask_cache)
    for mask in masks:
        with standalone_statespace as space:
            symbolic = proxy_for_type(str, "symbolic")
            space.add(symbolic == mask)
            network = network_type((address, symbolic))
            assert network == network_type((address, prefixlen))
    assert network_type._netmask_cache == original_cache


@pytest.mark.parametrize("mask", ["33", "255.0.255.0", "x", ""])
def test_invalid_symbolic_mask(space, mask):
    symbolic = proxy_for_type(str, "symbolic")
    with ResumedTracing():
        space.add(symbolic == mask)
        with pytest.raises(ipaddress.NetmaskValueError):
            ipaddress.IPv4Network(("10.0.0.0", symbolic))


def test_symbolic_mask_is_deterministic():
    def f(mask: str) -> bool:
        """
        pre: len(mask) == 1
        post: _
        """
        try:
            network = ipaddress.ip_network(("0.0.0.0", mask))  # type: ignore[arg-type]
        except ValueError:
            return True
        return network.prefixlen <= 9

    check_states(f, CANNOT_CONFIRM)


def test_network_from_int_confirmed():
    def f(number: int) -> bool:
        """
        pre: 0 <= number < 2**32
        post: _
        """
        return ipaddress.ip_network(number).prefixlen == 32

    check_states(f, CONFIRMED)


def test_network_from_int_counterexample():
    def f(number: int) -> bool:
        """
        pre: 0 <= number < 2**32
        post: _
        """
        network = ipaddress.ip_network(number)
        return network.network_address != ipaddress.ip_address("10.1.2.3")

    check_states(f, POST_FAIL)
