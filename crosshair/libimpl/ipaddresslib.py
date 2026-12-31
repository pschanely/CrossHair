import ipaddress

from crosshair.core import register_patch
from crosshair.libimpl.builtinslib import AnySymbolicStr
from crosshair.tracers import NoTracing

_orig_v4_make_netmask = ipaddress.IPv4Network._make_netmask.__func__  # type: ignore
_orig_v6_make_netmask = ipaddress.IPv6Network._make_netmask.__func__  # type: ignore


# Symbolic strings must not enter the netmask cache, which outlives the current path.
def _v4_make_netmask(cls, arg):
    with NoTracing():
        is_symbolic_str = isinstance(arg, AnySymbolicStr)
    if is_symbolic_str:
        try:
            arg = cls._prefix_from_prefix_string(arg)
        except ipaddress.NetmaskValueError:
            arg = cls._prefix_from_ip_string(arg)
    return _orig_v4_make_netmask(cls, arg)


def _v6_make_netmask(cls, arg):
    with NoTracing():
        is_symbolic_str = isinstance(arg, AnySymbolicStr)
    if is_symbolic_str:
        arg = cls._prefix_from_prefix_string(arg)
    return _orig_v6_make_netmask(cls, arg)


def make_registrations():
    # ipaddress uses a homegrown internal netmask cache.
    # There aren't many netmasks - load all of them (to avoid nondeterminism):
    [ipaddress.IPv6Network._make_netmask(sz) for sz in range(129)]
    [ipaddress.IPv4Network._make_netmask(sz) for sz in range(33)]
    register_patch(_orig_v4_make_netmask, _v4_make_netmask)
    register_patch(_orig_v6_make_netmask, _v6_make_netmask)
