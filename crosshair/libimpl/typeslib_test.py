from collections import OrderedDict, defaultdict
from types import MappingProxyType
from typing import Dict

import pytest

from crosshair import ResumedTracing
from crosshair.core import deep_realize, proxy_for_type
from crosshair.libimpl.builtinslib import SymbolicInt


def test_mappingproxy_repr(space):
    d = proxy_for_type(MappingProxyType[int, int], "d")
    with ResumedTracing():
        assert repr(d).startswith("mappingproxy(")


def _self_referential_dict():
    d: dict = {}
    d["self"] = MappingProxyType(d)
    return d


@pytest.mark.parametrize(
    "mapping",
    [OrderedDict(a=1), defaultdict(int, a=1), _self_referential_dict()],
)
def test_mappingproxy_repr_matches_cpython(space, mapping):
    proxy = MappingProxyType(mapping)
    expected = repr(proxy)
    with ResumedTracing():
        assert repr(proxy) == expected


def test_mappingproxy_deep_realize_keeps_mapping_type(space):
    orig = MappingProxyType(OrderedDict(a=1))
    copy = deep_realize(orig)
    assert repr(copy) == repr(orig)


def test_mappingproxy_deep_realize(space):
    inner = proxy_for_type(Dict[int, int], "inner")
    with ResumedTracing():
        space.add(len(inner) == 1)
        key = next(iter(inner.keys()))
    assert type(key) is SymbolicInt
    orig = MappingProxyType(inner)
    assert type(orig) is MappingProxyType
    copy = deep_realize(orig)
    assert type(copy) is MappingProxyType
    with ResumedTracing():
        val_from_orig = orig[key]
        realized_key = deep_realize(key)
    val_from_copy = copy[realized_key]
    assert type(val_from_orig) is SymbolicInt
    assert type(val_from_copy) is int
