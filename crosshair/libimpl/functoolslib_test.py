import functools
import operator
import pickle
import sys

import pytest

from crosshair.core import proxy_for_type, standalone_statespace
from crosshair.libimpl.builtinslib.strings import LazyIntSymbolicStr
from crosshair.tracers import NoTracing, ResumedTracing


def test_partial(space):
    abc = LazyIntSymbolicStr(list(map(ord, "abc")))
    xyz = LazyIntSymbolicStr(list(map(ord, "xyz")))
    with ResumedTracing():
        joiner = functools.partial(str.join, ",")
        ret = joiner([abc, xyz])
        assert ret == "abc,xyz"


def test_partial_is_interceptable(space):
    x = proxy_for_type(str, "x")
    y = proxy_for_type(str, "y")
    with ResumedTracing():
        joiner = functools.partial(str.startswith, x)
        # Ensure we don't explode
        list(map(joiner, ["foo", y]))


def test_partial_is_inspectable(space):
    with ResumedTracing():
        is_positive = functools.partial(operator.lt, 0)
        assert isinstance(is_positive, functools.partial)
        assert is_positive.func is operator.lt
        assert is_positive.args == (0,)
        assert is_positive.keywords == {}
    assert repr(is_positive) == "functools.partial(<built-in function lt>, 0)"


def test_partial_merges_keywords(space):
    with ResumedTracing():
        to_int = functools.partial(int, base=2)
        assert to_int("101") == 5
        assert to_int("101", base=10) == 101


def test_partial_pickles_as_a_plain_partial(space):
    with ResumedTracing():
        is_positive = functools.partial(operator.lt, 0)
    restored = pickle.loads(pickle.dumps(is_positive))
    assert type(restored) is functools.partial
    assert restored(1)


@pytest.mark.skipif(sys.version_info < (3, 14), reason="Placeholder is new in 3.14")
def test_partial_fills_placeholders(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        minus_two = functools.partial(operator.sub, functools.Placeholder, 2)
        assert minus_two(7) == 5
        with pytest.raises(TypeError):
            minus_two()
        difference = minus_two(x)
        assert space.is_possible(difference == 5)
        assert space.is_possible(difference != 5)


def test_reduce():
    with standalone_statespace as space:
        with NoTracing():
            string = LazyIntSymbolicStr(list(map(ord, "12 oofoo 12")))
        ret = functools.reduce(str.strip, [string, "1", "2"])
        assert ret == " oofoo 1"


_global_state = [42]


@functools.lru_cache()
def whaa(x: int) -> int:
    _global_state[0] += 1
    return _global_state[0]


def test_lru_cache_is_ignored():
    _global_state[0] = 42
    with standalone_statespace as space:
        assert whaa(0) == 43
        assert whaa(1) == 44
        assert whaa(1) == 45
