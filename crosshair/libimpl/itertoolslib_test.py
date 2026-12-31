import itertools
from typing import List, Tuple

import pytest

from crosshair.core import proxy_for_type, standalone_statespace
from crosshair.statespace import POST_FAIL, MessageType
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing


def test_keyfn_is_intercepted():
    with standalone_statespace as space:
        with NoTracing():
            two = proxy_for_type(int, "two")
        space.add(two == 2)
        ret = list((k, tuple(v)) for k, v in itertools.groupby([1, two, 3.0], type))
        assert ret == [(int, (1, 2)), (float, (3.0,))]


def test_permutations_accepts_a_symbolic_length():
    with standalone_statespace as space:
        with NoTracing():
            r = proxy_for_type(int, "r")
        space.add(r == 2)
        assert list(itertools.permutations([1, 2], r)) == [(1, 2), (2, 1)]


def test_none_selects_the_default_function(space):
    x = proxy_for_type(int, "x")
    with ResumedTracing():
        space.add(x == 2)
        assert list(itertools.accumulate([1, x], None)) == [1, 3]
        assert list(itertools.accumulate([1, x], None, initial=5)) == [5, 6, 8]
        assert list(itertools.filterfalse(None, [0, x, 0])) == [0, 0]
        groups = [(k, list(g)) for k, g in itertools.groupby([2, x, 3], None)]
        assert groups == [(2, [2, 2]), (3, [3])]


@pytest.mark.parametrize(
    "fn,kwargs",
    [
        (itertools.dropwhile, {"predicate": bool, "iterable": [0, 1]}),
        (itertools.filterfalse, {"predicate": bool, "iterable": [0, 1]}),
        (itertools.starmap, {"function": pow, "iterable": [(2, 3)]}),
        (itertools.takewhile, {"predicate": bool, "iterable": [0, 1]}),
    ],
)
def test_positional_only_arguments_reject_keywords(space, fn, kwargs):
    with ResumedTracing():
        with pytest.raises(TypeError):
            fn(**kwargs)


@pytest.mark.demo
def test_accumulate():
    def f(x: int) -> List[int]:
        """
        Does any list of the form [1, x, 3] accumulate to 10?

        post: __return__[-1] != 10  # (false when x == 6)
        """
        return list(itertools.accumulate([1, x, 3]))

    check_states(f, POST_FAIL)


@pytest.mark.demo
def test_product():
    def f(n: int) -> List[Tuple[int, int]]:
        """
        Can 2 rolls of an n-sided die result in 2 and 3?

        post: (2, 3) not in _
        """
        return list(itertools.product(range(1, n), range(1, n)))

    check_states(f, POST_FAIL)
