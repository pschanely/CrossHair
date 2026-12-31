import copy
import math
import operator
import random
import sys
import warnings

import pytest

import crosshair
from crosshair.core import analyze_function, run_checkables
from crosshair.core_and_libs import proxy_for_type, standalone_statespace
from crosshair.libimpl.randomlib import ExplicitRandom
from crosshair.options import AnalysisOptionSet
from crosshair.statespace import CANNOT_CONFIRM, CONFIRMED, POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import NoTracing, ResumedTracing

_REPLAY_OPTIONS = AnalysisOptionSet(per_condition_timeout=16, per_path_timeout=5)


def test_ExplicitRandom():
    rng = ExplicitRandom([1, 2])
    assert rng.randrange(0, 10) == 1
    assert rng.choice(["a", "b", "c"]) == "c"
    assert rng.choice(["a", "b", "c"]) == "a"
    assert rng.random() == 0.0
    assert repr(rng) == "crosshair.libimpl.randomlib.ExplicitRandom([1, 2, 0, 0.0])"


def test_ExplicitRandom_copy():
    rng = ExplicitRandom([1, 2])
    (rng2,) = copy.deepcopy([rng])
    assert rng.randint(0, 5) == 1
    assert rng2.randint(0, 5) == 1
    assert rng.randint(0, 5) == 2
    assert rng2.randint(0, 5) == 2


def test_ExplicitRandom_deepcopy_shares_values_generated_later():
    rng = ExplicitRandom([], 0, lambda c: 3, lambda: 0.5)
    rng2 = copy.deepcopy(rng)
    assert rng2.random() == 0.5
    assert rng2.randint(0, 5) == 3
    assert rng.random() == 0.5
    assert rng.randint(0, 5) == 3


def test_proxy_random_deepcopy_stays_symbolic():
    with standalone_statespace as space:
        rng = proxy_for_type(random.Random, "rng")
        with NoTracing():
            rng2 = copy.deepcopy(rng)
        val = rng2.random()
        with ResumedTracing():
            assert space.is_possible(val == 0.0)
            assert space.is_possible(val == 0.5)
            assert not space.is_possible(rng.random() != val)


@pytest.mark.parametrize("first, second", [(10, 1), (1, 2)])
def test_proxy_random_copy_with_different_bound(first, second):
    def f(r: random.Random):
        """post: _ == 0"""
        other = copy.copy(r)
        r.randrange(first)
        return other.randrange(second)

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.parametrize(
    "first, second",
    [
        (lambda r: r.getrandbits(1), lambda r: r.randrange(2)),
        (lambda r: r.randrange(2), lambda r: r.getrandbits(1)),
        (lambda r: r.randrange(2), lambda r: r.random()),
        (lambda r: r.random(), lambda r: r.randrange(2)),
    ],
)
def test_proxy_random_copy_with_different_method(first, second):
    def f(r: random.Random):
        """post: _"""
        other = copy.copy(r)
        return first(r) == second(other)

    check_states(f, CANNOT_CONFIRM)


def test_proxy_random_copy_repeats_draw():
    def f(r: random.Random):
        """post: _"""
        other = copy.copy(r)
        return r.randrange(10) == other.randrange(10)

    check_states(f, CONFIRMED)


def test_symbolic_random_arg():
    def f(r: random.Random) -> float:
        """post: _ == 0.0"""
        return r.random()

    check_states(f, POST_FAIL)


def test_proxy_random():
    with standalone_statespace as space:
        rng = proxy_for_type(random.Random, "rng")
        i = rng.randrange(5, 10)
        with ResumedTracing():
            assert space.is_possible(i == 5)
            assert space.is_possible(i == 9)
            assert not space.is_possible(i == 4)


def test_global_randrange():
    assert random.randrange(10, 20, 5) in (10, 15)  # confirm we've got the args right

    def f():
        """post: _ in (10, 15)"""
        return random.randrange(10, 20, 5)

    check_states(f, CONFIRMED)


def test_global_randrange_only_upperbound():
    assert random.randrange(2) in (0, 1)  # confirm we've got the args right

    def f():
        """post: _ in (0, 1)"""
        return random.randrange(2)

    check_states(f, CONFIRMED)


@pytest.mark.demo
def test_randrange():
    def f():
        """
        Can random.randrange() produce the first value in the range?

        Replay the counterexample:
            with crosshair.patch_to_return({random.Random._randbelow_with_getrandbits: [0]}):
                f()

        post: _ != 10
        """
        return random.randrange(10, 20)

    (message,) = run_checkables(analyze_function(f, _REPLAY_OPTIONS))
    assert message.state == POST_FAIL
    patch = (
        "crosshair.patch_to_return({random.Random._randbelow_with_getrandbits: [0]})"
    )
    assert message.message == f"false when calling f() with {patch} (which returns 10)"
    with eval(patch, {"crosshair": crosshair, "random": random}):
        assert f() == 10


@pytest.mark.demo
def test_uniform():
    assert 10.0 <= random.uniform(10, 20) <= 20.0  # confirm we've got the args right

    def f():
        """
        Can random.uniform() produce the midpoint of the interval?

        Replay the counterexample:
            with crosshair.patch_to_return({random.Random.random: [0.5]}):
                f()

        post: _ != 15.0
        """
        return random.uniform(10, 20)

    check_states(f, POST_FAIL)


def test_global_uniform_inverted_args():
    assert -2.0 <= random.uniform(10, -2) <= 10.0  # confirm we've got the args right

    def f():
        """post: -2.0 <= _ <= 10.0"""
        return random.uniform(10, -2)

    check_states(f, CONFIRMED)


def test_global_getrandbits():
    assert 0 <= random.getrandbits(3) < 8

    def f():
        """post: 0<= _ < 8"""
        return random.getrandbits(3)

    check_states(f, CONFIRMED)


@pytest.mark.parametrize("use_proxy", [False, True], ids=["global", "proxy"])
def test_randrange_reaches_each_result(use_proxy):
    for args in ((10, 0, -1), (2, 12, 3)):
        for expected in range(*args):

            def f(r: random.Random):
                """post: _"""
                return (r if use_proxy else random).randrange(*args) != expected

            check_states(f, POST_FAIL)


class _FloatIndex:
    def __index__(self):
        return 1.5


@pytest.mark.parametrize("use_proxy", [False, True], ids=["global", "proxy"])
@pytest.mark.parametrize(
    "method, args, exception",
    [
        ("randint", (5, 3), ValueError),
        ("randrange", (0,), ValueError),
        ("randrange", (-3,), ValueError),
        ("randrange", (5, None, 2), TypeError),
        ("randrange", (1.5,), TypeError if sys.version_info >= (3, 12) else ValueError),
        ("getrandbits", (-1,), ValueError),
        ("getrandbits", (1.5,), TypeError),
        ("getrandbits", (_FloatIndex(),), TypeError),
    ],
)
@pytest.mark.filterwarnings(
    r"ignore:randrange\(\) will raise TypeError:DeprecationWarning"
)
def test_random_invalid_arguments(use_proxy, method, args, exception):
    def f(r: random.Random):
        """post: _"""
        try:
            getattr(r if use_proxy else random, method)(*args)
        except exception:
            return True
        return False

    check_states(f, CONFIRMED)


@pytest.mark.parametrize("use_proxy", [False, True], ids=["global", "proxy"])
def test_getrandbits_symbolic_width(use_proxy):
    def f(r: random.Random, k: int):
        """
        pre: -1 <= k <= 1
        post: _
        """
        try:
            result = (r if use_proxy else random).getrandbits(k)
        except ValueError:
            return k == -1
        return (k == 0 and result == 0) or (k == 1 and 0 <= result <= 1)

    check_states(f, CONFIRMED)


@pytest.mark.parametrize("use_proxy", [False, True], ids=["global", "proxy"])
def test_uniform_with_nan(use_proxy):
    def f(r: random.Random):
        """post: math.isnan(_)"""
        return (r if use_proxy else random).uniform(0.0, float("nan"))

    check_states(f, CONFIRMED)


def test_shuffle_replay():
    def shuffle(r):
        values = [0, 1, 2]
        r.shuffle(values)
        return values

    def f_proxy(r: random.Random):
        """post: _ != [2, 1, 0]"""
        return shuffle(r)

    check_states(f_proxy, POST_FAIL)

    def f():
        """post: _ != [2, 1, 0]"""
        return shuffle(random)

    (message,) = run_checkables(analyze_function(f, _REPLAY_OPTIONS))
    assert message.state == POST_FAIL
    patch = message.message.split(" with ", 1)[1].split(" (which returns ", 1)[0]
    assert "random.Random._randbelow_with_getrandbits: [0, 1]" in patch
    with eval(patch, {"crosshair": crosshair, "random": random}):
        assert f() == [2, 1, 0]


@pytest.mark.parametrize("use_proxy", [False, True], ids=["global", "proxy"])
def test_randrange_symbolic_cap(use_proxy):
    def f(r: random.Random, n: int):
        """
        pre: n > 0
        post: 1 <= _ <= n
        """
        return (r if use_proxy else random).randrange(n, 0, -1)

    check_states(f, CONFIRMED)


@pytest.mark.parametrize("use_proxy", [False, True], ids=["global", "proxy"])
def test_getrandbits_negative_symbolic_width(use_proxy):
    def f(r: random.Random, k: int):
        """
        pre: -1_000_000 <= k < 0
        post: _
        """
        try:
            (r if use_proxy else random).getrandbits(k)
        except ValueError:
            return True
        return False

    check_states(f, CONFIRMED)


@pytest.mark.parametrize("use_proxy", [False, True], ids=["global", "proxy"])
def test_getrandbits_accepts_index_objects(use_proxy):
    class Two:
        def __index__(self):
            return 2

    def f(r: random.Random):
        """post: 0 <= _ < 4"""
        return (r if use_proxy else random).getrandbits(Two())  # type: ignore

    check_states(f, CONFIRMED)


def test_operator_index_realizes_symbolics(space):
    i = proxy_for_type(int, "i")
    with ResumedTracing():
        space.add(0 <= i)
        space.add(i < 3)
        indexed = operator.index(i)
    assert type(indexed) is int


@pytest.mark.skipif(sys.version_info >= (3, 11), reason="choice checks for emptiness")
def test_choice_empty_with_proxy():
    def f(r: random.Random):
        """post: _ != 1"""
        try:
            r.choice([])
        except IndexError:
            return r.choice([0, 1])
        return 0

    check_states(f, POST_FAIL)


@pytest.mark.parametrize("count, exception", [(-1, ValueError), (1.5, TypeError)])
def test_randrange_replay_after_invalid_bit_count(count, exception):
    def f():
        """post: _ != 0"""
        try:
            random.getrandbits(count)
        except exception:
            return random.randrange(2)
        return None

    (message,) = run_checkables(analyze_function(f, _REPLAY_OPTIONS))
    assert message.state == POST_FAIL
    patch = message.message.split(" with ", 1)[1].split(" (which returns ", 1)[0]
    with eval(patch, {"crosshair": crosshair, "random": random}):
        assert f() == 0


def test_randrange_keeps_symbolic_arguments(space):
    rng = proxy_for_type(random.Random, "rng")
    start = proxy_for_type(int, "start")
    step = proxy_for_type(int, "step")
    with ResumedTracing():
        space.add(0 <= start)
        space.add(start < 3)
        space.add(1 < step)
        space.add(step < 4)
        result = rng.randrange(start, start + 6, step)
        for expected in range(7):
            assert space.is_possible(result == expected)
        assert not space.is_possible(result < 0)
        assert not space.is_possible(result > 6)
        assert space.is_possible(start == 0)
        assert space.is_possible(start == 2)
        assert space.is_possible(step == 2)
        assert space.is_possible(step == 3)


def test_randint_keeps_symbolic_arguments(space):
    rng = proxy_for_type(random.Random, "rng")
    a = proxy_for_type(int, "a")
    with ResumedTracing():
        result = rng.randint(a, a + 3)
        assert space.is_possible(result == a)
        assert space.is_possible(result == a + 3)
        assert not space.is_possible(result < a)
        assert not space.is_possible(result > a + 3)
        assert space.is_possible(a == 0)
        assert space.is_possible(a == 100)


def test_randint_symbolic_bounds():
    def f(a: int, b: int):
        """
        pre: a <= b
        post: a <= _ <= b
        """
        return random.randint(a, b)

    check_states(f, CONFIRMED)


def test_randrange_symbolic_default_step(space):
    rng = proxy_for_type(random.Random, "rng")
    step = proxy_for_type(int, "step")
    with ResumedTracing():
        space.add(step == 1)
        result = rng.randrange(5, step=step)
        assert space.is_possible(result == 0)
        assert space.is_possible(result == 4)


def test_randrange_symbolic_step_without_stop(space):
    rng = proxy_for_type(random.Random, "rng")
    step = proxy_for_type(int, "step")
    with ResumedTracing():
        space.add(step == 2)
        with pytest.raises(TypeError, match="Missing a non-None stop argument"):
            rng.randrange(5, step=step)


def _outcome(fn, args):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            fn(*args)
            error = None
        except Exception as exc:
            error = (type(exc), str(exc))
    return error, [(w.category, str(w.message), w.filename) for w in caught]


@pytest.mark.parametrize("symbolic", [False, True], ids=["concrete", "symbolic"])
@pytest.mark.parametrize(
    "method, args",
    [
        ("randrange", (0,)),
        ("randrange", (-3,)),
        ("randrange", (1.5,)),
        ("randrange", (2.0,)),
        ("randrange", (5, None, 2)),
        ("randrange", (5, None, True)),
        ("randrange", (5, 5)),
        ("randrange", (5, 3)),
        ("randrange", (0, 2.5)),
        ("randrange", (0, 2.0)),
        ("randrange", (0, 10, 0)),
        ("randrange", (0, 10, -1)),
        ("randrange", (10, 0, 2)),
        ("randrange", (0, 3, 1.5)),
        ("randrange", (0, 3, 2.0)),
        ("randrange", (_FloatIndex(),)),
        ("randrange", ("5",)),
        ("randint", (5, 3)),
        ("randint", (1.5, 3)),
        ("randint", (1, 3.5)),
    ],
)
def test_random_argument_errors_match_cpython(space, symbolic, method, args):
    expected = _outcome(getattr(random.Random(), method), args)
    rng = proxy_for_type(random.Random, "rng")
    if symbolic:
        symbolic_args = []
        for idx, arg in enumerate(args):
            if type(arg) is int:
                symbolic_arg = proxy_for_type(int, f"arg{idx}")
                with ResumedTracing():
                    space.add(symbolic_arg == arg)
                arg = symbolic_arg
            symbolic_args.append(arg)
        args = tuple(symbolic_args)
    with ResumedTracing():
        actual = _outcome(getattr(rng, method), args)
    assert actual == expected
