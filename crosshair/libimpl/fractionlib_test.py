import math
from fractions import Fraction

from crosshair.core import deep_realize
from crosshair.core_and_libs import proxy_for_type
from crosshair.statespace import POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing, is_tracing
from crosshair.util import CrossHairInternal


def test_fraction_realize(space):
    n = proxy_for_type(int, "n")
    d = proxy_for_type(int, "d")
    with ResumedTracing():
        space.add(d != 0)
        deep_realize(Fraction(n, d))


class UserFraction(Fraction):
    def __int__(self):
        if not is_tracing():
            raise CrossHairInternal("tracing required while in user code")
        return 1

    def __round__(self, *a, **kw):
        if not is_tracing():
            raise CrossHairInternal("tracing required while in user code")
        return super().__round__(*a, **kw)


def test_user_fraction_tracing(space):
    n = proxy_for_type(int, "n")
    d = proxy_for_type(int, "d")
    with ResumedTracing():
        space.add(d != 0)
        fraction = UserFraction(n, d)
        round(fraction)  # (works via with_realized_args)
        int(fraction)  # (custom interception)


def test_fraction_copy_doesnt_realize(space):
    n = proxy_for_type(int, "n")
    with ResumedTracing():
        space.add(n >= 0)
        f1 = Fraction(n, 1)
        f2 = f1.__copy__()
        assert space.is_possible(f2.numerator == 2)
        assert space.is_possible(f2.numerator == 3)


def test_fraction_can_be_one_half() -> None:
    def f(f: Fraction):
        """post:_"""
        return f != Fraction(1, 2)

    check_states(f, POST_FAIL)


def test_int_from_fraction(space) -> None:
    n = proxy_for_type(int, "n")
    d = proxy_for_type(int, "d")
    with ResumedTracing():
        space.add(d > 0)
        space.add(n == d * 3)
        f = Fraction(n, d)
        assert space.is_possible(d == 3)
        assert not space.is_possible(f.denominator != 1)
        truncated_fraction = int(f)
        assert space.is_possible(truncated_fraction == 3)
        assert not space.is_possible(truncated_fraction != 3)


def test_fraction_ceil_does_not_explode(space) -> None:
    f = proxy_for_type(Fraction, "f")
    with ResumedTracing():
        math.ceil(f)


def test_generated_fraction_coprime_invariants(space):
    f = proxy_for_type(Fraction, "f")
    with ResumedTracing():
        assert not space.is_possible(f.denominator <= 0)
        assert not space.is_possible((f.numerator == 0) & (f.denominator != 1))
        assert not space.is_possible((f.numerator == 2) & (f.denominator == 4))
        assert not space.is_possible((f.numerator == -6) & (f.denominator == 9))
        assert space.is_possible((f.numerator == 0) & (f.denominator == 1))
        assert space.is_possible((f.numerator == 55) & (f.denominator == 89))
        assert space.is_possible((f.numerator == -377) & (f.denominator == 610))


def test_generated_fraction_realize_is_reduced(space):
    f = proxy_for_type(Fraction, "f")
    space.solver.set_rlimit(1_000_000)
    r = deep_realize(f)
    assert type(r) is Fraction
    assert r.denominator > 0
    assert math.gcd(r.numerator, r.denominator) == 1


def test_generated_fraction_order_and_negation(space):
    f = proxy_for_type(Fraction, "f")
    with ResumedTracing():
        assert space.is_possible((Fraction(1, 4) < f) & (f < Fraction(1, 3)))
        assert not space.is_possible(f + (-f) != 0)


def test_generated_fraction_reaches_fibonacci_and_arithmetic():
    def reaches_55_89(f: Fraction):
        """post:_"""
        return f != Fraction(55, 89)

    def reaches_mul_target(f: Fraction):
        """post:_"""
        return f * 3 != 2

    def reaches_add_target(f: Fraction):
        """post:_"""
        return f + Fraction(1, 6) != Fraction(1, 2)

    check_states(reaches_55_89, POST_FAIL)
    check_states(reaches_mul_target, POST_FAIL)
    check_states(reaches_add_target, POST_FAIL)


# TODO: The math module is patched with deep_realize, but many of the usual operators may not work. Test.
