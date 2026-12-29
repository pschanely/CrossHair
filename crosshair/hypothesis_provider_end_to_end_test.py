import math
import os
import re

import pytest

pytest.importorskip("hypothesis")  # imported by crosshair.hypothesis_provider

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.internal.conjecture.providers import AVAILABLE_PROVIDERS
from hypothesis.stateful import RuleBasedStateMachine, rule, run_state_machine_as_test

from crosshair.tracers import is_tracing
from crosshair.util import PathTimeout

PROVIDER_PATH = "crosshair.hypothesis_provider.CrossHairPrimitiveProvider"


@pytest.fixture(autouse=True)
def register_backend(monkeypatch):
    monkeypatch.setitem(AVAILABLE_PROVIDERS, "crosshair", PROVIDER_PATH)


def crosshair_settings(**kwargs):
    return settings(backend="crosshair", database=None, deadline=None, **kwargs)


@pytest.mark.smoke
def test_int():
    @crosshair_settings()
    @given(st.integers())
    def hypothesis_test(d: int):
        assert d != 424242

    with pytest.raises(AssertionError, match=re.escape("=424242,")):
        hypothesis_test()


def test_float():
    @crosshair_settings()
    @given(st.floats())
    def hypothesis_test(f: float):
        assert f != 42.42

    with pytest.raises(AssertionError, match=re.escape("=42.42,")):
        hypothesis_test()


def test_float_in_bounds():
    @crosshair_settings()
    @given(st.floats(min_value=0.04, max_value=0.06))
    def hypothesis_test(f: float):
        assert f != 0.05

    with pytest.raises(AssertionError, match=re.escape("=0.05,")):
        hypothesis_test()


def test_float_out_of_bounds():
    @crosshair_settings()
    @given(st.floats(min_value=0.03, max_value=0.04))
    def hypothesis_test(f: float):
        assert f != 0.05

    hypothesis_test()


def test_float_can_produce_nan():
    @crosshair_settings()
    @given(st.floats(allow_nan=True))
    def hypothesis_test(f: float):
        assert not math.isnan(f)

    with pytest.raises(AssertionError):
        hypothesis_test()


def test_string():
    @crosshair_settings()
    @given(st.text(min_size=3, max_size=3))
    def hypothesis_test(s: str):
        assert isinstance(s, str) and len(s) == 3

    hypothesis_test()


def test_list():
    @crosshair_settings()
    @given(st.lists(st.integers()))
    def hypothesis_test(d: list[int]):
        assert d != [42, 123]

    with pytest.raises(AssertionError, match=re.escape("=[42, 123],")):
        hypothesis_test()


def test_set():
    @crosshair_settings()
    @given(st.sets(st.integers()))
    def hypothesis_test(d: set[int]):
        assert d != {42, 123}

    with pytest.raises(AssertionError, match=re.escape("={42, 123},")):
        hypothesis_test()


def test_dict():
    @crosshair_settings()
    @given(st.dictionaries(st.integers(), st.integers()))
    def hypothesis_test(d: dict[int, int]):
        assert d != {42: 123}

    with pytest.raises(AssertionError, match=re.escape("={42: 123},")):
        hypothesis_test()


def test_date():
    @crosshair_settings(suppress_health_check=[HealthCheck.too_slow])
    @given(st.dates())
    def f(d):
        pass

    f()


def test_bool_probabilities():
    # Regression test for https://github.com/pschanely/hypothesis-crosshair/issues/18

    @run_state_machine_as_test
    @crosshair_settings()
    class IntListRules(RuleBasedStateMachine):
        @rule()
        def a(self):
            pass

        @rule()
        def b(self):
            pass


def test_proxy_intolerance():
    @crosshair_settings()
    @given(st.text())
    def f(t):
        # ideally we keep this up-to-date with some C function that will not accept symbolics:
        os.fspath(t)

    f()


def test_datetimes_can_generate_in_few_iterations():
    @given(st.datetimes())
    @crosshair_settings(max_examples=10)
    def f(n):
        raise Exception("generated one")

    with pytest.raises(Exception, match="generated one"):
        f()


def test_nonrepresentable_float_bound_is_not_reported_as_invalid_argument():
    # Regression for https://github.com/pschanely/CrossHair/issues/491:
    # a real-approximated symbolic float can realize to a value with no exact
    # IEEE-double representation. Feeding it to st.floats(width=64) used to leak
    # a spurious InvalidArgument out of the provider. Here (n + 1) / n is such a
    # value for every n in range (1 + 1/n rounds to 1.0, but is not equal to it).
    @crosshair_settings(max_examples=5)
    @given(st.integers(min_value=10**20, max_value=10**21))
    def hypothesis_test(n):
        x = (n + 1) / n
        st.floats(min_value=x, width=64)

    hypothesis_test()


def test_incomplete_exhaustion_does_not_claim_verified():
    @given(st.integers())
    @crosshair_settings(max_examples=10)
    def f(n):
        if n > 10:
            if is_tracing():
                raise PathTimeout
            else:
                assert False, "hypothesis will find this error"

    try:
        f()
    except AssertionError as e:
        exc_text = str(e) + " ".join(e.__notes__)
        assert "please send them a bug report" not in exc_text
