import random
import time

from crosshair import smt
from crosshair.core import Patched
from crosshair.pathing_oracle import ConstrainedOracle, PreferNegativeOracle
from crosshair.statespace import (
    RootNode,
    SimpleStateSpace,
    StateSpace,
    StateSpaceContext,
    WorstResultNode,
)
from crosshair.tracers import COMPOSITE_TRACER, NoTracing


def test_constrained_oracle():
    oracle = ConstrainedOracle(PreferNegativeOracle())
    x = smt.const("x", smt.int_sort)
    root = RootNode()
    space = SimpleStateSpace()
    oracle.pre_path_hook(space)
    oracle.prefer(x >= 7)
    rand = random.Random()
    assert oracle.decide(root, WorstResultNode(rand, x < 7, None), None) == 0.0
    assert oracle.decide(root, WorstResultNode(rand, x >= 3, None), None) == 1.0
    assert oracle.decide(root, WorstResultNode(rand, x == 7, None), None) == 0.25


def _realize_with_preference(preference_for, setup=lambda space, x: None):
    x = smt.const("x", smt.int_sort)
    oracle = ConstrainedOracle(PreferNegativeOracle())
    root = RootNode()
    root.pathing_oracle = oracle
    space = StateSpace(time.monotonic() + 1000, float("+inf"), root)
    with Patched(), StateSpaceContext(space), COMPOSITE_TRACER, NoTracing():
        setup(space, x)
        oracle.prefer(preference_for(x))
        choices_before = len(space.choices_made)
        realized = space.find_model_value(x)
        assert len(space.choices_made) == choices_before + 1
        return realized


def test_constrained_oracle_realizes_preferred_value():
    assert _realize_with_preference(lambda x: x == 4242) == 4242


def test_constrained_oracle_preference_overrides_known_model():
    def setup(space, x):
        space.add(x < 5000)
        assert space.witness() is not None

    assert _realize_with_preference(lambda x: x == 4242, setup) == 4242


def test_constrained_oracle_ignores_unsatisfiable_preference():
    def setup(space, x):
        space.add(x < 10)

    assert _realize_with_preference(lambda x: x == 4242, setup) < 10


def test_constrained_oracle_discards_preferences_contradicting_the_path():
    oracle = ConstrainedOracle(PreferNegativeOracle())
    x = smt.const("x", smt.int_sort)
    root = RootNode()
    space = SimpleStateSpace()
    oracle.pre_path_hook(space)
    oracle.prefer(x == 20)
    space.add(x < 10)
    rand = random.Random()
    assert oracle.decide(root, WorstResultNode(rand, x < 2, None), None) == 0.25
    assert oracle.diverged
    oracle.prefer(x == 1)
    assert oracle.decide(root, WorstResultNode(rand, x < 2, None), None) == 0.25


def test_constrained_oracle_realization_discards_contradicted_preferences():
    x = smt.const("x", smt.int_sort)
    oracle = ConstrainedOracle(PreferNegativeOracle())
    root = RootNode()
    root.pathing_oracle = oracle
    space = StateSpace(time.monotonic() + 1000, float("+inf"), root)
    with Patched(), StateSpaceContext(space), COMPOSITE_TRACER, NoTracing():
        space.add(x < 10)
        oracle.prefer(x == 4242)
        assert space.find_model_value(x) < 10
    assert oracle.diverged
