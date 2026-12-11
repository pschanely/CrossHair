import random

from crosshair import smt
from crosshair.pathing_oracle import (
    ConstrainedOracle,
    PreferNegativeOracle,
    RotatingOracle,
)
from crosshair.statespace import (
    RootNode,
    SimpleStateSpace,
    StateSpaceContext,
    WorstResultNode,
)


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


def test_constrained_oracle_ignores_unsatisfiable_preferences():
    oracle = ConstrainedOracle(PreferNegativeOracle())
    x = smt.const("x", smt.int_sort)
    root = RootNode()
    space = SimpleStateSpace()
    oracle.pre_path_hook(space)
    oracle.prefer(x < x)
    node = WorstResultNode(random.Random(), x < 7, None)
    assert oracle.decide(root, node, None) == 0.25


def test_realization_tries_preferred_value_first():
    space = SimpleStateSpace()
    oracle = ConstrainedOracle(space._root.pathing_oracle)
    space._root.pathing_oracle = oracle
    oracle.pre_path_hook(space)
    x = smt.const("x", smt.int_sort)
    oracle.prefer(x == 123456789)
    with StateSpaceContext(space):
        assert space.find_model_value(x) == 123456789
    assert len(space.choices_made) == 1


def test_realization_ignores_unsatisfiable_preferences():
    space = SimpleStateSpace()
    oracle = ConstrainedOracle(space._root.pathing_oracle)
    space._root.pathing_oracle = oracle
    oracle.pre_path_hook(space)
    x = smt.const("x", smt.int_sort)
    space.add(x > 10)
    oracle.prefer(x == 5)
    with StateSpaceContext(space):
        assert space.find_model_value(x) > 10


def test_rotating_oracle_uses_preferences_of_active_oracle():
    constrained = ConstrainedOracle(PreferNegativeOracle())
    oracle = RotatingOracle([constrained, PreferNegativeOracle()])
    x = smt.const("x", smt.int_sort)
    oracle.pre_path_hook(SimpleStateSpace())
    constrained.prefer(x == 5)
    assert list(oracle.preferred_constraints()) == [x == 5]
    oracle.pre_path_hook(SimpleStateSpace())
    constrained.prefer(x == 5)
    assert list(oracle.preferred_constraints()) == []
