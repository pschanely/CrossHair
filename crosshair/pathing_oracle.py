from collections import defaultdict
from typing import Counter, Dict, List, Optional, Sequence, Set, Tuple

from crosshair import smt
from crosshair.statespace import (
    AbstractPathingOracle,
    DetachedPathNode,
    ModelValueNode,
    NodeLike,
    RootNode,
    SearchTreeNode,
    StateSpace,
    WorstResultNode,
)
from crosshair.util import CrossHairInternal, debug, in_debug

CodeLoc = Tuple[str, ...]


class CoveragePathingOracle(AbstractPathingOracle):
    """
    A heuristic that attempts to target under-explored code locations.

    Code condition counts:
        {code pos: {condition => count}}
        Conditions should be
            a count of conditions
            that lead to the code location
            on some previously explored path

    When beginning an iteration:
        Pick a code location to target, biasing for those with few visits.
        Bias our decisions based on piror ones that led to the target location.

    Risks:
        *   Coupled decisions aren't understood, e.g. "a xor b" is challenging with underexplored
            leaves in both branches.
        *   We may target code locations that are impossible to reach because we've exhausted
            every path that leads to them. (TODO: visit frequency may not be the only appropriate
            metric for selecting target locations)
        *   Biases for now-impossible branches "bleed" over into our path.
            This sounds like a problem, but is at least partly intentional - we may hope to reach
            some of the same code locations under different early decisions.

    """

    def __init__(self) -> None:
        self.visits = Counter[CodeLoc]()
        self.iters_since_discovery = 0
        self.summarized_positions: Dict[CodeLoc, Counter[int]] = defaultdict(Counter)
        self.current_path_probabilities: Dict[smt.ExprRef, float] = {}
        self.internalized_expressions: Tuple[Dict[smt.ExprRef, int], Dict[int, int]] = (
            {},
            {},
        )

    # TODO: This falls apart for moderately sized with_equal_probabilities
    # because that has many small probability decisions.
    # (even just a 10% change could be much larger than it would be otherwise)
    _delta_probabilities = {-1: 0.1, 0: 0.25, 1: 0.9}

    def pre_path_hook(self, space: StateSpace) -> None:
        root = space._root
        visits = self.visits
        _delta_probabilities = self._delta_probabilities

        tweaks: Dict[smt.ExprRef, int] = defaultdict(int)
        rand = root._random
        nondiscovery_iters = self.iters_since_discovery
        summarized_positions = self.summarized_positions
        num_positions = len(summarized_positions)
        recent_discovery = rand.random() > nondiscovery_iters / (nondiscovery_iters + 3)
        if recent_discovery or not num_positions:
            debug("No coverage biasing in effect. (", num_positions, " code locations)")
            self.current_path_probabilities = {}
            return

        options = list(summarized_positions.items())
        options.sort(key=lambda pair: visits[pair[0]])
        chosen_index = int((root._random.random() ** 2.5) * num_positions)
        loc, exprs = options[chosen_index]
        for expr in exprs.keys():
            if expr >= 0:
                tweaks[expr] += 1
            else:
                tweaks[-expr] -= 1
        probabilities = {
            expr: _delta_probabilities[delta] for expr, delta in tweaks.items()
        }
        if in_debug():
            debug("Coverage biasing for code location:", loc)
            debug("(", num_positions, " locations presently known)")
            expr_id_map, _ = self.internalized_expressions
            for expr, exprid in expr_id_map.items():
                probability = probabilities.get(exprid)
                if probability:
                    debug("coverage tweaked probability", expr, probability)
        self.current_path_probabilities = probabilities

    def internalize(self, expr):
        expr_id, id_id = self.internalized_expressions
        myid = id(expr)
        unified_id = id_id.get(myid)
        if unified_id:
            return unified_id
        unified_id = expr_id.get(expr)
        if unified_id:
            id_id[myid] = unified_id
            return unified_id
        expr_id[expr] = myid
        id_id[myid] = myid
        return myid

    def post_path_hook(self, path: Sequence[SearchTreeNode]) -> None:
        leading_locs = []
        leading_conditions: List[int] = []
        for step, node in enumerate(path[:-1]):
            if not isinstance(node, NodeLike):
                continue
            if isinstance(node, WorstResultNode):
                key = node.stacktail
                if (key not in leading_locs) and (not isinstance(node, ModelValueNode)):
                    self.summarized_positions[key] += Counter(leading_conditions)
                leading_locs.append(key)
                next_node = path[step + 1]
                if isinstance(next_node, DetachedPathNode):
                    break
                if step + 1 < len(path):
                    is_positive, root_expr = node.normalized_expr
                    expr_signature = (
                        self.internalize(root_expr)
                        if is_positive
                        else -self.internalize(root_expr)
                    )
                    if next_node == node.positive:
                        leading_conditions.append(expr_signature)
                    elif next_node == node.negative:
                        leading_conditions.append(-expr_signature)
                    else:
                        raise CrossHairInternal(
                            f"{type(path[step])} was followed by {type(path[step + 1])}"
                        )
        visits = self.visits
        prev_len = len(visits)
        visits += Counter(leading_locs)
        if len(visits) > prev_len:
            self.iters_since_discovery = 0
        else:
            self.iters_since_discovery += 1

    def decide(
        self,
        root: RootNode,
        node: "WorstResultNode",
        engine_probability: Optional[float],
    ) -> float:
        if engine_probability in (0.0, 1.0):  # is not None:
            return engine_probability
        default_probability = 0.25

        path_probabilities = self.current_path_probabilities
        is_positive, n_expr = node.normalized_expr
        n_expr_id = self.internalize(n_expr)
        if n_expr_id not in path_probabilities:
            return (
                default_probability
                if engine_probability is None
                else engine_probability
            )
        true_probability = path_probabilities[n_expr_id]
        return true_probability if is_positive else 1.0 - true_probability


class BreadthFirstPathingOracle(AbstractPathingOracle):
    def decide(
        self,
        root: RootNode,
        node: "WorstResultNode",
        engine_probability: Optional[float],
    ) -> float:
        branch_counter = root._open_coverage[node.stacktail]

        # If we've never taken a branch at this code location, make sure we try it!
        if bool(branch_counter.pos_ct) != bool(branch_counter.neg_ct):
            if engine_probability != 0.0 and engine_probability != 1.0:
                return 1.0 if branch_counter.neg_ct else 0.0
        if engine_probability is None:
            engine_probability = 0.25
        if engine_probability != 0.0 and engine_probability != 1.0:
            if branch_counter.pos_ct > branch_counter.neg_ct * 2 + 1:
                engine_probability /= 2.0
            elif branch_counter.neg_ct > branch_counter.pos_ct * 2 + 1:
                engine_probability = (1.0 + engine_probability) / 2.0
        return engine_probability


class PreferNegativeOracle(AbstractPathingOracle):
    def decide(
        self,
        root: RootNode,
        node: "WorstResultNode",
        engine_probability: Optional[float],
    ) -> float:
        # When both paths are unexplored, we bias for False.
        # As a heuristic, this tends to prefer early completion:
        # - Loop conditions tend to repeat on True.
        # - Optional[X] turns into Union[X, None] and False conditions
        #   biases for the last item in the union.
        # We pick a False value more than 2/3rds of the time to avoid
        # explosions while constructing binary-tree-like objects.
        if engine_probability is not None:
            return engine_probability
        return 0.25


class ConstrainedOracle(AbstractPathingOracle):
    """
    A pathing oracle that prefers to take a path that satisfies
    explicitly provided constraints.

    A constraint that cannot hold together with the constraints provided before
    it is discarded for the rest of the path.
    """

    def __init__(self, inner_oracle: AbstractPathingOracle):
        self.inner_oracle = inner_oracle
        self.exprs: List[smt.ExprRef] = []
        self._pinned_exprs: Set[smt.ExprRef] = set()
        self._unpinned_exprs: Set[smt.ExprRef] = set()
        self._known_preferred: Tuple[Optional[smt.Model], int] = (None, 0)

    def prefer(self, expr: smt.ExprRef):
        self.exprs.append(expr)

    def pre_path_hook(self, space: StateSpace) -> None:
        self.space = space
        self.exprs = []
        self._pinned_exprs = set()
        self._unpinned_exprs = set()
        self._known_preferred = (None, 0)
        self.inner_oracle.pre_path_hook(space)

    def post_path_hook(self, path: Sequence["SearchTreeNode"]) -> None:
        self.inner_oracle.post_path_hook(path)

    def _preferred_model(self) -> Optional[smt.Model]:
        """
        Find a model of the current path that satisfies the preferred constraints.

        Discards each constraint that is unsatisfiable alongside those before it.
        Returns None when the current path is unsatisfiable.
        """
        space, exprs = self.space, self.exprs
        model = space.known_model()
        known_model, known_count = self._known_preferred
        if model is not None and model is known_model and known_count == len(exprs):
            return model
        while True:
            model = space.witness(*exprs)
            if model is not None or not exprs:
                self._known_preferred = (model, len(exprs))
                return model
            satisfiable_count, unsatisfiable_count = 0, len(exprs)
            while unsatisfiable_count - satisfiable_count > 1:
                count = (satisfiable_count + unsatisfiable_count) // 2
                if space.witness(*exprs[:count]) is None:
                    unsatisfiable_count = count
                else:
                    satisfiable_count = count
            debug("Discarding unsatisfiable preference:", exprs[satisfiable_count])
            del exprs[satisfiable_count]
            self._pinned_exprs.clear()
            self._unpinned_exprs.clear()

    def decide(
        self, root, node: "WorstResultNode", engine_probability: Optional[float]
    ) -> float:
        # We always run the inner oracle in case it's tracking something about the path.
        default_probability = self.inner_oracle.decide(root, node, engine_probability)
        if not self.exprs:
            return default_probability
        model = self._preferred_model()
        exprs = self.exprs
        if model is None or not exprs:
            return default_probability
        holds = smt.model_satisfies(model, node.expr)
        preferred_probability = 1.0 if holds else 0.0
        realized_expr = node.realized_expr if isinstance(node, ModelValueNode) else None
        if realized_expr is not None and realized_expr in self._pinned_exprs:
            return preferred_probability
        other_branch = smt.not_(node.expr) if holds else node.expr
        space = self.space
        if space.is_possible(smt.and_(other_branch, *exprs)):
            return default_probability
        if realized_expr is not None:
            if holds:
                self._pinned_exprs.add(realized_expr)
            elif realized_expr not in self._unpinned_exprs:
                preferred_value = smt.model_eval(model, realized_expr)
                other_values = smt.not_(smt.eq(realized_expr, preferred_value))
                if space.is_possible(smt.and_(other_values, *exprs)):
                    self._unpinned_exprs.add(realized_expr)
                else:
                    self._pinned_exprs.add(realized_expr)
        return preferred_probability

    def preferred_constraints(self) -> Sequence[smt.ExprRef]:
        self._preferred_model()
        return self.exprs


class RotatingOracle(AbstractPathingOracle):
    def __init__(self, oracles: List[AbstractPathingOracle]):
        self.oracles = oracles
        self.index = -1

    def pre_path_hook(self, space: StateSpace) -> None:
        oracles = self.oracles
        self.index = (self.index + 1) % len(oracles)
        for oracle in oracles:
            oracle.pre_path_hook(space)

    def post_path_hook(self, path: Sequence["SearchTreeNode"]) -> None:
        for oracle in self.oracles:
            oracle.post_path_hook(path)

    def decide(
        self, root, node: "WorstResultNode", engine_probability: Optional[float]
    ) -> float:
        return self.oracles[self.index].decide(root, node, engine_probability)

    def preferred_constraints(self) -> Sequence[smt.ExprRef]:
        return self.oracles[self.index].preferred_constraints()
