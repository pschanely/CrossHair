import builtins
import contextvars
import enum
import functools
import random
import re
import threading
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from sys import _getframe
from time import process_time
from traceback import format_tb
from types import FrameType
from typing import (
    Any,
    Callable,
    Dict,
    List,
    NoReturn,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    TypeVar,
    cast,
    overload,
)

from crosshair import dynamic_typing, smt
from crosshair.condition_parser import ConditionExpr
from crosshair.copyext import (
    CopyFailure,
    CopyMode,
    LazyCopySource,
    copy_failures,
    deepcopyext,
    memoize_copy,
    note_lazy_copy_source,
)
from crosshair.tracers import NoTracing, ResumedTracing, is_tracing
from crosshair.util import (
    CROSSHAIR_EXTRA_ASSERTS,
    CROSSHAIR_SMT_RLIMIT,
    CrossHairInternal,
    IgnoreAttempt,
    NotDeterministic,
    PathTimeout,
    UnknownSatisfiability,
    assert_tracing,
    ch_stack,
    debug,
    in_debug,
    name_of_type,
)

_INTERRUPTING_EXCEPTIONS = (NotDeterministic, UnknownSatisfiability, PathTimeout)


@functools.total_ordering
class MessageType(enum.Enum):
    CONFIRMED = "confirmed"
    # The postcondition returns True over all execution paths.

    CANNOT_CONFIRM = "cannot_confirm"
    # The postcondition returns True over the execution paths that were
    # attempted.

    PRE_UNSAT = "pre_unsat"
    # No attempted execution path got past the precondition checks.

    POST_ERR = "post_err"
    # The postcondition raised an exception for some input.

    EXEC_ERR = "exec_err"
    # The body of the function raised an exception for some input.

    POST_FAIL = "post_fail"
    # The postcondition returned False for some input.

    SYNTAX_ERR = "syntax_err"
    # Pre/post conditions could not be determined.

    IMPORT_ERR = "import_err"
    # The requested module could not be imported.

    def __repr__(self):
        return f"MessageType.{self.name}"

    def __lt__(self, other):
        return self._order[self] < self._order[other]


MessageType._order = {  # type: ignore
    # This is the order that messages override each other (for the same source
    # file line).
    # For exmaple, we prefer to report a False-returning postcondition
    # (POST_FAIL) over an exception-raising postcondition (POST_ERR).
    MessageType.CONFIRMED: 0,
    MessageType.CANNOT_CONFIRM: 1,
    MessageType.PRE_UNSAT: 2,
    MessageType.POST_ERR: 3,
    MessageType.EXEC_ERR: 4,
    MessageType.POST_FAIL: 5,
    MessageType.SYNTAX_ERR: 6,
    MessageType.IMPORT_ERR: 7,
}


CONFIRMED = MessageType.CONFIRMED
CANNOT_CONFIRM = MessageType.CANNOT_CONFIRM
PRE_UNSAT = MessageType.PRE_UNSAT
POST_ERR = MessageType.POST_ERR
EXEC_ERR = MessageType.EXEC_ERR
POST_FAIL = MessageType.POST_FAIL
SYNTAX_ERR = MessageType.SYNTAX_ERR
IMPORT_ERR = MessageType.IMPORT_ERR


@dataclass(frozen=True)
class AnalysisMessage:
    state: MessageType
    message: str
    filename: str
    line: int
    column: int
    traceback: str
    test_fn: Optional[str] = None
    condition_src: Optional[str] = None


@functools.total_ordering
class VerificationStatus(enum.Enum):
    REFUTED = 0
    UNKNOWN = 1
    CONFIRMED = 2

    def __repr__(self):
        return f"VerificationStatus.{self.name}"

    def __str__(self):
        return self.name

    def __lt__(self, other):
        if self.__class__ is other.__class__:
            return self.value < other.value
        return NotImplemented


HeapRef = smt.declare_sort("HeapRef")


class SymbolicHeap(LazyCopySource):
    """
    Maps HeapRef terms to Python objects.

    Deep-copying a heap deep-copies its objects in the same memo, so a deep-copied
    symbolic container resolves HeapRef terms to copies of the original's objects.
    Objects found later are copied into each heap as they are found; failures of
    those copies are recorded in `copy_failures`, and count as failures of the
    copy that created the heap.
    """

    def __init__(self) -> None:
        self.objects: Dict[int, object] = {}
        self.copy_failures: List[CopyFailure] = []

    def __deepcopy__(self, memo: Dict) -> "SymbolicHeap":
        with NoTracing():
            result = SymbolicHeap()
            memoize_copy(self, result, memo)
            note_lazy_copy_source(result, memo)
            result.objects = deepcopyext(self.objects, CopyMode.BEST_EFFORT, memo)
        return result


# Returned by StateSpace.smt_fanout on the branch where no supplied expression
# holds (only reachable when called with none_of_the_above_weight > 0).
NONE_OF_THE_ABOVE = object()

_PREVENT_FORKS = contextvars.ContextVar("in_no_fork", default=False)
if CROSSHAIR_EXTRA_ASSERTS:

    def assert_no_forks(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            token = _PREVENT_FORKS.set(True)
            try:
                return fn(*args, **kwargs)
            finally:
                _PREVENT_FORKS.reset(token)

        return wrapped

else:

    def assert_no_forks(fn: Callable) -> Callable:
        return fn


@assert_tracing(False)
def prefer_true(v: Any) -> bool:
    if not (hasattr(v, "var") and smt.has_bool_sort(v.var)):
        with ResumedTracing():
            v = v.__bool__() if hasattr(v, "__bool__") else bool(v)
        if not (hasattr(v, "var")):
            return v
    space = context_statespace()
    return space.choose_possible(v.var, probability_true=1.0)


def force_true(v: Any) -> None:
    with NoTracing():
        if not (hasattr(v, "var") and smt.has_bool_sort(v.var)):
            with ResumedTracing():
                v = v.__bool__()
            if not (hasattr(v, "var")):
                if not v:
                    raise IgnoreAttempt
                return
        space = context_statespace()
        # TODO: we can improve this by making a new kind of (unary) assertion node
        # that would not create these useless forks when the space is near exhaustion.
        if not space.choose_possible(v.var, probability_true=1.0):
            raise IgnoreAttempt


class StateSpaceCounter(Counter):
    @property
    def iterations(self) -> int:
        return sum(self[s] for s in VerificationStatus) + self[None]

    @property
    def unknown_pct(self) -> float:
        return self[VerificationStatus.UNKNOWN] / (self.iterations + 1)

    def __str__(self) -> str:
        parts = []
        for k, ct in self.items():
            if isinstance(k, enum.Enum):
                k = k.name
            parts.append(f"{k}:{ct}")
        return "{" + ", ".join(parts) + "}"


class AbstractPathingOracle:
    def pre_path_hook(self, space: "StateSpace") -> None:
        pass

    def post_path_hook(self, path: Sequence["SearchTreeNode"]) -> None:
        pass

    def decide(
        self, root, node: "WorstResultNode", engine_probability: Optional[float]
    ) -> float:
        raise NotImplementedError


# NOTE: CrossHair's monkey-patched getattr calls this function, so we
# force ourselves to use the builtin getattr, avoiding an infinite loop.
real_getattr = builtins.getattr

_THREAD_LOCALS = threading.local()
_THREAD_LOCALS.space = None


class StateSpaceContext:
    def __init__(self, space: "StateSpace"):
        self.space = space

    def __enter__(self):
        prev = real_getattr(_THREAD_LOCALS, "space", None)
        if prev is not None:
            raise CrossHairInternal("Already in a state space context")
        space = self.space
        _THREAD_LOCALS.space = space
        space.mark_all_parent_frames()

    def __exit__(self, exc_type, exc_value, tb):
        prev = real_getattr(_THREAD_LOCALS, "space", None)
        if prev is not self.space:
            raise CrossHairInternal("State space was altered in context")
        _THREAD_LOCALS.space = None
        return False


def optional_context_statespace() -> Optional["StateSpace"]:
    return _THREAD_LOCALS.space


def context_statespace() -> "StateSpace":
    space = _THREAD_LOCALS.space
    if space is None:
        raise CrossHairInternal("Not in a statespace context")
    return space


def newrandom():
    return random.Random(1801243388510242075)


_N = TypeVar("_N", bound="SearchTreeNode")
_T = TypeVar("_T")


class NodeLike:
    def is_exhausted(self) -> bool:
        return False

    def get_status(self) -> Optional[VerificationStatus]:
        """
        Get the worst status of the paths below this node; None if all were ignored.

        post: implies(_ == VerificationStatus.CONFIRMED, self.is_exhausted())
        """
        raise NotImplementedError

    def stats(self) -> StateSpaceCounter:
        raise NotImplementedError

    children_fields: Tuple[str, ...] = ()

    def replace_child(self, current_child, replacement_child: "NodeLike") -> None:
        for child_field in self.children_fields:
            child = getattr(self, child_field)
            if child is current_child:
                setattr(self, child_field, replacement_child)
                return
        raise CrossHairInternal(f"Child {current_child} not found in {self}")


class SearchTreeNode(NodeLike):
    """A node in the execution path tree."""

    stacktail: Tuple[str, ...] = ()
    status: Optional[VerificationStatus] = None
    exhausted: bool = False
    iteration: Optional[int] = None

    def choose(
        self, space: "StateSpace", probability_true: Optional[float] = None
    ) -> Tuple[bool, float, NodeLike]:
        raise NotImplementedError

    def is_exhausted(self) -> bool:
        return self.exhausted

    def get_status(self) -> Optional[VerificationStatus]:
        return self.status

    def update_status(self, leaf_status: Optional[VerificationStatus]) -> bool:
        if not self.exhausted:
            next_status, next_exhausted = self.compute_status(leaf_status)
            if next_exhausted != self.exhausted or next_status != self.status:
                self.status, self.exhausted = next_status, next_exhausted
                return True
        return False

    def compute_status(
        self, leaf_status: Optional[VerificationStatus]
    ) -> Tuple[Optional[VerificationStatus], bool]:
        raise NotImplementedError


class NodeStem(NodeLike):
    def __init__(self, parent: SearchTreeNode, parent_attr_name: str):
        self.parent = parent
        self.parent_attr_name = parent_attr_name

    def is_exhausted(self) -> bool:
        return False

    def get_status(self) -> Optional[VerificationStatus]:
        return VerificationStatus.UNKNOWN

    def stats(self) -> StateSpaceCounter:
        return StateSpaceCounter()

    def __repr__(self) -> str:
        return "NodeStem()"


def node_status(node: Optional[NodeLike]) -> Optional[VerificationStatus]:
    return None if node is None else node.get_status()


class SearchLeaf(SearchTreeNode):
    def __init__(self, status: Optional[VerificationStatus], stats: StateSpaceCounter):
        self.status = status
        self.exhausted = True
        self._stats = stats

    def stats(self) -> StateSpaceCounter:
        return self._stats

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.status})"


class SinglePathNode(SearchTreeNode):
    decision: bool
    child: NodeLike
    _random: random.Random

    def __init__(self, decision: bool):
        self.decision = decision
        self.child = NodeStem(self, "child")
        self._random = newrandom()

    def choose(
        self, space: "StateSpace", probability_true: Optional[float] = None
    ) -> Tuple[bool, float, NodeLike]:
        return (self.decision, 1.0, self.child)

    def compute_status(
        self, leaf_status: Optional[VerificationStatus]
    ) -> Tuple[Optional[VerificationStatus], bool]:
        assert isinstance(self.child, SearchTreeNode)
        return (self.child.get_status(), self.child.is_exhausted())

    def stats(self) -> StateSpaceCounter:
        return self.child.stats()

    children_fields = ("child",)


class BranchCounter:
    __slots__ = ["pos_ct", "neg_ct"]
    pos_ct: int
    neg_ct: int

    def __init__(self) -> None:
        self.pos_ct = 0
        self.neg_ct = 0


class RootNode(SinglePathNode):
    def __init__(self) -> None:
        super().__init__(True)
        self._open_coverage: Dict[Tuple[str, ...], BranchCounter] = defaultdict(
            BranchCounter
        )
        from crosshair.pathing_oracle import CoveragePathingOracle  # circular import

        self.pathing_oracle: AbstractPathingOracle = CoveragePathingOracle()
        self.iteration = 0


class DetachedPathNode(SinglePathNode):
    def __init__(self):
        super().__init__(True)
        # Seems like `exhausted` should be True, but we set to False until we can
        # collect the result from path's leaf. (exhaustion prevents caches from
        # updating)
        self.exhausted = False
        self._stats = None

    def compute_status(
        self, leaf_status: Optional[VerificationStatus]
    ) -> Tuple[Optional[VerificationStatus], bool]:
        return (leaf_status, True)

    def stats(self) -> StateSpaceCounter:
        if self._stats is None:
            self._stats = StateSpaceCounter(
                {
                    k: v
                    for k, v in self.child.stats().items()
                    # Drop realization counts; we should look like a SearchLeaf.
                    if not (isinstance(k, str) and k.startswith("realize_"))
                }
            )
        return self._stats


class BinaryPathNode(SearchTreeNode):
    positive: NodeLike
    negative: NodeLike

    def __init__(self):
        self._stats = StateSpaceCounter()

    def stats_lookahead(self) -> Tuple[StateSpaceCounter, StateSpaceCounter]:
        return (self.positive.stats(), self.negative.stats())

    def stats(self) -> StateSpaceCounter:
        return self._stats

    children_fields = ("negative", "positive")


class RandomizedBinaryPathNode(BinaryPathNode):
    def __init__(self, rand: random.Random):
        super().__init__()
        self._random = rand
        self.positive = NodeStem(self, "positive")
        self.negative = NodeStem(self, "negative")

    def probability_true(
        self, space: "StateSpace", requested_probability: Optional[float] = None
    ) -> float:
        raise NotImplementedError

    def choose(
        self, space: "StateSpace", probability_true: Optional[float] = None
    ) -> Tuple[bool, float, NodeLike]:
        positive_ok = not self.positive.is_exhausted()
        negative_ok = not self.negative.is_exhausted()
        assert positive_ok or negative_ok
        if positive_ok and negative_ok:
            probability_true = self.probability_true(
                space, requested_probability=probability_true
            )
            randval = self._random.uniform(0.000_001, 0.999_999)
            if randval < probability_true:
                return (True, probability_true, self.positive)
            else:
                return (False, 1.0 - probability_true, self.negative)
        else:
            return (positive_ok, 1.0, self.positive if positive_ok else self.negative)


class ParallelNode(RandomizedBinaryPathNode):
    """Choose either path; the first complete result will be used."""

    def __init__(self, rand: random.Random, false_probability: float, desc: str):
        super().__init__(rand)
        self._false_probability = false_probability
        self._desc = desc

    def __repr__(self):
        return f"ParallelNode(false_pct={self._false_probability}, {self._desc})"

    def compute_status(
        self, leaf_status: Optional[VerificationStatus]
    ) -> Tuple[Optional[VerificationStatus], bool]:
        positive, negative = self.positive, self.negative
        pos_exhausted = positive.is_exhausted()
        neg_exhausted = negative.is_exhausted()
        if pos_exhausted and not node_status(positive) == VerificationStatus.UNKNOWN:
            self._stats = positive.stats()
            return (positive.get_status(), True)
        if neg_exhausted and not node_status(negative) == VerificationStatus.UNKNOWN:
            self._stats = negative.stats()
            return (negative.get_status(), True)
        # it's unclear whether we want to just add stats here:
        self._stats = StateSpaceCounter(positive.stats() + negative.stats())
        return merge_node_statuses(
            positive.get_status(),
            pos_exhausted and neg_exhausted,
            negative,
        )

    def probability_true(
        self, space: "StateSpace", requested_probability: Optional[float] = None
    ) -> float:
        if self.negative.is_exhausted():
            return 1.0
        elif requested_probability is not None:
            return requested_probability
        else:
            return 1.0 - self._false_probability


def merge_node_statuses(
    left: Optional[VerificationStatus], exhausted: bool, node: NodeLike
) -> Tuple[Optional[VerificationStatus], bool]:
    """
    Merge the status of one branch with the status of `node`.

    Takes the worse of the two statuses, ignoring a None status.
    The result is exhausted only if `exhausted` is true and `node` is exhausted.
    """
    right = node.get_status()
    if not node.is_exhausted():
        exhausted = False
    if left is None:
        return (right, exhausted)
    if right is None:
        return (left, exhausted)
    return (min(left, right), exhausted)


_RE_WHITESPACE_SUB = re.compile(r"\s+").sub


class WorstResultNode(RandomizedBinaryPathNode):
    forced_path: Optional[bool] = None
    expr: Optional[smt.ExprRef] = None
    normalized_expr: Tuple[bool, smt.ExprRef]

    def __init__(
        self, rand: random.Random, expr: smt.ExprRef, forced_path: Optional[bool]
    ):
        super().__init__(rand)
        self.normalized_expr = smt.pop_not(expr)
        self.forced_path = forced_path
        if _PREVENT_FORKS.get() and forced_path is False:
            raise CrossHairInternal("Path fork is unexpected here")
        self.expr = expr

    def _is_exhausted(self):
        return (
            (self.positive.is_exhausted() and self.negative.is_exhausted())
            or (self.forced_path is True and self.positive.is_exhausted())
            or (self.forced_path is False and self.negative.is_exhausted())
        )

    def __repr__(self):
        smt_expr = _RE_WHITESPACE_SUB(" ", str(self.expr))
        exhausted = " : exhausted" if self._is_exhausted() else ""
        forced = f" : force={self.forced_path}" if self.forced_path is not None else ""
        return f"{self.__class__.__name__}({smt_expr}{exhausted}{forced})"

    def choose(
        self, space: "StateSpace", probability_true: Optional[float] = None
    ) -> Tuple[bool, float, NodeLike]:
        if self.forced_path is None:
            return RandomizedBinaryPathNode.choose(self, space, probability_true)
        return (
            self.forced_path,
            1.0,
            self.positive if self.forced_path else self.negative,
        )

    def probability_true(
        self, space: "StateSpace", requested_probability: Optional[float] = None
    ) -> float:
        return space.branch_probability(self, requested_probability)

    def compute_status(
        self, leaf_status: Optional[VerificationStatus]
    ) -> Tuple[Optional[VerificationStatus], bool]:
        positive, negative = self.positive, self.negative
        exhausted = self._is_exhausted()
        if node_status(positive) == VerificationStatus.REFUTED or (
            self.forced_path is True
        ):
            self._stats = positive.stats()
            return (positive.get_status(), exhausted)
        if node_status(negative) == VerificationStatus.REFUTED or (
            self.forced_path is False
        ):
            self._stats = negative.stats()
            return (negative.get_status(), exhausted)
        self._stats = StateSpaceCounter(positive.stats() + negative.stats())
        return merge_node_statuses(
            positive.get_status(), positive.is_exhausted(), negative
        )


class ModelValueNode(WorstResultNode):
    condition_value: object = None

    def __init__(
        self,
        rand: random.Random,
        expr: smt.ExprRef,
        condition_value: smt.ExprRef,
        forced_path: Optional[bool],
    ):
        self.condition_value = condition_value
        self._stats_key = (
            f"realize_{expr}" if smt.is_uninterpreted_const(expr) else None
        )
        WorstResultNode.__init__(self, rand, smt.eq(expr, condition_value), forced_path)

    def compute_status(
        self, leaf_status: Optional[VerificationStatus]
    ) -> Tuple[Optional[VerificationStatus], bool]:
        stats_key = self._stats_key
        old_realizations = self._stats[stats_key]
        status, is_exhausted = super().compute_status(leaf_status)
        if stats_key:
            self._stats[stats_key] = old_realizations + 1
        return (status, is_exhausted)


def debug_path_tree(node, highlights, prefix="") -> List[str]:
    highlighted = node in highlights
    highlighted |= node in highlights
    if isinstance(node, BinaryPathNode):
        if isinstance(node, WorstResultNode) and node.forced_path is not None:
            return debug_path_tree(
                node.positive if node.forced_path else node.negative, highlights, prefix
            )
        lines = []
        forkstr = r"n|\ y  " if isinstance(node, WorstResultNode) else r" |\    "
        if highlighted:
            lines.append(f"{prefix}{forkstr}*{str(node)} {node.stats()}")
        else:
            lines.append(f"{prefix}{forkstr}{str(node)} {node.stats()}")
        if node.is_exhausted() and not highlighted:
            return lines  # collapse fully explored subtrees
        lines.extend(debug_path_tree(node.positive, highlights, prefix + " | "))
        lines.extend(debug_path_tree(node.negative, highlights, prefix))
        return lines
    elif isinstance(node, SinglePathNode):
        lines = []
        if highlighted:
            lines.append(f"{prefix} |     *{type(node).__name__} {node.stats()}")
        else:
            lines.append(f"{prefix} |     {type(node).__name__} {node.stats()}")
        lines.extend(debug_path_tree(node.child, highlights, prefix))
        return lines
    else:
        if highlighted:
            return [f"{prefix} -> *{str(node)} {node.stats()}"]
        else:
            return [f"{prefix} -> {str(node)} {node.stats()}"]


class StateSpace:
    """Holds various information about the SMT solver's current state."""

    _search_position: NodeLike
    _deferred_assumptions: List[Tuple[str, Callable[[], bool]]]
    _extras: Dict[Type, object]

    def __init__(
        self,
        execution_deadline: float,  # using time.process_time()
        model_check_timeout: float,  # supplied to Z3, so wall clock time
        search_root: RootNode,
    ):
        self.solver = smt.Solver()
        if model_check_timeout < 1 << 63:
            self.smt_timeout: Optional[int] = int(model_check_timeout * 1000 + 1)
            self.solver.set_timeout(self.smt_timeout)
        else:
            self.smt_timeout = None
        # Optional deterministic per-check work budget (see CROSSHAIR_SMT_RLIMIT).
        # A solver timeout is wall-clock and only softly enforced -- a hard query can
        # overrun it into minutes (observed on Windows), wedging a run. `rlimit`
        # bounds abstract solver work instead, so it stops at the same point on any
        # machine and can't be overrun. An exhausted budget is an unknown result.
        if CROSSHAIR_SMT_RLIMIT > 0:
            self.smt_rlimit: Optional[int] = CROSSHAIR_SMT_RLIMIT
            self.solver.set_rlimit(self.smt_rlimit)
        else:
            self.smt_rlimit = None
        self.choices_made: List[SearchTreeNode] = []
        self.is_approximate = False
        self.heap = SymbolicHeap()
        self._heap_entries: List[Tuple[smt.ExprRef, Type, object]] = []
        self.next_uniq = 1
        self.is_detached = False
        self._extras = {}
        self._already_logged: Set[smt.ExprRef] = set()
        self._exprs_known: Dict[smt.ExprRef, bool] = {}
        self._model: Optional[smt.Model] = None
        self._model_version = -1
        self._preferences: List[smt.ExprRef] = []
        self._preferred_model_cache: Tuple[Optional[smt.Model], int] = (None, 0)

        self.execution_deadline = execution_deadline
        self._root = search_root
        self._random = search_root._random
        _, _, self._search_position = search_root.choose(self)
        self._deferred_assumptions = []
        assert search_root.iteration is not None
        search_root.iteration += 1
        search_root.pathing_oracle.pre_path_hook(self)

    def add(self, expr) -> None:
        with NoTracing():
            if hasattr(expr, "var"):
                expr = expr.var
            elif not isinstance(expr, smt.ExprRef):
                if type(expr) is bool:
                    raise CrossHairInternal(
                        "Attempted to assert a concrete boolean (look for unexpected realization)"
                    )
                raise CrossHairInternal(
                    "Expected symbolic boolean, but supplied expression of type",
                    name_of_type(type(expr)),
                )
            # debug('Committed to ', expr)
            already_known = self._exprs_known.get(expr)
            if already_known is None:
                self._assert(expr)
                self._exprs_known[expr] = True
            elif already_known is not True:
                raise CrossHairInternal(
                    f"Expression '{expr}' was already added to the solver"
                )

    def known_model(self) -> Optional[smt.Model]:
        """Return a model of the solver's current assertions, if one is on hand."""
        if self._model_version != self.solver.assertion_version:
            self._model = None
        return self._model

    def _remember_model(self, model: Optional[smt.Model]) -> None:
        self._model = model
        self._model_version = self.solver.assertion_version

    def witness(self, *exprs: smt.ExprRef) -> Optional[smt.Model]:
        """
        Find a model satisfying the current assertions together with ``exprs``.

        Returns None when they are unsatisfiable.
        """
        model = self.known_model()
        if model is not None and all(smt.model_satisfies(model, e) for e in exprs):
            return model
        if not self.solver.is_sat(*exprs):
            return None
        model = self.solver.model()
        self._remember_model(model)
        return model

    def prefer(self, expr: smt.ExprRef) -> None:
        """
        Prefer that realized values and branch decisions satisfy ``expr``.

        Preferences are soft: one that cannot hold alongside the path and the
        preferences added before it is discarded.
        """
        self._preferences.append(expr)

    def preferred_model(self) -> Optional[smt.Model]:
        """
        Find a model of the current path that satisfies the preferences.

        Discards each preference that is unsatisfiable alongside the path and
        the preferences before it. Returns None when the path is unsatisfiable.
        """
        preferences = self._preferences
        model = self.known_model()
        cached_model, cached_count = self._preferred_model_cache
        if (
            model is not None
            and model is cached_model
            and cached_count == len(preferences)
        ):
            return model
        while True:
            model = self.witness(*preferences)
            if model is not None or not preferences:
                self._preferred_model_cache = (model, len(preferences))
                return model
            satisfiable_count, unsatisfiable_count = 0, len(preferences)
            while unsatisfiable_count - satisfiable_count > 1:
                count = (satisfiable_count + unsatisfiable_count) // 2
                if self.witness(*preferences[:count]) is None:
                    unsatisfiable_count = count
                else:
                    satisfiable_count = count
            debug(
                "Discarding unsatisfiable preference:", preferences[satisfiable_count]
            )
            del preferences[satisfiable_count]

    def branch_probability(
        self, node: "WorstResultNode", engine_probability: Optional[float]
    ) -> float:
        """Decide how likely we are to take the positive side of ``node``."""
        root = self._root
        # We always run the oracle; it may be tracking something about the path.
        default = root.pathing_oracle.decide(root, node, engine_probability)
        preferences = self._preferences
        if not preferences:
            return default
        model = self.preferred_model()
        if model is None or not preferences:
            return default
        holds = smt.model_satisfies(model, node.expr)
        preferred = 1.0 if holds else 0.0
        other_side = smt.not_(node.expr) if holds else node.expr
        if self.is_possible(smt.and_(other_side, *preferences)):
            return default
        return preferred

    def _preferences_determine(self, expr: smt.ExprRef) -> bool:
        """Check whether the preferences leave ``expr`` with only one value."""
        model = self.preferred_model()
        preferences = self._preferences
        if model is None or not preferences:
            return False
        other_values = smt.not_(smt.eq(expr, smt.model_eval(model, expr)))
        return not self.is_possible(smt.and_(other_values, *preferences))

    def _choose_determined_value(self, node: "ModelValueNode") -> Tuple[bool, NodeLike]:
        positive_ok = not node.positive.is_exhausted()
        negative_ok = not node.negative.is_exhausted()
        if positive_ok and negative_ok:
            positive_ok = smt.model_satisfies(self.preferred_model(), node.expr)
        return (positive_ok, node.positive if positive_ok else node.negative)

    def _assert(self, expr: smt.ExprRef, witness: Optional[smt.Model] = None) -> None:
        if witness is None:
            model = self.known_model()
            if model is not None and smt.model_satisfies(model, expr):
                witness = model
        self.solver.assert_(expr)
        self._remember_model(witness)

    def _fork_witnesses(
        self, expr: smt.ExprRef
    ) -> Tuple[Optional[bool], Optional[smt.Model], Optional[smt.Model]]:
        """
        Determine which sides of a branch on ``expr`` are satisfiable.

        Returns the forced direction (None when both sides are possible), plus a
        model for the positive side and for the negative side, when one is on hand.
        """
        notexpr = smt.not_(expr)
        model = self.known_model()
        if model is not None:
            value = smt.model_eval(model, expr)
            if smt.is_true(value):
                neg_model = self.witness(notexpr)
                if neg_model is None:
                    return (True, model, None)
                return (None, model, neg_model)
            if smt.is_false(value):
                pos_model = self.witness(expr)
                if pos_model is None:
                    return (False, None, model)
                return (None, pos_model, model)
        neg_model = self.witness(notexpr)
        if neg_model is None:
            if CROSSHAIR_EXTRA_ASSERTS and not self.solver.is_sat(expr):
                debug(" *** Reached impossible code path *** ")
                debug("Current solver state:\n", str(self.solver))
                raise CrossHairInternal("Reached impossible code path")
            return (True, None, None)
        pos_model = self.witness(expr)
        if pos_model is None:
            return (False, None, neg_model)
        return (None, pos_model, neg_model)

    def rand(self) -> random.Random:
        return self._random

    def extra(self, typ: Type[_T]) -> _T:
        """Get an object whose lifetime is tied to that of the SMT solver."""
        value = self._extras.get(typ)
        if value is None:
            value = typ(self.solver)  # type: ignore
            self._extras[typ] = value
        return value  # type: ignore

    def stats_lookahead(self) -> Tuple[StateSpaceCounter, StateSpaceCounter]:
        node = self._search_position
        if isinstance(node, NodeStem):
            return (StateSpaceCounter(), StateSpaceCounter())
        assert isinstance(node, BinaryPathNode), f"node {node} is not a binarypathnode"
        return node.stats_lookahead()

    if CROSSHAIR_EXTRA_ASSERTS:

        def grow_into(self, node: _N) -> _N:
            assert isinstance(self._search_position, NodeStem)
            self._search_position.parent.replace_child(self._search_position, node)
            node.iteration = self._root.iteration
            self._search_position = node
            return node

    else:

        def grow_into(self, node: _N) -> _N:
            assert isinstance(self._search_position, NodeStem)
            self._search_position.parent.replace_child(self._search_position, node)
            node.iteration = self._root.iteration
            self._search_position = node
            return node

    def fork_parallel(self, false_probability: float, desc: str = "") -> bool:
        node = self._search_position
        if isinstance(node, NodeStem):
            node = self.grow_into(ParallelNode(self._random, false_probability, desc))
            node.stacktail = self.gen_stack_descriptions()
            assert isinstance(node, ParallelNode)
            self._search_position = node
        else:
            if not isinstance(node, ParallelNode):
                self.raise_not_deterministic(
                    node, "Wrong node type (expected ParallelNode)"
                )
            node._false_probability = false_probability
        self.choices_made.append(node)
        ret, _, next_node = node.choose(self)
        self._search_position = next_node
        return ret

    def is_possible(self, expr) -> bool:
        with NoTracing():
            if hasattr(expr, "var"):
                expr = expr.var
            if isinstance(expr, bool):
                return expr
            debug("is possible?", expr)
            model = self.known_model()
            if model is not None and smt.model_satisfies(model, expr):
                return True
        return self.solver.is_sat(expr)

    def mark_all_parent_frames(self) -> None:
        frames: Set[FrameType] = set()
        frame: Optional[FrameType] = _getframe()
        while frame and frame not in frames:
            frames.add(frame)
            frame = frame.f_back
        self.external_frames = (
            frames  # just to prevent dealllocation and keep the id()s valid
        )
        self.external_frame_ids = {id(f) for f in frames}

    def gen_stack_descriptions(self) -> Tuple[str, ...]:
        f: Any = _getframe().f_back.f_back  # type: ignore
        frames = [f := f.f_back or f for _ in range(8)]
        # TODO: To help oracles, I'd like to add sub-line resolution via f.f_lasti;
        # however, in Python >= 3.11, the instruction pointer can shift between
        # PRECALL and CALL opcodes, triggering our nondeterminism check.
        return tuple(f"{f.f_code.co_filename}:{f.f_lineno}" for f in frames)

    def check_timeout(self):
        if process_time() > self.execution_deadline:
            debug(
                "Path execution timeout after making ",
                len(self.choices_made),
                " choices.",
            )
            raise PathTimeout

    @assert_tracing(False)
    def choose_possible(
        self, expr: smt.ExprRef, probability_true: Optional[float] = None
    ) -> bool:
        known_result = self._exprs_known.get(expr)
        if isinstance(known_result, bool):
            return known_result
        # NOTE: format_stack() is more human readable, but it pulls source file contents,
        # so it is (1) slow, and (2) unstable when source code changes while we are checking.
        stacktail = self.gen_stack_descriptions()
        pos_model = neg_model = None
        if isinstance(self._search_position, SearchTreeNode):
            node = self._search_position
            not_deterministic_reason = (
                (
                    (not isinstance(node, WorstResultNode))
                    and f"Wrong node type (is {name_of_type(type(node))}, expected WorstResultNode)"
                )
                # TODO: Not clear whether we want this stack trace check.
                # A stack change usually indicates a serious problem, but not 100% of the time.
                # Keeping it would mean that we fail earlier.
                # But also see https://github.com/HypothesisWorks/hypothesis/pull/4034#issuecomment-2606415404
                # or (node.stacktail != stacktail and "Stack trace changed")
                or (
                    (hasattr(node, "expr") and (not smt.is_same_term(node.expr, expr)))
                    and "SMT expression changed"
                )
            )
            if not_deterministic_reason:
                self.raise_not_deterministic(
                    node, not_deterministic_reason, expr=expr, stacktail=stacktail
                )
        else:
            # We only allow time outs at stems - that's because we don't want
            # to think about how mutating an existing path branch would work:
            self.check_timeout()
            forced_path, pos_model, neg_model = self._fork_witnesses(expr)
            node = self.grow_into(WorstResultNode(self._random, expr, forced_path))
            node.stacktail = stacktail

        self._search_position = node
        choose_true, chosen_probability, stem = node.choose(
            self, probability_true=probability_true
        )

        branch_counter = self._root._open_coverage[stacktail]
        if choose_true:
            branch_counter.pos_ct += 1
        else:
            branch_counter.neg_ct += 1

        self.choices_made.append(node)
        self._search_position = stem
        chosen_expr = expr if choose_true else smt.not_(expr)
        if in_debug():
            expr_str = str(chosen_expr)
            if "\n" in expr_str:
                debug(
                    f"SMT chose (w/ chance: {chosen_probability}):\n{expr_str}\nat",
                    ch_stack(),
                )
            else:
                debug(
                    f"SMT chose: {chosen_expr} (chance: {chosen_probability})\nat",
                    ch_stack(),
                )
        self._assert(chosen_expr, pos_model if choose_true else neg_model)
        self._exprs_known[expr] = choose_true
        return choose_true

    def raise_not_deterministic(
        self,
        node: NodeLike,
        reason: str,
        expr: Optional[smt.ExprRef] = None,
        stacktail: Optional[Tuple[str, ...]] = None,
        currently_handling: Optional[BaseException] = None,
    ) -> NoReturn:
        lines = ["*** Begin Not Deterministic Debug ***"]
        if getattr(node, "iteration", None) is not None:
            lines.append(f"Previous iteration: {node.iteration}")  # type: ignore
        if hasattr(node, "expr"):
            lines.append(f"Previous SMT expression: {node.expr}")  # type: ignore
        if expr is not None:
            lines.append(f"Current SMT expression: {expr}")
        if not stacktail:
            if currently_handling is not None:
                stacktail = tuple(format_tb(currently_handling.__traceback__))
            else:
                stacktail = self.gen_stack_descriptions()
        lines.append("Current stack tail:")
        lines.extend(f"  {x}" for x in stacktail)
        if hasattr(node, "stacktail"):
            lines.append("Previous stack tail:")
            lines.extend(f"  {x}" for x in node.stacktail)
        lines.append(f"Reason: {reason}")
        lines.append("*** End Not Deterministic Debug ***")
        for line in lines:
            print(line)
        exc = NotDeterministic()
        if currently_handling:
            raise exc from currently_handling
        else:
            raise exc

    def _raise_unexpected_realization_unsat(
        self, expr: smt.ExprRef, culprit: Optional[smt.ExprRef]
    ) -> NoReturn:
        details = [
            f"realizing {expr}",
            f"is_detached={self.is_detached}",
            f"iteration={self._root.iteration}",
        ]
        if culprit is not None:
            details.append(f"culprit_add={culprit}")
        message = (
            "Unexpected unsat from solver ("
            + "; ".join(details)
            + ")\n"
            + self._realization_unsat_debug()
        )
        if in_debug():
            debug(message)
        raise CrossHairInternal(message)

    def _realization_unsat_debug(self) -> str:
        """
        Describe the current assertions, and whether a fresh solver finds them unsat.

        When it does, include a minimal unsatisfiable subset.
        """
        assertions = self.solver.assertions()
        lines = [f"  assertion count: {len(assertions)}"]
        try:
            core = smt.unsat_core(assertions)
        except Exception as exc:
            lines.append(f"  (fresh-solver diagnosis failed: {exc!r})")
        else:
            if core is None:
                lines.append("  fresh solver: not unsat")
            else:
                lines.append("  fresh solver: unsat; minimal unsat core:")
                lines.extend(f"    {expr}" for expr in core)
        lines.append("  assertions:")
        lines.extend(f"    {expr}" for expr in assertions)
        return "\n".join(lines)

    def find_model_value(self, expr: smt.ExprRef, choice_conformity=1.0) -> Any:
        with NoTracing():
            determined_by_preferences: Optional[bool] = None
            while True:
                pos_model = neg_model = None
                if isinstance(self._search_position, NodeStem):
                    model = self.preferred_model()
                    if model is None:
                        self._raise_unexpected_realization_unsat(expr, None)
                    value = smt.model_eval(model, expr)
                    if smt.has_real_sort(expr) and smt.is_uninterpreted_const(expr):
                        # Reals model floats; prefer values that a float can hold.
                        realized = cast(float, smt.to_python(value))
                        float_value = smt.real_val(str(Fraction(realized)))
                        if self.witness(smt.eq(expr, float_value)) is not None:
                            value = float_value
                    forced_path, pos_model, neg_model = self._fork_witnesses(
                        smt.eq(expr, value)
                    )
                    self._search_position = self.grow_into(
                        ModelValueNode(self._random, expr, value, forced_path)
                    )
                node = self._search_position
                if isinstance(node, SearchLeaf):
                    raise CrossHairInternal(
                        f"Cannot use symbolics; path is already terminated"
                    )
                if not isinstance(node, ModelValueNode):
                    debug(" *** Begin Not Deterministic Debug *** ")
                    debug(f"Model value node expected; found {type(node)} instead.")
                    debug("  Traceback: ", ch_stack())
                    debug(" *** End Not Deterministic Debug *** ")
                    raise NotDeterministic
                if determined_by_preferences is None:
                    determined_by_preferences = bool(
                        self._preferences
                    ) and self._preferences_determine(expr)
                if determined_by_preferences and node.forced_path is None:
                    chosen, next_node = self._choose_determined_value(node)
                else:
                    chosen, _, next_node = node.choose(
                        self, probability_true=choice_conformity
                    )
                self.choices_made.append(node)
                self._search_position = next_node
                constraint = node.expr
                if not chosen:
                    constraint = smt.not_(constraint)
                self._assert(constraint, pos_model if chosen else neg_model)
                if self.is_detached and self.witness() is None:
                    self._raise_unexpected_realization_unsat(expr, constraint)
                if chosen:
                    ret = smt.to_python(node.condition_value)
                    if (
                        in_debug()
                        and not self.is_detached
                        and expr not in self._already_logged
                    ):
                        self._already_logged.add(expr)
                        debug("SMT realized symbolic:", expr, "==", repr(ret))
                        debug("Realized at", ch_stack())
                    return ret

    def find_key_in_heap(
        self,
        ref: smt.ExprRef,
        typ: Type,
        proxy_generator: Callable[[Type], object],
        heap: SymbolicHeap,
    ) -> object:
        """
        Find the object in `heap` that `ref` refers to.

        Calls `proxy_generator` when `ref` is distinct from all previously found
        refs. Each heap receives its own copy of that new object, taken before
        any heap could mutate it.
        """
        with NoTracing():
            for idx, (curref, curtyp, _) in enumerate(self._heap_entries):
                # TODO: using unify() is almost certainly wrong; just because the types
                # have some instances in common does not mean that the object actually
                # satisfies the requirements of `typ`:
                if not dynamic_typing.unify(curtyp, typ):
                    continue
                if self.smt_fork(smt.eq(curref, ref), probability_true=0.1):
                    debug("Heap key lookup", ref, ": Found existing", curref)
                    return self._heap_object(heap, idx)
            self._heap_entries.append((ref, typ, proxy_generator(typ)))
            debug("Heap key lookup", ref, ": Created new", name_of_type(typ))
            return self._heap_object(heap, len(self._heap_entries) - 1)

    @assert_tracing(False)
    def _heap_object(self, heap: SymbolicHeap, idx: int) -> object:
        if idx not in heap.objects:
            _, _, unmutated = self._heap_entries[idx]
            heap.objects[idx] = self.copy_into_heap(unmutated, heap)
        return heap.objects[idx]

    @assert_tracing(False)
    def copy_into_heap(self, unmutated: object, heap: SymbolicHeap) -> object:
        """
        Deep-copy `unmutated`, retargeting its HeapRef lookups from `self.heap` to `heap`.

        Records copy failures in `heap.copy_failures`.
        """
        memo: Dict = {id(self.heap): heap}
        memo[id(memo)] = [self.heap]
        cpy = deepcopyext(unmutated, CopyMode.BEST_EFFORT, memo)
        heap.copy_failures.extend(copy_failures(memo))
        return cpy

    def uniq(self):
        self.next_uniq += 1
        return "_{:x}".format(self.next_uniq)

    @assert_tracing(False)
    def smt_fanout(
        self,
        exprs_and_results: Sequence[Tuple[smt.ExprRef, object]],
        desc: str,
        weights: Optional[Sequence[float]] = None,
        none_of_the_above_weight: float = 0.0,
    ):
        """Performs a weighted binary search over the given SMT expressions.

        With ``none_of_the_above_weight > 0`` the expressions need not be
        exhaustive: the remaining case (no expression holds) becomes a weighted
        branch that returns ``NONE_OF_THE_ABOVE``.
        """
        exprs = [e for (e, _) in exprs_and_results]
        results = [r for (_, r) in exprs_and_results]
        final_weights = list([1.0] * len(exprs) if weights is None else weights)
        if none_of_the_above_weight > 0:
            exprs = exprs + [smt.not_(smt.or_(*exprs))]
            results = results + [NONE_OF_THE_ABOVE]
            final_weights = final_weights + [none_of_the_above_weight]
        if CROSSHAIR_EXTRA_ASSERTS:
            if len(final_weights) != len(exprs):
                raise CrossHairInternal("inconsistent smt_fanout exprs and weights")
            if not all(0 < w for w in final_weights):
                raise CrossHairInternal("smt_fanout weights must be greater than zero")
            if not self.is_possible(smt.or_(*exprs)):
                raise CrossHairInternal(
                    "no smt_fanout option is possible: " + repr(exprs)
                )
            if self.is_possible(smt.not_(smt.or_(*exprs))):
                raise CrossHairInternal(
                    "smt_fanout options are not exhaustive: " + repr(exprs)
                )

        def attempt(start: int, end: int):
            size = end - start
            if size == 1:
                return results[start]
            mid = (start + end) // 2
            left_exprs = exprs[start:mid]
            left_weight = sum(final_weights[start:mid])
            right_weight = sum(final_weights[mid:end])
            if self.smt_fork(
                smt.or_(*left_exprs),
                probability_true=left_weight / (left_weight + right_weight),
                desc=f"{desc}_fan_size_{size}",
            ):
                return attempt(start, mid)
            else:
                return attempt(mid, end)

        return attempt(0, len(exprs))

    @assert_tracing(False)
    def smt_fork(
        self,
        expr: Optional[smt.ExprRef] = None,
        desc: Optional[str] = None,
        probability_true: Optional[float] = None,
    ) -> bool:
        if expr is None:
            expr = smt.const((desc or "fork") + self.uniq(), smt.bool_sort)
        return self.choose_possible(expr, probability_true)

    def defer_assumption(self, description: str, checker: Callable[[], bool]) -> None:
        self._deferred_assumptions.append((description, checker))

    def extend_timeouts(
        self, constant_factor: float = 0.0, smt_multiple: Optional[float] = None
    ) -> None:
        self.execution_deadline += constant_factor
        if self.smt_timeout is not None and smt_multiple is not None:
            self.smt_timeout = int(self.smt_timeout * smt_multiple)
            self.solver.set_timeout(self.smt_timeout)
        if self.smt_rlimit is not None and smt_multiple is not None:
            self.smt_rlimit = int(self.smt_rlimit * smt_multiple)
            self.solver.set_rlimit(self.smt_rlimit)

    @overload
    def detach_path(self, exc: None = None) -> None: ...

    @overload
    def detach_path(self, exc: BaseException) -> BaseException: ...

    @overload
    def detach_path(self, exc: Optional[BaseException]) -> Optional[BaseException]: ...

    def detach_path(
        self, exc: Optional[BaseException] = None
    ) -> Optional[BaseException]:
        """
        Mark the current path exhausted.

        Also verifies all deferred assumptions.
        After detaching, the space may continue to be used (for example, to print
        realized symbolics).
        If given an exception that ends the path, returns a deeply realized copy of it.
        Internal exceptions that may interrupt any operation (timeouts,
        nondeterminism, solver failures) are returned as-is.
        """
        assert is_tracing()
        self._detach_path(exc)
        if exc is None or isinstance(exc, _INTERRUPTING_EXCEPTIONS):
            return exc
        with NoTracing():
            realized = deepcopyext(exc, CopyMode.REALIZE, {})
            realized.__traceback__ = exc.__traceback__
        return realized

    def _detach_path(self, currently_handling: Optional[BaseException]) -> None:
        with NoTracing():
            if self.is_detached:
                return
            # Give ourselves a time extension for deferred assumptions and
            # (likely) counterexample generation to follow.
            self.extend_timeouts(constant_factor=4.0, smt_multiple=2.0)
            self.is_detached = True
            if isinstance(currently_handling, _INTERRUPTING_EXCEPTIONS):
                # These exceptions can happen at any time; we may not be at a stem node.
                node = DetachedPathNode()
                self.choices_made.append(node)
                self._search_position = node.child
                return
            for description, checker in self._deferred_assumptions:
                with ResumedTracing():
                    check_ret = checker()
                if not prefer_true(check_ret):
                    node = self.grow_into(DetachedPathNode())
                    self.choices_made.append(node)
                    self._search_position = node.child
                    raise IgnoreAttempt("deferred assumption failed: " + description)
            if not isinstance(self._search_position, NodeStem):
                # Nondeterminism detected
                # We'll just overwrite the prior path with this one.
                # (note that this might leave some stats in the parents
                # that is no longer justified by the leaves?)
                if isinstance(self._search_position, DetachedPathNode):
                    return
                previous_node = self._search_position
                node = DetachedPathNode()
                if self.choices_made:
                    self.choices_made[-1].replace_child(previous_node, node)
                self.choices_made.append(node)
                self._search_position = node.child
                self.raise_not_deterministic(
                    previous_node,
                    f"Expect to detach path at a stem node, not at this node: {previous_node}",
                    currently_handling=currently_handling,
                )
            node = self.grow_into(DetachedPathNode())
            self.choices_made.append(node)
            self._search_position = node.child
            debug("Detached from search tree")

    def mark_approximate(self) -> None:
        """
        Record that this path models some values inexactly.

        A confirmation, or a path without a verification status, is bubbled as
        UNKNOWN. The path's stats keep its original status.
        """
        self.is_approximate = True

    def bubble_status(
        self, status: Optional[VerificationStatus]
    ) -> Tuple[Optional[VerificationStatus], bool]:
        """
        Record `status` as the result of this path.

        `status` may also be an object with a `verification_status` attribute,
        such as a `crosshair.core.CallAnalysis`; that attribute is recorded.

        Returns the resulting status of the whole tree, and whether the tree is
        exhausted.
        """
        status = getattr(status, "verification_status", status)
        leaf_stats = StateSpaceCounter({status: 1})
        if self.is_approximate and status in (None, VerificationStatus.CONFIRMED):
            status = VerificationStatus.UNKNOWN
        # In some cases, we might ignore an attempt while not at a leaf.
        if isinstance(self._search_position, NodeStem):
            self._search_position = self.grow_into(SearchLeaf(status, leaf_stats))
        else:
            assert isinstance(self._search_position, SearchTreeNode)
            self._search_position.exhausted = True
            self._search_position.status = status
        self._root.pathing_oracle.post_path_hook(self.choices_made)
        if not self.choices_made:
            return (status, True)
        for node in reversed(self.choices_made):
            node.update_status(status)
        if False:  # this is more noise than it's worth (usually)
            if in_debug():
                for line in debug_path_tree(
                    self._root, set(self.choices_made + [self._search_position])
                ):
                    debug(line)
        # debug('Path summary:', self.choices_made)
        first = self.choices_made[0]
        return (first.get_status(), first.is_exhausted())


class SimpleStateSpace(StateSpace):
    def __init__(self):
        super().__init__(process_time() + 10000.0, 10000.0, RootNode())
        self.mark_all_parent_frames()
