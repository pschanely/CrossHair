"""
Capture and compare the *behavior* of a callable: run it (symbolically or
concretely), summarize the outcome (return value, exception type, in-place
mutation), and compare two runs with symbolic-friendly equality.

Used by CrossHair-on-CrossHair tests (``compare_results``/``compare_returns``),
the ``diffbehavior`` command (``flexible_equal``), and the single-operation
differential shared by ``fuzz_core_test`` and the support measurement
(``run_differential`` over a ``CallSpec``). The differential also checks that an
unrealized container result behaves like the builtin type it models
(``probe_container_behavior``).

Nothing here reaches for ``crosshair.inputgen``, which needs hypothesis (a dev-only
extra): a caller builds the ``CallSpec`` and supplies its inputs.
"""

from array import array
from collections import Counter
from collections.abc import Set as AbcSet
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from struct import pack, unpack
from time import process_time
from typing import (
    AbstractSet,
    Any,
    Callable,
    Collection,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    Union,
)

from crosshair.core import (
    RESOURCE_EXHAUSTION_EXCEPTIONS,
    Patched,
    deep_realize,
    is_resource_exhaustion,
    pin_to,
    proxy_for_type,
    suspected_proxy_intolerance_exception,
)
from crosshair.gc_isolation import GcIsolation, collect_garbage
from crosshair.libimpl.builtinslib import (
    ModelingDirector,
    PreciseIeeeSymbolicFloat,
    RealBasedSymbolicFloat,
    SymbolicFloat,
)
from crosshair.statespace import (
    IgnoreAttempt,
    RootNode,
    StateSpace,
    StateSpaceContext,
    context_statespace,
)
from crosshair.tracers import COMPOSITE_TRACER, NoTracing, ResumedTracing
from crosshair.util import (
    CrosshairUnsupported,
    CrossHairValue,
    assert_tracing,
    ch_stack,
    debug,
    in_debug,
    name_of_type,
)


class _Unrealizable:
    """
    Sentinel type returned by `safe_deep_realize` when realization fails.

    Treated as equal to anything by `flexible_equal`, so unrealizable values
    do not poison comparisons (e.g. an arg that became a closed I/O stream).
    """

    def __repr__(self) -> str:
        return "<unrealizable>"


UNREALIZABLE = _Unrealizable()


def safe_deep_realize(
    value: object, label: str = "", memo: Optional[Dict] = None
) -> object:
    """
    Best-effort `deep_realize`.

    On any exception, debug-logs the failure and returns `UNREALIZABLE`,
    which `flexible_equal` treats as equal to anything. This is useful for
    diagnostic / comparison contexts (like post-state capture) where we
    don't want a non-realizable concrete object to mask the actual result.

    Pass a shared `memo` to preserve identity across multiple calls when
    realizing several values that may share substructure.
    """
    try:
        return deep_realize(value, memo)
    except Exception as exc:
        debug(
            "Could not realize",
            label or type(value).__name__,
            ":",
            type(exc).__name__,
            exc,
        )
        return UNREALIZABLE


def _is_nan(x: object) -> bool:
    if isinstance(x, float):
        return x != x
    if isinstance(x, Decimal):
        return x.is_nan()
    return False


def _float_ordinal(x: float) -> int:
    """Position of ``x`` among all floats; adjacent floats differ by 1."""
    bits = unpack("<q", pack("<d", x))[0]
    return -(bits & 0x7FFF_FFFF_FFFF_FFFF) if bits < 0 else bits


_BUILTIN_SCALAR_TYPES = frozenset((bool, int, float, complex))


def flexible_equal(a: object, b: object, max_ulps: int = 0) -> bool:
    """
    Compare values, recursing into containers.

    NaNs equal each other, and floats (or complex components) at most ``max_ulps``
    representable steps apart are equal. Mappings must also agree on key order.
    Builtin scalars (bool, int, float, and complex) of different types are unequal.
    """
    if a is b:
        return True
    if a is UNREALIZABLE or b is UNREALIZABLE:
        return True
    if (
        type(a) is not type(b)
        and type(a) in _BUILTIN_SCALAR_TYPES
        and type(b) in _BUILTIN_SCALAR_TYPES
    ):
        return False
    if type(a) is type(b) and type(a).__eq__ is object.__eq__:
        # If types match and it uses identity-equals, we can't do much. Assume equal.
        return True
    if _is_nan(a) and _is_nan(b):
        return True
    if max_ulps and isinstance(a, float) and isinstance(b, float):
        return abs(_float_ordinal(a) - _float_ordinal(b)) <= max_ulps
    if max_ulps and isinstance(a, complex) and isinstance(b, complex):
        return flexible_equal(a.real, b.real, max_ulps) and flexible_equal(
            a.imag, b.imag, max_ulps
        )
    if isinstance(a, Iterator) and isinstance(b, Iterator):
        a, b = list(a), list(b)
    if (
        type(a) == type(b)
        and isinstance(a, Collection)
        and not isinstance(a, (str, bytes, AbcSet))
    ):
        # Recursively apply flexible_equal for most containers:
        if len(a) != len(b):  # type: ignore
            return False
        if isinstance(a, Mapping):
            a, b = a.items(), b.items()  # type: ignore
        return all(
            flexible_equal(ai, bi, max_ulps)
            for ai, bi in zip(a, b)  # type: ignore
        )

    return a == b


@dataclass(eq=False)
class ExecutionResult:
    ret: object  # return value
    exc: Optional[BaseException]  # exception raised, if any
    tb: Optional[str]
    # args after the function terminates:
    post_args: Sequence
    post_kwargs: Mapping[str, object]
    # True when exc came from realizing the return value, not from the call:
    realization_raised: bool = False

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExecutionResult):
            return False
        return self.matches(other)

    def matches(self, other: "ExecutionResult", max_ulps: int = 0) -> bool:
        """
        Compare with ``flexible_equal``, under the given float tolerance.

        An exception raised by the call never matches one raised while realizing
        the return value.
        """
        return (
            flexible_equal(self.ret, other.ret, max_ulps)
            and type(self.exc) == type(other.exc)
            and self.realization_raised == other.realization_raised
            and flexible_equal(self.post_args, other.post_args, max_ulps)
            and flexible_equal(self.post_kwargs, other.post_kwargs, max_ulps)
        )

    def describe(self, include_postexec=False) -> str:
        ret = ""
        if self.exc:
            exc = self.exc
            exc_type = name_of_type(type(exc))
            tb = self.tb or "(missing traceback)"
            source = (
                " (raised while realizing the result)"
                if self.realization_raised
                else ""
            )
            ret = f"exc={exc_type}: {str(exc)}{source} {tb}"
        else:
            ret = f"ret={self.ret!r}"
        if include_postexec:
            a = [repr(a) for a in self.post_args]
            a += [f"{k}={v!r}" for k, v in self.post_kwargs.items()]
            ret += f"  post=({', '.join(a)})"
        return ret


@dataclass
class IterableResult:
    values: tuple
    typ: type


# The canonical builtin value types -- ``type(x) -> int`` is a stable, identity-eq
# inversion target, so these stay gradable.
_GRADABLE_CLASSES = frozenset(
    (int, float, bool, str, bytes, bytearray, list, tuple, dict, set, frozenset)
)


def _is_opaque(v: object, _depth: int = 0) -> bool:
    """True when value-comparing ``v`` (a result value) is meaningless: it is, or
    contains, an identity-eq object -- a callable, hash object, file handle, or an
    arbitrary class instance whose ``__eq__`` is ``object``'s.  ``run_differential``
    SKIPS such outputs (an honest "not checked") rather than reporting a spurious
    C-vs-Python-reimpl divergence, and the support map greys the same ops.

    Classes are split: a *canonical* builtin type (``type(x) -> int``) is a stable,
    identity-eq inversion target, so it stays gradable.  But an arbitrary class --
    e.g. the per-encoding StreamReader that ``codecs.getreader`` returns -- is no
    more checkable than a bare function, so it is opaque like any callable."""
    if v is None:
        return False
    if isinstance(v, type):
        return v not in _GRADABLE_CLASSES
    if callable(v):
        return True
    if isinstance(v, (str, bytes, bytearray, range)):
        return False
    if _depth < 3:
        if isinstance(v, Mapping):
            return any(_is_opaque(x, _depth + 1) for x in v.values())
        if isinstance(v, (list, tuple, set, frozenset)):
            return any(_is_opaque(x, _depth + 1) for x in v)
    return type(v).__eq__ is object.__eq__


def summarize_execution(
    fn: Callable,
    args: Sequence[object] = (),
    kwargs: Optional[Mapping[str, object]] = None,
    detach_path: bool = True,
) -> ExecutionResult:
    if not kwargs:
        kwargs = {}
    ret: object = None
    exc: Optional[Exception] = None
    tbstr: Optional[str] = None
    realization_raised = False
    try:
        possibly_symbolic_ret = fn(*args, **kwargs)
        if hasattr(possibly_symbolic_ret, "__next__"):
            # Summarize any iterator as the values it produces, plus its type:
            possibly_symbolic_ret = IterableResult(
                tuple(possibly_symbolic_ret), type(possibly_symbolic_ret)
            )
    except Exception as e:
        exc = e
    if detach_path:
        context_statespace().detach_path(exc)
    # Per-element best-effort realization: an unrealizable arg becomes
    # UNREALIZABLE (compares equal to anything in flexible_equal) without
    # poisoning sibling args. A shared memo preserves identity across
    # arguments that alias the same object.
    memo: Dict = {}
    args = tuple(
        safe_deep_realize(a, label=f"argument {idx + 1}", memo=memo)
        for idx, a in enumerate(args)
    )
    kwargs = {
        k: safe_deep_realize(v, label=f"keyword argument {k!r}", memo=memo)
        for k, v in kwargs.items()
    }
    if exc is None:
        try:
            ret = deep_realize(possibly_symbolic_ret)
        except Exception as e:
            exc = e
            realization_raised = True
    if exc is not None:
        traceback = exc.__traceback__
        exc = deep_realize(exc)
        # NOTE: deep_realize somehow empties the __traceback__ member; re-assign it:
        exc.__traceback__ = traceback
        tbstr = ch_stack(currently_handling=exc)
        if in_debug():
            debug("hit exception:", type(exc), exc, tbstr)
    return ExecutionResult(ret, exc, tbstr, args, kwargs, realization_raised)


def _children(value: object) -> Iterable[object]:
    """The keys, values, or items of a builtin container; empty for anything else."""
    if isinstance(value, Mapping):
        return [*value.keys(), *value.values()]
    if isinstance(value, (list, tuple, AbcSet)):
        return value
    if isinstance(value, IterableResult):
        return value.values
    return ()


def _crosshair_types_within(value: object, depth: int = 0) -> Set[str]:
    """Name the CrossHair value types found in (possibly nested) builtin containers."""
    with NoTracing():
        if isinstance(value, CrossHairValue):
            return {name_of_type(type(value))}
        if depth >= 4:
            return set()
        return set().union(
            *(_crosshair_types_within(child, depth + 1) for child in _children(value))
        )


def _contains_float(value: object, depth: int = 0) -> bool:
    """Whether a float or complex appears in ``value`` or its (possibly nested)
    containers."""
    if isinstance(value, (float, complex)):
        return True
    if depth >= 4:
        return False
    return any(_contains_float(child, depth + 1) for child in _children(value))


@dataclass
class ResultComparison:
    left: ExecutionResult
    right: ExecutionResult

    def unrealized_types(self) -> Set[str]:
        """Name CrossHair value types that survived realization of the symbolic run."""
        left = self.left
        return _crosshair_types_within((left.ret, left.post_args, left.post_kwargs))

    def __bool__(self):
        if self.left.realization_raised or self.unrealized_types():
            return False
        return self.left == self.right and type(self.left) == type(self.right)

    def __repr__(self):
        left, right = self.left, self.right
        include_postexec = left.ret == right.ret and type(left.exc) == type(right.exc)
        unrealized = self.unrealized_types()
        prefix = f"unrealized {', '.join(sorted(unrealized))}: " if unrealized else ""
        return (
            prefix
            + left.describe(include_postexec)
            + "  <--symbolic-vs-concrete-->  "
            + right.describe(include_postexec)
        )


@dataclass
class ComparisonTally:
    num_normal_returns: int = 0


_ACTIVE_TALLY: Optional[ComparisonTally] = None


@contextmanager
def tally_comparisons() -> Iterator[ComparisonTally]:
    """
    Count the ``compare_results`` calls (made within the block) whose arms match
    and return without raising.
    """
    global _ACTIVE_TALLY
    prior_tally, _ACTIVE_TALLY = _ACTIVE_TALLY, ComparisonTally()
    try:
        yield _ACTIVE_TALLY
    finally:
        _ACTIVE_TALLY = prior_tally


def compare_returns(fn: Callable, *a: object, **kw: object) -> ResultComparison:
    comparison = compare_results(fn, *a, **kw)
    comparison.left.post_args = ()
    comparison.left.post_kwargs = {}
    comparison.right.post_args = ()
    comparison.right.post_kwargs = {}
    return comparison


@assert_tracing(True)
def compare_results(fn: Callable, *a: object, **kw: object) -> ResultComparison:
    original_a = deepcopy(a)
    original_kw = deepcopy(kw)
    symbolic_result = summarize_execution(fn, a, kw)

    concrete_a = deep_realize(original_a)
    concrete_kw = deep_realize(original_kw)

    # Check that realization worked, too:
    with NoTracing():
        labels_and_args = [
            *(
                (f"Argument {idx + 1}", a[idx], arg)
                for idx, arg in enumerate(concrete_a)
            ),
            *((f"Keyword argument '{k}'", kw[k], v) for k, v in concrete_kw.items()),
        ]
        for label, symbolic_arg, concrete_arg in labels_and_args:
            with ResumedTracing():
                symbolic_type = type(symbolic_arg)
                concrete_type = type(concrete_arg)
            true_concrete_type = type(concrete_arg)
            assert true_concrete_type == concrete_type, (
                f"{label} did not realize. It is {true_concrete_type} instead of {concrete_type}."
            )
            assert true_concrete_type == symbolic_type, (
                f"{label} should realize to {symbolic_type}; it is {true_concrete_type} instead."
            )

    with NoTracing():
        concrete_result = summarize_execution(
            fn, concrete_a, concrete_kw, detach_path=False
        )
        debug("concrete_result:", concrete_result)

    ret = ResultComparison(symbolic_result, concrete_result)
    if ret and symbolic_result.exc is None and _ACTIVE_TALLY is not None:
        _ACTIVE_TALLY.num_normal_returns += 1
    return ret


# ---------------------------------------------------------------------------
# container probes: how a container behaves under type-sensitive operations
# (iteration, repr, equality and arithmetic against builtin containers with the
# same contents, ...).  An unrealized symbolic result must yield the same
# outcomes as the concrete result it models.
# ---------------------------------------------------------------------------

CONTAINER_RESULT_TYPES: Tuple[type, ...] = (
    list,
    tuple,
    dict,
    set,
    frozenset,
    str,
    bytes,
    bytearray,
    array,
    type({}.keys()),
    type({}.values()),
    type({}.items()),
)

ProbeOutcome = Tuple[str, object]


def _outcome(thunk: Callable[[], object]) -> ProbeOutcome:
    try:
        return ("returns", thunk())
    except RESOURCE_EXHAUSTION_EXCEPTIONS:
        raise
    except Exception as exc:
        return ("raises", type(exc).__name__)


def _type_name(value: object) -> str:
    return type(value).__name__


def _is_unordered(value: object) -> bool:
    return isinstance(value, (set, frozenset))


def _iteration_outcome(
    value: object, iterate: Callable[[Any], Iterable[object]]
) -> ProbeOutcome:
    def run() -> object:
        items = list(iterate(value))
        return sorted(map(repr, items)) if _is_unordered(value) else items

    return _outcome(run)


def _repr_outcome(value: object) -> ProbeOutcome:
    def run() -> object:
        text = repr(value)
        return "".join(sorted(text)) if _is_unordered(value) else text

    return _outcome(run)


def containers_with_same_contents(value: Iterable[object]) -> Dict[str, Any]:
    """Containers of several builtin types holding the items of a concrete value."""
    items = list(value)
    comparands: Dict[str, Any] = {"list": items, "tuple": tuple(items)}
    try:
        comparands["set"] = set(items)
        comparands["frozenset"] = frozenset(items)
    except TypeError:
        pass
    if isinstance(value, dict):
        comparands["dict"] = dict(value)
    if isinstance(value, array):
        comparands["array"] = array(value.typecode, items)  # type: ignore
    return comparands


def probe_container_behavior(
    value: Any, comparands: Mapping[str, Any]
) -> Dict[str, ProbeOutcome]:
    """
    Map each probe of ``value``'s behavior to its outcome.

    ``comparands`` come from ``containers_with_same_contents``.
    """
    sample_items = comparands["list"][:1]
    outcomes = {
        "iter": _iteration_outcome(value, iter),
        "reversed": _iteration_outcome(value, reversed),
        "contains item": _outcome(lambda: [x in value for x in sample_items]),
        "type": _outcome(lambda: _type_name(value)),
        "repr": _repr_outcome(value),
        "len": _outcome(lambda: len(value)),
        "bool": _outcome(lambda: bool(value)),
        "hashable": _outcome(lambda: hash(value) is not None),
        "* 2": _outcome(lambda: _type_name(value * 2)),
        "2 *": _outcome(lambda: _type_name(2 * value)),
    }
    for name, other in comparands.items():
        outcomes.update(
            {
                f"isinstance(_, {name})": _outcome(
                    lambda: isinstance(value, type(other))
                ),
                f"_ == {name}": _outcome(lambda: value == other),
                f"{name} == _": _outcome(lambda: other == value),
                f"_ != {name}": _outcome(lambda: value != other),
                f"_ < {name}": _outcome(lambda: value < other),
                f"_ + {name}": _outcome(lambda: _type_name(value + other)),
                f"{name} + _": _outcome(lambda: _type_name(other + value)),
                f"_ | {name}": _outcome(lambda: _type_name(value | other)),
            }
        )
    return outcomes


# ---------------------------------------------------------------------------
# single-operation differential: run an op with symbolic args pinned to chosen
# concrete values, then concretely, and compare.  A difference in return value,
# exception type, or in-place mutation is a soundness bug.  Shared by
# fuzz_core_test (assert no divergence) and the support measurement (color a cell
# black on any divergence).
# ---------------------------------------------------------------------------


class SkipReason(Enum):
    """Why ``run_differential`` did not compare an input."""

    UNPINNED = "unpinned"  # no path pinned the symbolic args within the budget
    # The input can't be copied, or the op rejected the pinned symbolic proxy:
    UNSUPPORTED = "unsupported"
    ERRORED = "errored"  # the engine failed (UnknownSatisfiability, internal error)
    NONDETERMINISTIC = "nondeterministic"  # two concrete runs disagreed
    OPAQUE = "opaque"  # the concrete result is not value-comparable
    EXHAUSTED = "exhausted"  # the symbolic run ran out of stack or memory


# Thorough defaults (the support measurement's "leave no divergence unfound"
# budget).  A latency-sensitive caller (fuzz_core_test) passes a much smaller
# budget: nearly every input that pins at all does so on the first iteration in
# well under a second, so a large budget only slows the inputs that never pin.
_DIFF_MAX_PIN_ITERS = 80
_DIFF_PIN_TIMEOUT = 10.0


@dataclass(frozen=True)
class FloatModel:
    """A symbolic float type to run under, and how closely its floats must match."""

    symbolic_type: Optional[Type[SymbolicFloat]]  # None: let each path choose
    max_ulps: int = 0

    def describe(self) -> str:
        if self.symbolic_type is None:
            return ""
        tolerance = f", max_ulps={self.max_ulps}" if self.max_ulps else ""
        return f" (under {self.symbolic_type.__name__}{tolerance})"


ANY_FLOAT_MODEL = FloatModel(None)
IEEE_FLOAT_MODEL = FloatModel(PreciseIeeeSymbolicFloat)
# Exact real arithmetic differs from IEEE rounding in the last bits.
REAL_FLOAT_MODEL = FloatModel(RealBasedSymbolicFloat, max_ulps=4)


@dataclass(frozen=True)
class CallSpec:
    """How to call one operation.

    ``expr`` is eval-able source over ``arg_names`` (a method's receiver comes first
    and is named ``a``).  It is source rather than a callable because operators MUST
    be applied with operator syntax: ``list.__ge__(a, b)`` rejects a symbolic
    receiver, where ``a >= b`` does not.

    ``crosshair.inputgen.op_call``/``func_call`` build these, and
    ``crosshair.inputgen.inputs_for`` generates argument tuples for one.
    """

    fn: Any  # the underlying callable, for signature-based input generation
    expr: str
    arg_names: Tuple[str, ...]
    eval_globals: Mapping[str, Any]  # names ``expr`` needs beyond ``arg_names``
    # Index of the call shape this spec drives, into the ordered shape list of its
    # ``signature``.  An op is driven once per shape: shapes differ in which
    # arguments they pass -- a different overload arity (pow's 2- and 3-argument
    # forms) or the optional/keyword-only tail filled in (subn's ``count``).
    # ``inputs_for`` regenerates a shape's inputs from this index.
    shape: int
    # The typeshed signature ``expr`` was built from: (receiver type, or None for a
    # free function; stub module; name).  None locates it from ``fn``.
    signature: Optional[Tuple[Optional[type], str, str]] = None

    def accepts(self, values: Sequence[Any]) -> bool:
        """Whether an argument tuple fits this expression."""
        return len(values) == len(self.arg_names)

    def invoke(self, values: Sequence[Any]) -> Any:
        """Evaluate the operation on one argument tuple."""
        return eval(
            self.expr, dict(self.eval_globals), dict(zip(self.arg_names, values))
        )


@dataclass
class Divergence:
    """
    A symbolic-vs-concrete mismatch on one input.

    With empty ``probes``, the operation's results differ, and ``concrete`` and
    ``symbolic`` summarize the operation itself.  Otherwise its (container)
    results behave differently: ``probes`` names the mismatching probes, and
    ``concrete`` and ``symbolic`` summarize the probe runs, whose return values map
    probe names to outcomes.
    """

    args: tuple  # the concrete inputs that diverged
    concrete: ExecutionResult
    symbolic: ExecutionResult
    probes: Tuple[str, ...] = ()
    float_model: FloatModel = ANY_FLOAT_MODEL

    def describe(self) -> str:
        if not self.probes:
            return (
                f"on {self.args!r}{self.float_model.describe()}:\n"
                f"  concrete: {self.concrete.describe(include_postexec=True)}\n"
                f"  symbolic: {self.symbolic.describe(include_postexec=True)}"
            )
        header = (
            f"on {self.args!r}{self.float_model.describe()},"
            " the unrealized result behaves differently"
        )
        if self.symbolic.exc is not None:
            return f"{header}; probing it raised {self.symbolic.describe()}"
        symbolic, concrete = self.symbolic.ret, self.concrete.ret
        return f"{header}:\n" + "\n".join(
            f"  {p}: symbolic {symbolic[p]!r}, concrete {concrete[p]!r}"  # type: ignore
            for p in self.probes
        )


@dataclass
class DiffResult:
    # Number of symbolic runs (pinned + compared); an input involving floats is run
    # once per float model:
    checked: int
    divergence: Optional[Divergence]  # first symbolic-vs-concrete mismatch, if any
    skipped: Counter[SkipReason] = field(default_factory=Counter)
    probes_checked: int = 0  # number of container results probed symbolically
    tolerated_probe_divergences: Set[str] = field(default_factory=set)


def _union_of(types: Iterable[object]) -> object:
    """Union of proxy types, order-preserved and de-duplicated."""
    uniq = tuple(dict.fromkeys(types))
    return uniq[0] if len(uniq) == 1 else Union[uniq]  # type: ignore


def _proxy_type(v: object) -> object:
    """A (possibly parameterized) type to build a symbolic stand-in for ``v``.

    A container's element type is a union over all of its elements."""
    t = type(v)
    if t is list:
        return List[_union_of(_proxy_type(x) for x in v)] if v else List[int]  # type: ignore
    if t is set:
        return Set[_union_of(_proxy_type(x) for x in v)] if v else Set[int]  # type: ignore
    if t is frozenset:
        return FrozenSet[_union_of(_proxy_type(x) for x in v)] if v else FrozenSet[int]  # type: ignore
    if t is tuple:
        return Tuple[tuple(_proxy_type(x) for x in v)] if v else Tuple[()]  # type: ignore
    if t is dict:
        if v:
            keys = _union_of(_proxy_type(k) for k in v)  # type: ignore
            vals = _union_of(_proxy_type(x) for x in v.values())  # type: ignore
            return Dict[keys, vals]  # type: ignore
        return Dict[int, int]
    return t


def run_symbolic_pinned(
    applier: Callable,
    arg_names: Sequence[str],
    concrete_vals: Sequence[object],
    max_pin_iters: int = _DIFF_MAX_PIN_ITERS,
    pin_timeout: float = _DIFF_PIN_TIMEOUT,
    float_model: FloatModel = ANY_FLOAT_MODEL,
) -> Union[ExecutionResult, SkipReason]:
    """Run ``applier(*symbolic)`` with each symbolic arg pinned to its concrete
    value; return the ExecutionResult, or the ``SkipReason`` it could not be
    obtained.  ``pin_timeout`` caps each pin-and-run attempt (in process-time
    seconds).  Symbolic floats use ``float_model``'s symbolic type, if any."""
    search_root = RootNode()
    with COMPOSITE_TRACER, NoTracing():
        for _itr in range(1, max_pin_iters + 1):
            space = StateSpace(process_time() + pin_timeout, search_root=search_root)
            try:
                with Patched(), GcIsolation(), StateSpaceContext(space):
                    if float_model.symbolic_type is not None:
                        director = space.extra(ModelingDirector)
                        director.global_representations[float] = (
                            float_model.symbolic_type
                        )
                    proxies = {
                        n: proxy_for_type(_proxy_type(v), n)
                        for n, v in zip(arg_names, concrete_vals)
                    }
                    with ResumedTracing():
                        # Pin each symbolic proxy to its concrete value, then run.
                        for name, value in zip(arg_names, concrete_vals):
                            pin_to(proxies[name], value)
                        res = summarize_execution(
                            applier, [proxies[n] for n in arg_names]
                        )
                        collect_garbage()
                # A proxy-intolerance TypeError (a C fn / coercion refusing the
                # symbolic value) is caught INSIDE summarize_execution and recorded
                # as res.exc.  The real analysis loop reclassifies it as
                # CrosshairUnsupported (see core.ExceptionFilter); do the same here
                # so it reads as "op unsupported", not "the op raised TypeError".
                if (
                    isinstance(res.exc, Exception)
                    and not res.realization_raised
                    and suspected_proxy_intolerance_exception(res.exc)
                ):
                    return SkipReason.UNSUPPORTED
                if is_resource_exhaustion(res.exc):
                    return SkipReason.EXHAUSTED
                return res
            except IgnoreAttempt:
                pass  # this path didn't match the concrete value; try another
            except (KeyboardInterrupt, SystemExit):
                raise
            except CrosshairUnsupported:
                # The engine explicitly can't model this op here -- a coverage gap,
                # not a divergence.  (The op's OWN exceptions are Exception
                # subclasses, caught inside summarize_execution and compared.)
                return SkipReason.UNSUPPORTED
            except BaseException:
                return SkipReason.ERRORED
            _analysis, exhausted = space.bubble_status(None)
            if exhausted:
                return SkipReason.UNPINNED
    return SkipReason.UNPINNED


def _probe_divergence(
    call: CallSpec,
    vals: Sequence[object],
    concrete: ExecutionResult,
    max_pin_iters: int,
    pin_timeout: float,
    float_model: FloatModel,
    tolerated_probes: AbstractSet[str],
    result: DiffResult,
) -> Optional[Divergence]:
    """Probe the unrealized symbolic result of ``call`` on ``vals`` against
    the concrete one, tallying into ``result``; return any untolerated mismatch."""
    comparands = containers_with_same_contents(concrete.ret)  # type: ignore

    def probe_applier(*vs):
        return probe_container_behavior(call.invoke(vs), comparands)

    concrete_probes = summarize_execution(
        probe_applier, deepcopy(list(vals)), detach_path=False
    )
    if concrete_probes.exc is not None:
        result.skipped[SkipReason.NONDETERMINISTIC] += 1
        return None
    symbolic_probes = run_symbolic_pinned(
        probe_applier, call.arg_names, vals, max_pin_iters, pin_timeout, float_model
    )
    if isinstance(symbolic_probes, SkipReason):
        result.skipped[symbolic_probes] += 1
        return None
    result.probes_checked += 1
    expected: Dict[str, object] = concrete_probes.ret  # type: ignore
    if symbolic_probes.exc is not None:
        return Divergence(
            tuple(vals), concrete_probes, symbolic_probes, tuple(expected), float_model
        )
    actual: Dict[str, object] = symbolic_probes.ret  # type: ignore
    diverging = [p for p, outcome in expected.items() if actual.get(p) != outcome]
    result.tolerated_probe_divergences.update(
        p for p in diverging if p in tolerated_probes
    )
    untolerated = tuple(p for p in diverging if p not in tolerated_probes)
    if not untolerated:
        return None
    return Divergence(
        tuple(vals), concrete_probes, symbolic_probes, untolerated, float_model
    )


def run_differential(
    call: CallSpec,
    inputs: Sequence[Sequence[object]],
    max_pin_iters: int = _DIFF_MAX_PIN_ITERS,
    pin_timeout: float = _DIFF_PIN_TIMEOUT,
    tolerated_probes: AbstractSet[str] = frozenset(),
    float_models: Tuple[FloatModel, ...] = (IEEE_FLOAT_MODEL, REAL_FLOAT_MODEL),
) -> DiffResult:
    """Drive one operation on each of ``inputs``, comparing a symbolic run (args
    pinned to the input) against a concrete run.  When the concrete run returns a
    container, a second symbolic run also compares how the unrealized result
    behaves (``probe_container_behavior``).

    When floats (or complex numbers) appear in the input or the concrete result,
    the symbolic run happens under each of ``float_models``, matching within each
    model's ULP tolerance.  Container probes run under the first of
    ``float_models`` only.

    Returns a ``DiffResult`` with the count of inputs actually driven (and
    probed), the per-reason count of skipped runs, and the first ``Divergence``
    (or None if all matched).  Mismatches on ``tolerated_probes`` are recorded in
    the result rather than reported as divergences.  ``max_pin_iters`` and
    ``pin_timeout`` bound the per-run pin search; use small values when speed
    matters more than pinning every container shape (a run that can't pin in
    budget is skipped as ``SkipReason.UNPINNED``).

    Generate ``inputs`` with ``crosshair.inputgen.inputs_for(call)``, which fits
    them to ``call``'s overload shape."""

    def applier(*vs):
        return call.invoke(vs)

    result = DiffResult(0, None)
    for vals in inputs:
        debug("differential:", call.expr, "with", vals)
        try:
            args1, args2 = deepcopy(list(vals)), deepcopy(list(vals))
        except Exception:
            result.skipped[SkipReason.UNSUPPORTED] += 1
            continue
        concrete = summarize_execution(applier, args1, detach_path=False)
        # Nondeterministic op?  If a second concrete run disagrees, the output
        # isn't a function of the inputs (RNG / time / id / set-ordering), so a
        # symbolic-vs-concrete mismatch here is meaningless -- skip the input.
        concrete2 = summarize_execution(applier, args2, detach_path=False)
        if concrete != concrete2:
            result.skipped[SkipReason.NONDETERMINISTIC] += 1
            continue
        if concrete.realization_raised:
            result.skipped[SkipReason.OPAQUE] += 1
            continue
        if concrete.exc is None and _is_opaque(concrete.ret):
            # Output is (or contains) an identity-eq value -- not value-comparable,
            # so a symbolic-vs-concrete mismatch here is spurious (C vs Python
            # reimpl).  The support map greys these too.
            result.skipped[SkipReason.OPAQUE] += 1
            continue
        models = (
            float_models
            if _contains_float((vals, concrete.ret))
            else (ANY_FLOAT_MODEL,)
        )
        for float_model in models:
            symbolic = run_symbolic_pinned(
                applier, call.arg_names, vals, max_pin_iters, pin_timeout, float_model
            )
            if isinstance(symbolic, SkipReason):
                result.skipped[symbolic] += 1
                continue
            result.checked += 1
            if symbolic.matches(concrete, float_model.max_ulps):
                continue
            result.divergence = Divergence(
                tuple(vals), concrete, symbolic, float_model=float_model
            )
            return result
        if concrete.exc is None and isinstance(concrete.ret, CONTAINER_RESULT_TYPES):
            result.divergence = _probe_divergence(
                call,
                vals,
                concrete,
                max_pin_iters,
                pin_timeout,
                models[0],
                tolerated_probes,
                result,
            )
            if result.divergence is not None:
                return result
    return result
