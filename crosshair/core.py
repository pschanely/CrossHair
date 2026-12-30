# TODO: drop to PDB option
# TODO: detect problems with backslashes in docstrings

# *** Not prioritized for v0 ***
# TODO: increase test coverage: TypeVar('T', int, str) vs bounded type vars
# TODO: consider raises conditions (guaranteed to raise, guaranteed to not raise?)
# TODO: precondition strengthening ban (Subclass constraint rule)
# TODO: mutating symbolic Callables?
# TODO: contracts on the contracts of function and object inputs/outputs?

import enum
import functools
import inspect
import linecache
import os.path
import sys
import threading
import time
import traceback
import types
import typing
from collections import ChainMap, defaultdict, deque
from contextlib import ExitStack
from dataclasses import dataclass, replace
from inspect import BoundArguments, Signature, isabstract
from time import process_time
from traceback import (
    StackSummary,
    extract_stack,
    extract_tb,
    format_exc,
    format_exception,
)
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    FrozenSet,
    Generic,
    Iterable,
    Iterator,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    overload,
)

import typing_extensions
import typing_inspect  # type: ignore

from crosshair import dynamic_typing, smt
from crosshair.auditwall import SideEffectDetected
from crosshair.codeconfig import collect_options
from crosshair.condition_parser import (
    ConditionExpr,
    ConditionExprType,
    Conditions,
    condition_parser,
    get_current_parser,
)
from crosshair.copyext import CopyFailure, CopyMode, copy_failures, deepcopyext
from crosshair.enforce import (
    EnforcedConditions,
    NoEnforce,
    PostconditionFailed,
    PreconditionFailed,
    WithEnforcement,
)
from crosshair.fnutil import (
    FunctionInfo,
    bind_receiver,
    get_top_level_classes_and_functions,
    resolve_signature,
)
from crosshair.lazy_registration import (
    clear_lazy_registrations,
    register_lazy_module,
)
from crosshair.options import DEFAULT_OPTIONS, AnalysisOptions, AnalysisOptionSet
from crosshair.register_contract import clear_contract_registrations, get_contract
from crosshair.statespace import (
    AnalysisMessage,
    MessageType,
    RootNode,
    SimpleStateSpace,
    StateSpace,
    StateSpaceContext,
    VerificationStatus,
    assert_no_forks,
    context_statespace,
    optional_context_statespace,
    prefer_true,
)
from crosshair.tracers import (
    COMPOSITE_TRACER,
    CompositeTracer,
    DeadlineCheck,
    NoTracing,
    PatchingModule,
    ResumedTracing,
    TracingModule,
    check_opcode_support,
    is_tracing,
)
from crosshair.type_repo import get_subclass_map
from crosshair.util import (
    ATOMIC_IMMUTABLE_TYPES,
    UNABLE_TO_REPR_TEXT,
    AttributeHolder,
    CrossHairInternal,
    CrosshairUnsupported,
    CrossHairValue,
    EvalFriendlyReprContext,
    IdKeyedDict,
    IgnoreAttempt,
    NotDeterministic,
    ReferencedIdentifier,
    UnexploredPath,
    assert_tracing,
    ch_stack,
    debug,
    eval_friendly_repr,
    format_boundargs,
    frame_summary_for_fn,
    in_debug,
    method_identifier,
    name_of_type,
    origin_of,
    python_type,
    renamed_function,
    samefile,
    smtlib_typename,
    sourcelines,
    type_args_of,
    warn,
)

_MISSING = object()


_OPCODE_PATCHES: List[TracingModule] = []

_PATCH_REGISTRATIONS: Dict[Callable, Callable] = {}
_INCLUDE_REGISTERED_CONTRACTS = False

_PATCH_LOCK = threading.RLock()
_PATCHED_DEPTH = 0
_ACTIVE_PATCHES: Dict[Callable, Callable] = {}
_ACTIVE_OPCODE_MODULES: List[TracingModule] = []


class Patched:
    def __enter__(self):
        global _PATCHED_DEPTH
        with _PATCH_LOCK:
            if len(_OPCODE_PATCHES) == 0:
                raise CrossHairInternal("Opcode patches haven't been loaded yet.")
            if _PATCHED_DEPTH == 0:
                _ACTIVE_PATCHES.clear()
                _ACTIVE_PATCHES.update(
                    (fn, patch)
                    for fn, patch in _PATCH_REGISTRATIONS.items()
                    if get_contract(fn) is None
                )
                if _INCLUDE_REGISTERED_CONTRACTS:
                    _ACTIVE_PATCHES.update(_registered_contract_patches())
                COMPOSITE_TRACER.patching_module.add(_ACTIVE_PATCHES)
                _ACTIVE_OPCODE_MODULES.clear()
                try:
                    for module in _OPCODE_PATCHES:
                        COMPOSITE_TRACER.push_module(module)
                        _ACTIVE_OPCODE_MODULES.append(module)
                except BaseException:
                    for module in reversed(_ACTIVE_OPCODE_MODULES):
                        COMPOSITE_TRACER.pop_config(module)
                    _ACTIVE_OPCODE_MODULES.clear()
                    COMPOSITE_TRACER.patching_module.pop(_ACTIVE_PATCHES)
                    _ACTIVE_PATCHES.clear()
                    raise
            _PATCHED_DEPTH += 1
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _PATCHED_DEPTH
        with _PATCH_LOCK:
            _PATCHED_DEPTH -= 1
            if _PATCHED_DEPTH == 0:
                for module in reversed(_ACTIVE_OPCODE_MODULES):
                    COMPOSITE_TRACER.pop_config(module)
                _ACTIVE_OPCODE_MODULES.clear()
                COMPOSITE_TRACER.patching_module.pop(_ACTIVE_PATCHES)
                _ACTIVE_PATCHES.clear()
        return False


class _StandaloneStatespace(ExitStack):
    def __enter__(self) -> StateSpace:  # type: ignore
        # We explicitly don't set up contexts to enforce conditions - that's because
        # conditions involve a choice, and standalone_statespace is for testing that
        # does not require making any choices.
        super().__enter__()
        space = SimpleStateSpace()
        self.enter_context(condition_parser(DEFAULT_OPTIONS.analysis_kind))
        self.enter_context(Patched())
        self.enter_context(StateSpaceContext(space))
        COMPOSITE_TRACER.trace_caller()
        self.enter_context(COMPOSITE_TRACER)
        return space


standalone_statespace = _StandaloneStatespace()


# Exceptions that symbolic execution can raise spuriously, because CrossHair's own
# frames and data structures consume stack and memory.
RESOURCE_EXHAUSTION_EXCEPTIONS = (RecursionError, MemoryError)


def suspected_proxy_intolerance_exception(exc_value: Exception) -> bool:
    # NOTE: this is an intentionally very hacky function that is used to
    # skip iterations where a symbolic is used in some function that can't
    # accept it.
    # As the standard library gets more and more support, this is
    # less necessary.
    # Although it would still provide value for 3rd party libraries
    # implemented in C, the long-term goal is to remove it and just let
    # CrossHair be noisy where it isn't supported.

    if not isinstance(exc_value, TypeError):
        return False
    exc_str = str(exc_value)
    atomic_symbolic = "SymbolicInt" in exc_str or "SymbolicFloat" in exc_str
    if (
        atomic_symbolic
        or "SymbolicStr" in exc_str
        or "SymbolicBytes" in exc_str
        or "__hash__ method should return an integer" in exc_str
        or "expected string or bytes-like object" in exc_str
    ):
        if (
            "can only concatenate" in exc_str
            or "NoneType" in exc_str
            or "object is not callable" in exc_str
        ):
            # https://github.com/pschanely/CrossHair/issues/234
            # (the three conditions above correspond to examples 2, 3, and 4)
            return False
        if atomic_symbolic and "object is not iterable" in exc_str:
            # https://github.com/pschanely/CrossHair/issues/322
            return False
        return True
    return False


@dataclass
class CallAnalysis:
    verification_status: Optional[VerificationStatus] = None  # None means "ignore"
    messages: Sequence[AnalysisMessage] = ()
    failing_precondition: Optional[ConditionExpr] = None
    failing_precondition_reason: str = ""


class ExceptionFilter:
    analysis: CallAnalysis
    ignore: bool = False
    ignore_with_confirmation: bool = False
    user_exc: Optional[Tuple[BaseException, StackSummary]] = None
    expected_exceptions: Tuple[Type[BaseException], ...]

    def __init__(
        self, expected_exceptions: FrozenSet[Type[BaseException]] = frozenset()
    ):
        self.expected_exceptions = tuple(expected_exceptions)

    def has_user_exception(self) -> bool:
        return self.user_exc is not None

    def __enter__(self) -> "ExceptionFilter":
        return self

    def __exit__(self, exc_type, exc_value, tb) -> bool:
        with NoTracing():
            if isinstance(exc_value, (PostconditionFailed, IgnoreAttempt)):
                if isinstance(exc_value, PostconditionFailed):
                    # Postcondition : although this indicates a problem, it's with a
                    # subroutine; not this function.
                    # Usualy we want to ignore this because it will be surfaced more locally
                    # in the subroutine.
                    debug(
                        f"Ignoring based on internal failed post condition: {exc_value}"
                    )
                self.ignore = True
                self.analysis = CallAnalysis()
                return True
            if isinstance(exc_value, self.expected_exceptions):
                debug("Hit expected exception:", name_of_type(type(exc_value)))
                self.ignore = True
                self.analysis = CallAnalysis(VerificationStatus.CONFIRMED)
                return True
            if suspected_proxy_intolerance_exception(exc_value):
                # Ideally we'd attempt literal strings after encountering this.
                # See https://github.com/pschanely/CrossHair/issues/8
                debug("Proxy intolerace:", exc_value, "at", format_exc())
                raise CrosshairUnsupported("Detected proxy intolerance")
            if isinstance(exc_value, RESOURCE_EXHAUSTION_EXCEPTIONS):
                space = optional_context_statespace()
                if space is not None:
                    space.mark_approximate()
            if isinstance(exc_value, SideEffectDetected):
                exc_value.args = deep_realize(exc_value.args)
                return False
            if isinstance(exc_value, (Exception, PreconditionFailed)):
                if smt.is_solver_error(exc_value) or isinstance(
                    exc_value,
                    NotDeterministic,  # cannot continue to use the solver, re-raise
                ):
                    return False
                # Most other issues are assumed to be user-facing exceptions:
                lower_frames = extract_tb(sys.exc_info()[2])
                higher_frames = extract_stack()[:-2]
                self.user_exc = (exc_value, StackSummary(higher_frames + lower_frames))
                self.analysis = CallAnalysis(VerificationStatus.REFUTED)
                return True  # suppress user-level exception
            return False  # re-raise resource and system issues


_T = TypeVar("_T")


def realize(value: Any) -> Any:
    with NoTracing():
        if hasattr(type(value), "__ch_realize__"):
            return value.__ch_realize__()  # type: ignore
        else:
            return value


def deep_realize(value: _T, memo: Optional[Dict] = None) -> _T:
    with NoTracing():
        return deepcopyext(value, CopyMode.REALIZE, {} if memo is None else memo)


def normalize_pytype(typ: Type) -> Type:
    """
    The type of the values that ``typ`` describes, with its outermost layer resolved.

    Extends ``dynamic_typing.denoted_type``: a type variable becomes its bound (or
    ``object``), and ``Any`` becomes ``object``.
    """
    typ = dynamic_typing.denoted_type(typ)
    if typing_inspect.is_typevar(typ):
        bound = typing_inspect.get_bound(typ)
        if bound is not None:
            return normalize_pytype(bound)
        if typing_inspect.get_constraints(typ):
            raise CrosshairUnsupported(f"constrained type variable {typ}")
        return object
    if typ is Any:
        return object
    return typ


@assert_tracing(False)
@assert_no_forks
def smt_for_python_eq(value: Any, other_value: Any) -> Optional[smt.ExprRef]:
    """
    If `value == other_value` can be reduced to an SMT expression, return it.
    Otherwise, return None.
    The expression follows Python's `==`, so it may hold for values that differ
    observably (`-0.0` and `0.0`, `1` and `1.0`).
    Either value may be symbolic.
    This method must not directly or indirectly cause a path fork.
    """
    debug(
        f"Finding equality expression (type:{name_of_type(type(value))} vs type:{name_of_type(type(other_value))})"
    )
    if hasattr(value, "_smt_for_python_eq"):
        return value._smt_for_python_eq(other_value)
    elif hasattr(other_value, "_smt_for_python_eq"):
        return other_value._smt_for_python_eq(value)
    return None


@assert_tracing(False)
@assert_no_forks
def smt_for_unification(sym: Any, concrete: Any) -> Optional[smt.ExprRef]:
    """
    Like `smt_for_python_eq(sym, concrete)`, except that, for a symbolic float
    that can represent them, the expression tells `-0.0` from `0.0` and matches
    NaN to NaN.
    """
    if hasattr(sym, "_smt_for_unification"):
        return sym._smt_for_unification(concrete)
    return smt_for_python_eq(sym, concrete)


_PIN_SEQUENCE_TYPES = (list, tuple)


@assert_tracing(True)
def pin_to(sym: object, concrete: object) -> None:
    """Constrain symbolic `sym` to equal deeply-concrete `concrete`.

    Unlike `smt_for_unification` (which is fork-free), this is allowed to fork the
    state space: for containers it descends structurally and drives each element
    toward its concrete counterpart, so a value that could not be unified in one
    SMT expression is pinned in a single downward pass instead of by re-running the
    whole search until a matching path turns up. Raises `IgnoreAttempt` on any path
    that cannot match `concrete`.
    """
    _pin_unify(sym, concrete)
    # Backstop: repr-exactness catches distinctions that value-equality misses
    # (set ordering, -0.0 vs 0.0, 1 vs 1.0).  Realize the whole value once
    # (via NoTracing deep_realize) rather than letting the symbolic ``__repr__``
    # rebuild it piecemeal -- the latter realizes ints digit-by-digit and can trip
    # over transient container-consistency states.
    with NoTracing():
        realized = deep_realize(sym)
    if repr(concrete) != repr(realized):
        raise IgnoreAttempt("symbolic value not repr-equal to concrete value")


def _pin_unify(sym: object, concrete: object) -> None:
    """Constrain `sym` to equal `concrete`, forking as needed."""
    concrete_type = type(concrete)
    with NoTracing():
        eq = smt_for_unification(sym, concrete)
    if eq is not None:
        context_statespace().add(eq)
    elif concrete_type is dict:
        if len(sym) != len(concrete):  # type: ignore
            raise IgnoreAttempt("dict length mismatch")
        for key, value in concrete.items():  # type: ignore
            got = sym.get(key, _MISSING)  # type: ignore
            if got is _MISSING:
                raise IgnoreAttempt("dict key mismatch")
            _pin_unify(got, value)
    elif concrete_type in _PIN_SEQUENCE_TYPES:
        if len(sym) != len(concrete):  # type: ignore
            raise IgnoreAttempt("sequence length mismatch")
        for index, value in enumerate(concrete):  # type: ignore
            _pin_unify(sym[index], value)  # type: ignore
    else:
        # Generic fallback: a single whole-value comparison, no structural descent.
        if isinstance(concrete, Collection):
            len_eq = len(concrete) == len(sym)  # type: ignore
            if hasattr(len_eq, "var"):  # symbolic length -> add as a solver hint
                context_statespace().add(len_eq.var)
        if concrete != sym:
            raise IgnoreAttempt("symbolic value != concrete value")
    if concrete_type is dict:
        _pin_iteration_order(sym, concrete)  # type: ignore


def _pin_iteration_order(sym: Iterable, concrete: Iterable) -> None:
    """Constrain `sym` to iterate in the order of `concrete`, forking as needed."""
    for sym_item, item in zip(sym, concrete):
        matches = sym_item == item
        with NoTracing():
            if not prefer_true(matches):
                raise IgnoreAttempt("iteration order mismatch")


def class_with_realized_methods(cls: _T) -> _T:
    overrides = {
        method_name: with_realized_args(method)
        for method_name, method in inspect.getmembers(cls)
        if callable(method) and not method_name.startswith("_")
    }
    return type(cls.__name__, (cls,), overrides)  # type: ignore


def with_realized_args(fn: Callable, deep=False) -> Callable:
    realize_fn = deep_realize if deep else realize

    def realizer(*a, **kw):
        with NoTracing():
            a = [realize_fn(arg) for arg in a]
            kw = {k: realize_fn(v) for (k, v) in kw.items()}
        # You might think we don't need tracing here, but some operations can invoke user-defined behavior:
        return fn(*a, **kw)

    functools.update_wrapper(realizer, fn)
    return realizer


def with_checked_self(pytype, method_name):
    # This is used to patch methods on native python types to handle
    # the (unlikely) possibility of them getting called on a symbolic
    # directly (e.g. `map(dict.pop, ...)`)
    #
    # Generally, we apply this patch when the method takes no arguments
    # and has a meaningful return value.
    native_method = getattr(pytype, method_name)

    def with_checked_self(self, *a, **kw):
        with NoTracing():
            if hasattr(self, "__ch_pytype__"):
                if python_type(self) is pytype:
                    bound_method = getattr(self, method_name)
                    with ResumedTracing():
                        return bound_method(*a, **kw)
        return native_method(self, *a, **kw)

    functools.update_wrapper(with_checked_self, native_method)
    return with_checked_self


def _argument_is_symbolic(value: object) -> bool:
    if isinstance(value, CrossHairValue):
        return True
    if isinstance(value, tuple):
        return any(isinstance(item, CrossHairValue) for item in value)
    return False


def with_symbolic_self(symbolic_cls: Type, fn: Callable):
    def call_with_symbolic_self(self, *args, **kwargs):
        with NoTracing():
            symbolic_self = None
            if isinstance(self, symbolic_cls):
                # Handles (unlikely!) cases like str.isspace(<symbolic string>)
                symbolic_self = self
            elif any(_argument_is_symbolic(arg) for arg in args) or (
                kwargs and any(_argument_is_symbolic(arg) for arg in kwargs.values())
            ):
                symbolic_self = symbolic_cls._ch_create_from_literal(self)
            if symbolic_self is None:
                args = map(realize, args)
                kwargs = {k: realize(v) for (k, v) in kwargs.items()}
                target_fn, receiver = fn, self
            else:
                target_fn, receiver = getattr(symbolic_cls, fn.__name__), symbolic_self
        return target_fn(receiver, *args, **kwargs)

    functools.update_wrapper(call_with_symbolic_self, fn)
    return call_with_symbolic_self


def with_uniform_probabilities(
    collection: Collection[_T],
) -> List[Tuple[_T, float]]:
    count = len(collection)
    return [(item, 1.0 / (count - idx)) for (idx, item) in enumerate(collection)]


def iter_types(from_type: Type, include_abstract: bool) -> List[Tuple[Type, float]]:
    types = []
    queue = deque([from_type])
    subclassmap = get_subclass_map()
    while queue:
        cur = queue.popleft()
        queue.extend(subclassmap[cur])
        if include_abstract or not isabstract(cur):
            types.append(cur)
    ret = with_uniform_probabilities(types)
    if ret and ret[0][0] is from_type:
        # Bias a little extra for the base type;
        # e.g. pick `int` more readily than the subclasses of int:
        first_probability = ret[0][1]
        ret[0] = (from_type, (first_probability + 3.0) / 4.0)
    return ret


def choose_type(space: StateSpace, from_type: Type, varname: str) -> Optional[Type]:
    pairs = iter_types(from_type, include_abstract=False)
    if not pairs:
        return None
    for typ, probability_true in pairs:
        # true_probability=1.0 does not guarantee selection
        # (in particular, when the true path is exhausted)
        if probability_true == 1.0:
            return typ
        if space.smt_fork(
            desc=f"{varname}_is_{smtlib_typename(typ)}",
            probability_true=probability_true,
        ):
            return typ
    raise CrossHairInternal


def get_constructor_signature(cls: Type) -> Optional[inspect.Signature]:
    # pydantic sets __signature__ on the class, so we look for that as well as on
    # __init__ (see https://github.com/samuelcolvin/pydantic/pull/1034)
    if hasattr(cls, "__signature__"):
        sig = resolve_signature(cls)
        if isinstance(sig, inspect.Signature):
            return sig

    applicable_sigs: List[Signature] = []
    new_fn = cls.__new__
    if new_fn is not object.__new__:
        sig = resolve_signature(new_fn)
        if not isinstance(sig, str):
            applicable_sigs.append(sig)
    init_fn = cls.__init__
    if init_fn is not object.__init__:
        sig = resolve_signature(init_fn)
        if not isinstance(sig, str):
            sig = sig.replace(
                return_annotation=object
            )  # make return types compatible (& use __new__'s return)
            applicable_sigs.append(sig)
    # strip first argument ("self" or "cls")
    applicable_sigs = [
        sig.replace(
            parameters=list(bind_receiver(sig, cls, cls).parameters.values())[1:]
        )
        for sig in applicable_sigs
    ]
    if len(applicable_sigs) == 0:
        return inspect.Signature([])
    if len(applicable_sigs) == 2:
        return dynamic_typing.intersect_signatures(*applicable_sigs)
    return applicable_sigs[0]


def proxy_for_class(typ: Type[_T], varname: str) -> _T:
    cls = origin_of(typ)
    if not (isinstance(cls, type) or inspect.isroutine(cls)):
        raise CrosshairUnsupported(f"no symbolic support for {typ!r}")
    data_members = dynamic_typing.type_hints_of_class(cls)

    if typing_extensions.is_typeddict(cls):
        # Handling for TypedDict
        optional_keys = cls.__optional_keys__
        keys = (
            k
            for k in data_members.keys()
            if k not in optional_keys or context_statespace().smt_fork()
        )
        # A TypedDict instance *is* a dict at runtime, so this does satisfy the
        # declared return type; mypy just cannot connect the two through _T.
        return cast(
            _T, {k: proxy_for_type(data_members[k], varname + "." + k) for k in keys}
        )

    constructor_sig = get_constructor_signature(cls)
    if constructor_sig is None:
        raise CrosshairUnsupported(
            f"unable to create concrete instance of {typ} due to bad constructor"
        )
    bindings = dynamic_typing.get_bindings_from_type_arguments(typ)
    if bindings:
        new_params = []
        for p in constructor_sig.parameters.values():
            if p.annotation != inspect.Parameter.empty:
                resolved = dynamic_typing.realize(p.annotation, bindings)
                p = p.replace(annotation=resolved)
            new_params.append(p)
        constructor_sig = constructor_sig.replace(parameters=new_params)
    args = gen_args(constructor_sig)
    typename = name_of_type(typ)
    try:
        with ResumedTracing():
            obj = WithEnforcement(cls)(*args.args, **args.kwargs)
    except (PreconditionFailed, PostconditionFailed):
        # preconditions can be invalidated when the __init__ method has preconditions.
        # postconditions can be invalidated when the class has invariants.
        raise IgnoreAttempt
    except Exception as e:
        debug("Root-cause type construction traceback:", ch_stack(currently_handling=e))
        raise CrosshairUnsupported(
            f"error constructing {typename} instance: {name_of_type(type(e))}: {e}",
        ) from e

    debug("Proxy as a concrete instance of", typename)
    reprer = context_statespace().extra(LazyCreationRepr)

    def regenerate_construction_string(_):
        with NoTracing():
            realized_args = reprer.deep_realize(args)

        return f"{repr(typ)}({format_boundargs(realized_args)})"

    reprer.reprs[obj] = regenerate_construction_string
    return obj


def register_patch(entity: Callable, patch_value: Callable):
    """
    Intercept a call to `entity` when tracing is enabled; `patch_value` will be called
    instead.
    `patch_value` will be called with tracing enabled.
    The patch is skipped if `entity` has a registered contract.
    """
    with _PATCH_LOCK:
        if entity in _PATCH_REGISTRATIONS:
            raise CrossHairInternal(f"Doubly registered patch: {entity}")
        _PATCH_REGISTRATIONS[entity] = patch_value
        if _PATCHED_DEPTH > 0 and get_contract(entity) is None:
            COMPOSITE_TRACER.patching_module.add({entity: patch_value})
            _ACTIVE_PATCHES[entity] = patch_value


def _reset_all_registrations():
    with _PATCH_LOCK:
        if _PATCHED_DEPTH > 0:
            COMPOSITE_TRACER.patching_module.pop(_ACTIVE_PATCHES)
            _ACTIVE_PATCHES.clear()
        _SIMPLE_PROXIES.clear()
        _PATCH_REGISTRATIONS.clear()
        _OPCODE_PATCHES.clear()
        clear_contract_registrations()
        clear_lazy_registrations()


def register_opcode_patch(module: TracingModule) -> None:
    if type(module) in map(type, _OPCODE_PATCHES):
        raise CrossHairInternal(
            f"Doubly registered opcode patch module type: {type(module)}"
        )
    check_opcode_support(module.opcodes_wanted)

    _OPCODE_PATCHES.append(module)


class SymbolicFactory:
    """
    A callable object that creates symbolic values.

    .. automethod:: __call__
    """

    def __init__(
        self,
        space: StateSpace,
        pytype: object,
        varname: str,
        allow_premature_realization: bool = True,
    ):
        self.space = space
        self.pytype: Any = pytype
        self.varname = varname
        self.allow_premature_realization = allow_premature_realization

    def get_suffixed_varname(self, suffix: str):
        return self.varname + suffix + self.space.uniq()

    @overload
    def __call__(
        self, typ: Callable[..., _T], suffix: str = "", allow_subtypes: bool = True
    ) -> _T: ...

    @overload
    def __call__(
        self, typ: Any, suffix: str = "", allow_subtypes: bool = True
    ) -> Any: ...

    def __call__(self, typ, suffix: str = "", allow_subtypes: bool = True):
        """
        Create a new symbolic value.

        :param typ: The corresponding Python type for the returned symbolic.
        :type typ: type
        :param suffix: A descriptive suffix used to name variable(s) in the solver.
        :type suffix: str
        :param allow_subtypes: Whether it's ok to return a subtype of given type.
        :type allow_subtypes: bool
        :returns: A new symbolic value.
        """
        return proxy_for_type(
            typ,
            self.get_suffixed_varname(suffix),
            allow_subtypes=allow_subtypes,
        )


_SIMPLE_PROXIES: MutableMapping[type, Callable] = {}

SymbolicCreationCallback = Union[
    # Sadly Callable[] doesn't support variable arguments. Just enumerate:
    Callable[[SymbolicFactory], object],
    Callable[[SymbolicFactory, Type], object],
    Callable[[SymbolicFactory, Type, Type], object],
    Callable[[SymbolicFactory, Type, Type, Type], object],
    Callable[[SymbolicFactory, Type, Type, Type, Type], object],
]


def register_type(typ: Type, creator: SymbolicCreationCallback) -> None:
    """
    Register a custom creation function to create symbolic values for a type.

    :param typ: The Python type (or typing annotation) to handle.
    :param creator: A function that takes a :class:`SymbolicFactory` instance and
      returns a symbolic value. When creating a parameterized type (e.g. List[int]),
      type parameters will be given to `creator` as additional arguments following the
      factory.
      `creator` will be called with tracing disabled. (unlike register_patch)
      Note that this is only used when CrossHair generates values; to intercept when
      user code creates the same type, you must ALSO register_patch the type.
    """
    assert typ is origin_of(typ), (
        f'Only origin types may be registered, not "{typ}": try "{origin_of(typ)}" instead.'
    )
    if typ in _SIMPLE_PROXIES:
        raise CrossHairInternal(f'Duplicate type "{typ}" registered')
    _SIMPLE_PROXIES[typ] = creator


@dataclass
class LazyCreationRepr:
    def __init__(self, *a) -> None:
        self.reprs = IdKeyedDict()
        self.repr_references: Set[ReferencedIdentifier] = set()

    def deep_realize(self, symbolic_val: object) -> Any:
        assert not is_tracing()
        reprs = self.reprs
        arg_memo: dict = {}
        realized_val = deepcopyext(symbolic_val, CopyMode.REALIZE, arg_memo)
        for orig_id, new_obj in arg_memo.items():
            old_repr = reprs.inner.get(orig_id, None)
            if old_repr:
                reprs.inner[id(new_obj)] = old_repr
        return realized_val

    def eval_friendly_format(
        self, obj: _T, result_formatter: Callable[[_T], str]
    ) -> str:
        assert is_tracing()
        with NoTracing():
            obj = self.deep_realize(obj)
        with EvalFriendlyReprContext(self.reprs) as ctx:
            args_string = result_formatter(obj)
        self.repr_references |= ctx.repr_references
        return ctx.cleanup(args_string)


@overload
def proxy_for_type(
    typ: Callable[..., _T],
    varname: str,
    allow_subtypes: bool = False,
    allow_premature_realization: bool = True,
) -> _T: ...


@overload
def proxy_for_type(
    typ: Any,
    varname: str,
    allow_subtypes: bool = False,
    allow_premature_realization: bool = True,
) -> Any: ...


def proxy_for_type(
    typ: Any,
    varname: str,
    allow_subtypes: bool = False,
    allow_premature_realization: bool = True,
) -> Any:
    """
    Create a symbolic value of type ``typ``.

    When ``allow_premature_realization`` is False, the value is not realized
    during creation, unless the symbolic alternative has been fully explored.
    """
    with NoTracing():
        space = context_statespace()
        typ = normalize_pytype(typ)
        origin = origin_of(typ)
        type_args = type_args_of(typ)

        # special cases
        if isinstance(typ, type) and issubclass(typ, enum.Enum):
            enum_values = list(typ)  # type: ignore
            if not enum_values:
                raise IgnoreAttempt("No values for enum")
            return proxy_for_one_of(enum_values, varname)
        if not _SIMPLE_PROXIES:
            from crosshair.core_and_libs import _make_registrations

            _make_registrations()
        proxy_factory = _SIMPLE_PROXIES.get(origin)
        if proxy_factory:
            recursive_proxy_factory = SymbolicFactory(
                space, typ, varname, allow_premature_realization
            )
            return proxy_factory(recursive_proxy_factory, *type_args)
        if allow_subtypes and typ is not object:
            chosen = choose_type(space, typ, varname)
            if chosen is None:
                raise IgnoreAttempt(f"no concrete subtype of {typ!r}")
            typ = chosen
        return proxy_for_class(typ, varname)


@assert_tracing(False)
def proxy_for_one_of(values: Sequence[object], varname: str) -> object:
    """
    Choose one of the given concrete values.

    Values of a type with an atomic symbolic representation (int, bool, float)
    yield one symbolic value; other values (str, enum members, ...) are chosen
    by forking.
    """
    if len(values) == 1:
        return values[0]
    space = context_statespace()
    index = proxy_for_type(int, varname + "_index")
    with ResumedTracing():
        space.add(index >= 0)
        space.add(index < len(values))
        return list(values)[index]


_ARG_GENERATION_RENAMES: Dict[str, Callable] = {}


def type_to_generate_for(param: inspect.Parameter) -> object:
    """The type of the value that binds to ``param`` in a call."""
    annotation = (
        Any if param.annotation is inspect.Parameter.empty else param.annotation
    )
    if param.kind == inspect.Parameter.VAR_POSITIONAL:
        unpacked = dynamic_typing.unpacked_type(annotation)
        return List[annotation] if unpacked is None else unpacked  # type: ignore
    if param.kind == inspect.Parameter.VAR_KEYWORD:
        unpacked = dynamic_typing.unpacked_type(annotation)
        return Dict[str, annotation] if unpacked is None else unpacked  # type: ignore
    return annotation


def gen_args(sig: inspect.Signature) -> inspect.BoundArguments:
    if is_tracing():
        raise CrossHairInternal
    args = sig.bind_partial()
    space = context_statespace()
    for param in sig.parameters.values():
        smt_name = param.name + space.uniq()

        # For each argument, we call a special version of `proxy_for_type` that
        # includes the argument name in the function name.
        # This is nice while debugging stack traces, but also helps (e.g.)
        # `CoveragePathingOracle` distinguish the decisions for each argument.
        proxy_maker = _ARG_GENERATION_RENAMES.get(param.name)
        if not proxy_maker:
            proxy_maker = renamed_function(proxy_for_type, "proxy_arg_" + param.name)  # type: ignore
            _ARG_GENERATION_RENAMES[param.name] = proxy_maker

        # Object parameters can be any valid subtype iff they are not the
        # class under test ("self").
        allow_subtypes = param.name != "self"
        typ = type_to_generate_for(param)
        value: object
        try:
            value = proxy_maker(typ, smt_name, allow_subtypes)
        except (CrosshairUnsupported, IgnoreAttempt) as exc:
            raise type(exc)(f'cannot create "{param.name}": {exc}') from exc
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            # Using ** on a dict requires concrete string keys:
            value = {k.__str__(): v for (k, v) in cast(dict, value).items()}
        if in_debug():
            debug(
                "created proxy for",
                param.name,
                "as type:",
                name_of_type(type(value)),
                hex(id(value)),
            )
        args.arguments[param.name] = value
    return args


def message_sort_key(m: AnalysisMessage) -> tuple:
    return (m.state, UNABLE_TO_REPR_TEXT not in m.message, -len(m.message))


class MessageCollector:
    def __init__(self):
        self.by_pos = {}

    def extend(self, messages: Iterable[AnalysisMessage]) -> None:
        for message in messages:
            self.append(message)

    def append(self, message: AnalysisMessage) -> None:
        key = (message.filename, message.line, message.column)
        if key in self.by_pos:
            self.by_pos[key] = max(self.by_pos[key], message, key=message_sort_key)
        else:
            self.by_pos[key] = message

    def get(self) -> List[AnalysisMessage]:
        return [m for (k, m) in sorted(self.by_pos.items())]


@dataclass(frozen=True)
class CheckTarget:
    """A function or class that `check` considers for analysis."""

    name: str
    filename: str
    line: int


def _class_target(cls: type) -> CheckTarget:
    filename, line, _ = sourcelines(cls)
    return CheckTarget(f"{cls.__module__}.{cls.__qualname__}", filename, line)


def function_target(ctxfn: FunctionInfo) -> CheckTarget:
    context = ctxfn.context
    if isinstance(context, type):
        name = f"{_class_target(context).name}.{ctxfn.name}"
    elif isinstance(context, types.ModuleType):
        name = f"{context.__name__}.{ctxfn.name}"
    else:
        fn = ctxfn.descriptor
        name = f"{fn.__module__}.{fn.__qualname__}"  # type: ignore
    pair = ctxfn.get_callable()
    filename, line, _ = sourcelines(pair[0] if pair else ctxfn.descriptor)
    return CheckTarget(name, filename, line)


class Checkable:
    def target(self) -> CheckTarget:
        raise NotImplementedError

    def skip_reason(self) -> Optional[str]:
        """Why analysis is skipped, or None when it is not."""
        return None

    def analyze(self) -> Iterable[AnalysisMessage]:
        raise NotImplementedError


@dataclass
class SkippedCheckable(Checkable):
    skipped: CheckTarget
    reason: str

    def target(self) -> CheckTarget:
        return self.skipped

    def skip_reason(self) -> Optional[str]:
        return self.reason

    def analyze(self) -> Iterable[AnalysisMessage]:
        return []


@dataclass
class ConditionCheckable(Checkable):
    ctxfn: FunctionInfo
    options: AnalysisOptions
    conditions: Conditions

    def target(self) -> CheckTarget:
        return function_target(self.ctxfn)

    def analyze(self) -> Iterable[AnalysisMessage]:
        options = self.options
        conditions = self.conditions
        debug('Analyzing postcondition: "', conditions.post[0].expr_source, '"')
        debug(
            "assuming preconditions: ",
            ",".join([p.expr_source for p in conditions.pre]),
        )
        options.deadline = process_time() + options.per_condition_timeout

        with condition_parser(options.analysis_kind):
            analysis = analyze_calltree(options, conditions)

        (condition,) = conditions.post
        if analysis.verification_status is VerificationStatus.UNKNOWN:
            message = "Not confirmed."
            analysis.messages = [
                AnalysisMessage(
                    MessageType.CANNOT_CONFIRM,
                    message,
                    condition.filename,
                    condition.line,
                    0,
                    "",
                )
            ]
        elif analysis.verification_status is VerificationStatus.CONFIRMED:
            message = "Confirmed over all paths."
            analysis.messages = [
                AnalysisMessage(
                    MessageType.CONFIRMED,
                    message,
                    condition.filename,
                    condition.line,
                    0,
                    "",
                )
            ]

        return analysis.messages


class ClampedCheckable(Checkable):
    """
    Clamp messages for a class method to appear on the class itself.

    So, even if the method is defined on a superclass, or defined dynamically (via
    decorator etc), we report it on the class definition instead.
    """

    def __init__(self, checkable: Checkable, cls: type):
        self.checkable = checkable
        filename, start_line, _ = sourcelines(cls)
        self.cls_file = filename
        self.cls_start_line = start_line

    def __repr__(self) -> str:
        return f"ClampedCheckable({self.checkable})"

    def target(self) -> CheckTarget:
        return self.checkable.target()

    def skip_reason(self) -> Optional[str]:
        return self.checkable.skip_reason()

    def analyze(self) -> Iterable[AnalysisMessage]:
        cls_file = self.cls_file
        ret = []
        for message in self.checkable.analyze():
            if not samefile(message.filename, cls_file):
                ret.append(
                    replace(message, filename=cls_file, line=self.cls_start_line)
                )
            else:
                ret.append(message)
        return ret


@dataclass
class SyntaxErrorCheckable(Checkable):
    ctxfn: FunctionInfo
    messages: List[AnalysisMessage]

    def target(self) -> CheckTarget:
        return function_target(self.ctxfn)

    def skip_reason(self) -> Optional[str]:
        return "conditions have syntax errors"

    def analyze(self) -> Iterable[AnalysisMessage]:
        return self.messages


def run_checkables(checkables: Iterable[Checkable]) -> List[AnalysisMessage]:
    collector = MessageCollector()
    for checkable in checkables:
        collector.extend(checkable.analyze())
    return collector.get()


def analyze_any(
    entity: Union[types.ModuleType, type, FunctionInfo], options: AnalysisOptionSet
) -> Iterable[Checkable]:
    if inspect.isclass(entity):
        yield from analyze_class(cast(Type, entity), options)
    elif isinstance(entity, FunctionInfo):
        yield from analyze_function(entity, options)
    elif inspect.ismodule(entity):
        yield from analyze_module(cast(types.ModuleType, entity), options)
    else:
        raise CrossHairInternal("Entity type not analyzable: " + str(type(entity)))


def analyze_module(
    module: types.ModuleType, options: AnalysisOptionSet
) -> Iterable[Checkable]:
    """Analyze the classes and functions defined in a module."""
    for name, member in get_top_level_classes_and_functions(module):
        if isinstance(member, type):
            yield from analyze_class(member, options)
        else:
            yield from analyze_function(member, options)


def analyze_class(
    cls: type, options: AnalysisOptionSet = AnalysisOptionSet()
) -> Iterable[Checkable]:
    debug("Analyzing class ", cls.__name__)
    class_is_abstract = isabstract(cls)
    analysis_kinds = DEFAULT_OPTIONS.overlay(options).analysis_kind
    with condition_parser(analysis_kinds) as parser:
        class_conditions = parser.get_class_conditions(cls)
    if not class_conditions.methods:
        yield SkippedCheckable(_class_target(cls), "no methods with conditions")
    for method_name in class_conditions.methods:
        # Note the use of getattr_static to check superclass contracts on
        # functions that the subclass doesn't define.
        descriptor = inspect.getattr_static(cls, method_name)
        ctxfn = FunctionInfo(cls, method_name, descriptor)
        if getattr(descriptor, "__isabstractmethod__", False):
            yield SkippedCheckable(function_target(ctxfn), "abstract method")
        elif class_is_abstract and not isinstance(
            descriptor, (staticmethod, classmethod)
        ):
            # An abstract class cannot be instantiated, so we can't construct a
            # `self` for its instance methods (or properties); those are
            # analyzed through concrete subclasses instead. Static and class
            # methods need no instance, so we still check them here.
            yield SkippedCheckable(
                function_target(ctxfn), "instance method of an abstract class"
            )
        else:
            for checkable in analyze_function(ctxfn, options=options):
                yield ClampedCheckable(checkable, cls)


def analyze_function(
    ctxfn: Union[FunctionInfo, types.FunctionType, Callable],
    options: AnalysisOptionSet = AnalysisOptionSet(),
) -> List[Checkable]:

    if not isinstance(ctxfn, FunctionInfo):
        ctxfn = FunctionInfo.from_fn(ctxfn)
    debug("Analyzing ", ctxfn.name)
    pair = ctxfn.get_callable()
    fn_options = collect_options(pair[0]) if pair else AnalysisOptionSet()
    full_options = DEFAULT_OPTIONS.overlay(fn_options).overlay(options)
    if not full_options.enabled:
        return [SkippedCheckable(function_target(ctxfn), "disabled by a directive")]

    with condition_parser(full_options.analysis_kind) as parser:
        if not isinstance(ctxfn.context, type):
            conditions = parser.get_fn_conditions(ctxfn)
        else:
            class_conditions = parser.get_class_conditions(ctxfn.context)
            conditions = class_conditions.methods.get(ctxfn.name)

    if conditions is None:
        signature_error = ctxfn.signature_error()
        reason = (
            "no conditions"
            if signature_error is None
            else f"cannot determine signature: {signature_error}"
        )
        return [SkippedCheckable(function_target(ctxfn), reason)]
    syntax_messages = list(conditions.syntax_messages())
    if syntax_messages:
        debug("Syntax error(s): ", *(m.message for m in syntax_messages))
        messages = [
            AnalysisMessage(
                MessageType.SYNTAX_ERR,
                syntax_message.message,
                syntax_message.filename,
                syntax_message.line_num,
                0,
                "",
            )
            for syntax_message in syntax_messages
        ]
        return [SyntaxErrorCheckable(ctxfn, messages)]
    if isinstance(ctxfn.context, type) and ctxfn.name == "__init__":
        # Don't check invariants on __init__.
        # (too often this just requires turning the invariant into a very
        # similar precondition)
        conditions = replace(
            conditions,
            post=[
                c
                for c in conditions.post
                if c.condition_type != ConditionExprType.INVARIANT
            ],
        )
    checkables: List[Checkable] = [
        ConditionCheckable(
            ctxfn, full_options, replace(conditions, post=[post_condition])
        )
        for post_condition in conditions.post
        if post_condition.evaluate is not None
    ]
    return checkables or [SkippedCheckable(function_target(ctxfn), "no postconditions")]


def fn_returning(values: list) -> Callable:
    itr = iter(values)

    def patched_call(*a, **kw):
        try:
            return next(itr)
        except StopIteration:
            raise NotDeterministic

    return patched_call


class patch_to_return:
    def __init__(self, return_values: Dict[Callable, list]):
        self.replacements = {
            fn: fn_returning(values) for (fn, values) in return_values.items()
        }
        self.patches = PatchingModule(self.replacements)
        self._originals: List[Tuple[Callable, Any, Any]] = []

    def __enter__(self):
        # A generated test runs with no CrossHair tracer, so the patch has to
        # replace the function itself. During analysis the tracer is already
        # active and intercepts the call, so the module is left alone.
        if not is_tracing():
            for fn, replacement in self.replacements.items():
                module = sys.modules.get(getattr(fn, "__module__", ""))
                name = getattr(fn, "__name__", None)
                if module is not None and name and getattr(module, name, None) is fn:
                    self._originals.append((fn, module, name))
                    setattr(module, name, replacement)
        COMPOSITE_TRACER.push_module(self.patches)
        return COMPOSITE_TRACER.__enter__()

    def __exit__(self, *a):
        ret = COMPOSITE_TRACER.__exit__(*a)
        COMPOSITE_TRACER.pop_config(self.patches)
        for fn, module, name in reversed(self._originals):
            setattr(module, name, fn)
        self._originals.clear()
        return ret


class FunctionInterps:
    _interpretations: Dict[Callable, List[object]]

    def __init__(self, *a):
        self._interpretations = defaultdict(list)

    def realized_returns(self) -> Dict[Callable, List[object]]:
        return {
            fn: [deep_realize(value) for value in values]
            for fn, values in self._interpretations.items()
        }

    def append_return(self, callable: Callable, retval: object) -> None:
        self._interpretations[callable].append(retval)

    def has_interpretations(self) -> bool:
        return bool(self._interpretations)

    def _patch_body(self) -> Optional[str]:
        if not self._interpretations:
            return None
        with NoTracing():
            return ",".join(
                f"{method_identifier(fn)}: {eval_friendly_repr(deep_realize(vals))}"
                for fn, vals in self._interpretations.items()
            )

    def patch_string(self) -> Optional[str]:
        # Check messages name the patch as it is exported from the package.
        body = self._patch_body()
        if body is None:
            return None
        return f"crosshair.patch_to_return({{{body}}})"

    def cover_patch_string(self) -> Optional[str]:
        # Generated tests import the name, so they call it without the prefix.
        body = self._patch_body()
        if body is None:
            return None
        return f"patch_to_return({{{body}}})"


class ShortCircuitingContext:
    def __init__(self):
        self.engaged = False

        # Note: this cache is not really for performance; it preserves
        # function identity so that contract enforcement can correctly detect
        # re-entrant contracts.
        self.interceptor_cache = {}

    def __enter__(self):
        assert not self.engaged
        self.engaged = True

    def __exit__(self, exc_type, exc_value, tb):
        assert self.engaged
        self.engaged = False
        return False

    def make_interceptor(self, original: Callable) -> Callable:
        interceptor = self.interceptor_cache.get(original)
        if interceptor:
            return interceptor

        # TODO: calling from_fn is wrong here
        subconditions = get_current_parser().get_fn_conditions(
            FunctionInfo.from_fn(original)
        )
        original_name = original.__name__
        if subconditions is None:
            self.interceptor_cache[original] = original
            return original
        sig = subconditions.sig

        def _crosshair_wrapper(*a: object, **kw: Dict[str, object]) -> object:
            space = optional_context_statespace()
            if (not self.engaged) or (not space):
                debug("Not short-circuiting", original_name, "(not engaged)")
                return original(*a, **kw)

            with NoTracing():
                assert subconditions is not None
                # Skip function body if it has the option `specs_complete`.
                short_circuit = collect_options(original).specs_complete
                # Also skip if the function was manually registered to be skipped.
                contract = get_contract(original)
                if contract and contract.skip_body:
                    short_circuit = True
                # TODO: In the future, sig should be a list of sigs and the parser
                # would directly return contract.sigs, so no need to fetch it here.
                sigs = [sig]
                if contract and contract.sigs:
                    sigs = contract.sigs
                best_sig = sigs[0]
                # The function is overloaded, find the best signature.
                if len(sigs) > 1:
                    new_sig = find_best_sig(sigs, *a, *kw)
                    if new_sig:
                        best_sig = new_sig
                    else:
                        # If no signature is valid, we cannot shortcircuit.
                        short_circuit = False
                        warn(
                            "No signature match with the given parameters for function",
                            original_name,
                        )
                bound = best_sig.bind(*a, **kw)
                return_type = consider_shortcircuit(
                    original,
                    best_sig,
                    bound,
                    subconditions,
                    allow_interpretation=not short_circuit,
                )
                if short_circuit:
                    assert return_type is not None
                    retval = proxy_for_type(return_type, "proxyreturn" + space.uniq())
                    space.extra(FunctionInterps).append_return(original, retval)
                    debug("short circuit: specs complete; skipping (as uninterpreted)")
                    return retval
            if return_type is not None:
                try:
                    self.engaged = False
                    debug(
                        "short circuit: Short circuiting over a call to ", original_name
                    )
                    return shortcircuit(original, best_sig, bound, return_type)
                finally:
                    self.engaged = True
            else:
                debug("short circuit: Not short circuiting", original_name)
                return original(*a, **kw)

        functools.update_wrapper(_crosshair_wrapper, original)
        self.interceptor_cache[original] = _crosshair_wrapper
        return _crosshair_wrapper


class registered_contract_patches:
    """
    Short-circuit calls that have a registered ``skip_body`` contract.

    The function under analysis does not have its own preconditions or
    postconditions checked. Return values are recorded on the active
    ``StateSpace``.
    """

    def __enter__(self) -> "registered_contract_patches":
        global _INCLUDE_REGISTERED_CONTRACTS
        if _PATCHED_DEPTH != 0:
            raise CrossHairInternal("registered contracts must be engaged first")
        _INCLUDE_REGISTERED_CONTRACTS = True
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        global _INCLUDE_REGISTERED_CONTRACTS
        _INCLUDE_REGISTERED_CONTRACTS = False
        return False


def _registered_contract_patches() -> Dict[Callable, Callable]:
    from crosshair.register_contract import REGISTERED_CONTRACTS

    return {
        fn: _skip_registered_body(fn)
        for fn, contract in REGISTERED_CONTRACTS.items()
        if contract.skip_body
    }


def _skip_registered_body(original: Callable) -> Callable:
    def patched(*a: object, **kw: object) -> object:
        space = optional_context_statespace()
        contract = get_contract(original)
        if space is None or contract is None or not contract.skip_body:
            return original(*a, **kw)
        sigs = contract.sigs
        if not sigs:
            resolved = resolve_signature(original)
            if not isinstance(resolved, Signature):
                return original(*a, **kw)
            sigs = [resolved]
        best_sig = sigs[0]
        if len(sigs) > 1:
            matched = find_best_sig(sigs, *a, **kw)
            if matched is None:
                return original(*a, **kw)
            best_sig = matched
        return_type = best_sig.return_annotation
        if return_type == Signature.empty:
            return_type = object
        elif return_type is None:
            return_type = type(None)
        retval = proxy_for_type(return_type, "proxyreturn" + space.uniq())
        space.extra(FunctionInterps).append_return(original, retval)
        return retval

    functools.update_wrapper(patched, original)
    return patched


@dataclass
class CallTreeAnalysis:
    messages: Sequence[AnalysisMessage]
    verification_status: VerificationStatus
    num_confirmed_paths: int = 0


class MessageGenerator:
    def __init__(self, fn: Callable):
        self.filename = ""
        self.start_lineno = 0
        if hasattr(fn, "__code__"):
            code_obj = fn.__code__
            self.filename = code_obj.co_filename
            self.start_lineno = code_obj.co_firstlineno
            _, _, lines = sourcelines(fn)
            self.end_lineno = self.start_lineno + len(lines)

    def make(
        self,
        message_type: MessageType,
        detail: str,
        suggested_filename: Optional[str],
        suggested_lineno: int,
        tb: str,
    ) -> AnalysisMessage:
        if (
            suggested_filename is not None
            and (os.path.abspath(suggested_filename) == os.path.abspath(self.filename))
            and (self.start_lineno <= suggested_lineno <= self.end_lineno)
        ):
            return AnalysisMessage(
                message_type, detail, suggested_filename, suggested_lineno, 0, tb
            )
        else:
            exprline = "<unknown>"
            if suggested_filename is not None:
                lines = linecache.getlines(suggested_filename)
                try:
                    exprline = lines[suggested_lineno - 1].strip()
                except IndexError:
                    pass
            detail = f'"{exprline}" yields {detail}'
            return AnalysisMessage(
                message_type, detail, self.filename, self.start_lineno, 0, tb
            )


def analyze_calltree(
    options: AnalysisOptions, conditions: Conditions
) -> CallTreeAnalysis:
    fn = conditions.fn
    debug("Begin analyze calltree ", fn.__name__)

    all_messages = MessageCollector()
    search_root = RootNode()
    failing_precondition: Optional[ConditionExpr] = (
        conditions.pre[0] if conditions.pre else None
    )
    failing_precondition_reason: str = ""
    num_confirmed_paths = 0

    short_circuit = ShortCircuitingContext()
    enforced_conditions = EnforcedConditions(
        interceptor=short_circuit.make_interceptor,
    )

    created_any_args = False
    arg_creation_failure: Optional[BaseException] = None

    def gen_call_args() -> BoundArguments:
        nonlocal created_any_args, arg_creation_failure
        with enforced_conditions.enabled_enforcement():
            try:
                args = gen_args(conditions.sig)
            except (CrosshairUnsupported, IgnoreAttempt) as exc:
                arg_creation_failure = exc
                raise
        created_any_args = True
        return args

    def report_nondeterminism(exc: NotDeterministic) -> PathOutcome[CallAnalysis]:
        # TODO: Improve nondeterminism helpfulness
        return report_exec_err(
            exc,
            "NotDeterministic: Found a different execution paths after making the same decisions",
        )

    def report_exec_err(exc: BaseException, detail: str) -> PathOutcome[CallAnalysis]:
        tb = extract_tb(exc.__traceback__)
        frame_filename, frame_lineno = frame_summary_for_fn(conditions.src_fn, tb)
        msg_gen = MessageGenerator(conditions.src_fn)
        return PathOutcome(
            VerificationStatus.REFUTED,
            breakout=True,
            candidate=CallAnalysis(
                VerificationStatus.REFUTED,
                [
                    msg_gen.make(
                        MessageType.EXEC_ERR,
                        detail,
                        frame_filename,
                        frame_lineno,
                        "".join(format_exception(type(exc), exc, exc.__traceback__)),
                    )
                ],
            ),
        )

    def clear_failing_precondition() -> None:
        nonlocal failing_precondition
        failing_precondition = None

    def run_path(space: StateSpace, args: BoundArguments) -> PathOutcome[CallAnalysis]:
        nonlocal failing_precondition, failing_precondition_reason
        nonlocal num_confirmed_paths
        # The real work happens here!:
        try:
            call_analysis = attempt_call(
                conditions,
                args,
                short_circuit,
                enforced_conditions,
                clear_failing_precondition,
            )
        except SideEffectDetected as exc:
            with ResumedTracing():
                space.detach_path()
            detail = f"SideEffectDetected: {exc} " + make_counterexample_message(
                conditions, args
            )
            return report_exec_err(exc, detail)
        cur_precondition = call_analysis.failing_precondition
        if failing_precondition is not None and cur_precondition is not None:
            if (
                cur_precondition.line == failing_precondition.line
                and call_analysis.failing_precondition_reason
            ):
                failing_precondition_reason = call_analysis.failing_precondition_reason
            elif cur_precondition.line > failing_precondition.line:
                failing_precondition = cur_precondition
                failing_precondition_reason = call_analysis.failing_precondition_reason
        status = call_analysis.verification_status
        if status == VerificationStatus.CONFIRMED:
            num_confirmed_paths += 1
        elif status == VerificationStatus.REFUTED:
            return PathOutcome(VerificationStatus.UNKNOWN, candidate=call_analysis)
        return PathOutcome(status)

    exploration = Exploration(
        options, search_root, gen_call_args, run_path, report_nondeterminism
    )
    top_analysis = next(iter(exploration), None)
    space_exhausted = exploration.exhausted
    if top_analysis is None:
        top_analysis = CallAnalysis(search_root.child.get_status())
    if top_analysis.messages:
        all_messages.extend(
            replace(
                m, test_fn=fn.__qualname__, condition_src=conditions.post[0].expr_source
            )
            for m in top_analysis.messages
        )
    if top_analysis.verification_status is None:
        top_analysis.verification_status = VerificationStatus.UNKNOWN
    if not created_any_args and arg_creation_failure is not None:
        msg_gen = MessageGenerator(conditions.src_fn)
        all_messages.append(
            AnalysisMessage(
                MessageType.PRE_UNSAT,
                f"Unable to create inputs ({arg_creation_failure}).",
                msg_gen.filename,
                msg_gen.start_lineno,
                0,
                "",
            )
        )
        top_analysis = CallAnalysis(VerificationStatus.REFUTED)
    elif failing_precondition:
        assert num_confirmed_paths == 0
        message = f"Unable to meet precondition"
        if failing_precondition_reason:
            message += f" (possibly because {failing_precondition_reason}?)"
        all_messages.extend(
            [
                AnalysisMessage(
                    MessageType.PRE_UNSAT,
                    message + ".",
                    failing_precondition.filename,
                    failing_precondition.line,
                    0,
                    "",
                )
            ]
        )
        top_analysis = CallAnalysis(VerificationStatus.REFUTED)

    assert top_analysis.verification_status is not None
    debug(
        ("Exhausted" if space_exhausted else "Aborted"),
        "calltree search with",
        top_analysis.verification_status.name,
        "and",
        len(all_messages.get()),
        "messages.",
        "Number of iterations: ",
        exploration.iterations,
    )
    return CallTreeAnalysis(
        messages=all_messages.get(),
        verification_status=top_analysis.verification_status,
        num_confirmed_paths=num_confirmed_paths,
    )


PathCompeltionCallback = Callable[
    [
        StateSpace,
        BoundArguments,
        BoundArguments,
        Any,
        Optional[BaseException],
        Optional[StackSummary],
    ],
    object,
]


@dataclass
class PathOutcome(Generic[_T]):
    """
    The result of exploring one path.

    `status` is bubbled into the search tree (None ignores the path);
    `breakout` requests that the exploration stop after this path. A `candidate`
    pauses the exploration and is yielded to the exploration's consumer.
    """

    status: Optional[VerificationStatus] = None
    breakout: bool = False
    candidate: Optional[_T] = None


class Exploration(Generic[_T]):
    """
    The shared per-path exploration loop, iterated for its candidates.

    Repeatedly builds a StateSpace, generates arguments with `gen_args`, and
    runs `run_path` on them, which returns the status to bubble into the
    search tree (and may request an early stop).
    Classifies the control-flow exceptions (`IgnoreAttempt`, `UnexploredPath`)
    uniformly, and gets the outcome of a nondeterministic path from
    `on_nondeterminism`. Stops on caller breakout, path exhaustion, the
    per-condition timeout, the iteration cap, or too many uninteresting
    iterations.

    When an approximate path produces a candidate, `run_path` runs again in a
    fresh StateSpace with the path's realized arguments, and that run's
    candidate (if any) replaces it.

    Iterating yields each candidate outside of any StateSpace and without
    symbolic patches; exploration resumes when the consumer asks for the next
    one, unless the candidate's path requested a breakout. `exhausted` and
    `iterations` describe the exploration so far.
    """

    def __init__(
        self,
        options: AnalysisOptions,
        search_root: RootNode,
        gen_args: Callable[[], BoundArguments],
        run_path: Callable[[StateSpace, BoundArguments], PathOutcome[_T]],
        on_nondeterminism: Callable[[NotDeterministic], PathOutcome[_T]],
    ):
        self.options = options
        self.search_root = search_root
        self.gen_args = gen_args
        self.run_path = run_path
        self.on_nondeterminism = on_nondeterminism
        self.exhausted = False
        self.iterations = 0

    def _attempt(self, run: Callable[[], PathOutcome[_T]]) -> PathOutcome[_T]:
        try:
            return run()
        except IgnoreAttempt:
            return PathOutcome()
        except UnexploredPath:
            return PathOutcome(VerificationStatus.UNKNOWN)
        except NotDeterministic as exc:
            return self.on_nondeterminism(exc)

    def _replay(self, args: BoundArguments) -> Optional[_T]:
        debug("Replaying an approximate path with concrete arguments")
        per_path_timeout = self.options.get_per_path_timeout()
        space = StateSpace(
            execution_deadline=process_time() + per_path_timeout,
            search_root=RootNode(),
        )
        with (
            condition_parser(self.options.analysis_kind),
            COMPOSITE_TRACER,
            NoTracing(),
            StateSpaceContext(space),
            DeadlineCheck(space.check_timeout),
        ):
            return self._attempt(lambda: self.run_path(space, args)).candidate

    def __iter__(self) -> Iterator[_T]:
        options = self.options
        search_root = self.search_root
        condition_start = process_time()
        max_uninteresting_iterations = options.get_max_uninteresting_iterations()
        broke_out = False
        while True:
            candidate: Optional[_T] = None
            with Patched():
                while self.iterations < options.max_iterations:
                    self.iterations += 1
                    debug("Iteration ", self.iterations)
                    itr_start = process_time()
                    if itr_start > condition_start + options.per_condition_timeout:
                        debug(
                            "Stopping due to --per_condition_timeout=",
                            options.per_condition_timeout,
                        )
                        break
                    options.incr("num_paths")
                    per_path_timeout = options.get_per_path_timeout()
                    space = StateSpace(
                        execution_deadline=itr_start + per_path_timeout,
                        search_root=search_root,
                    )
                    replay_args: Optional[BoundArguments] = None
                    with (
                        condition_parser(options.analysis_kind),
                        COMPOSITE_TRACER,
                        NoTracing(),
                        StateSpaceContext(space),
                        DeadlineCheck(space.check_timeout),
                    ):
                        args: Optional[BoundArguments] = None

                        def run() -> PathOutcome[_T]:
                            nonlocal args
                            args = self.gen_args()
                            return self.run_path(space, args)

                        outcome = self._attempt(run)
                        if outcome.candidate is not None and space.is_approximate:
                            replay_args = deep_realize(args)
                        debug("Verification status:", outcome.status)
                        _, self.exhausted = space.bubble_status(outcome.status)
                        debug("Path tree stats", search_root.stats())
                    if replay_args is not None:
                        outcome = replace(outcome, candidate=self._replay(replay_args))
                    if outcome.breakout or outcome.candidate is not None:
                        candidate = outcome.candidate
                        broke_out = outcome.breakout
                        break
                    if self.exhausted:
                        options.incr("exhaustion")
                        debug("Stopping due to path exhaustion")
                        break
                    if max_uninteresting_iterations != sys.maxsize:
                        iters_since_discovery = (
                            search_root.pathing_oracle.iters_since_discovery
                        )
                        debug("iters_since_discovery", iters_since_discovery)
                        if iters_since_discovery > max_uninteresting_iterations:
                            debug(
                                "Stopping due to --max_uninteresting_iterations=",
                                max_uninteresting_iterations,
                            )
                            break
            if candidate is None:
                return
            yield candidate
            if broke_out or self.exhausted:
                return
            debug("Resuming exploration after candidate")


def explore_paths(
    fn: Callable[[BoundArguments], Any],
    sig: Signature,
    options: AnalysisOptions,
    search_root: RootNode,
    on_path_complete: PathCompeltionCallback = (lambda *a: None),
    on_nondeterminism: Optional[Callable[[], None]] = None,
) -> Exploration:
    """
    Creates a path exploration for use cases beyond invariant checking.

    Iterating the exploration yields each candidate (anything but None) that
    `on_path_complete` returns.

    On a nondeterministic path, if `on_nondeterminism` is supplied it is called
    and exploration continues (the path is ignored); otherwise NotDeterministic
    propagates to the caller.

    A SideEffectDetected raised by a path propagates to the caller.
    """

    def run_path(space: StateSpace, pre_args: BoundArguments) -> PathOutcome:
        args = deepcopyext(pre_args, CopyMode.REGULAR, {})
        ret: object = None
        user_exc: Optional[BaseException] = None
        user_exc_stack: Optional[StackSummary] = None
        with ExceptionFilter() as efilter, ResumedTracing():
            ret = fn(args)
        if efilter.user_exc:
            user_exc, user_exc_stack = efilter.user_exc
        with ResumedTracing():
            candidate = on_path_complete(
                space, pre_args, args, ret, user_exc, user_exc_stack
            )
        return PathOutcome(VerificationStatus.CONFIRMED, candidate=candidate)

    def ignore_nondeterminism(exc: NotDeterministic) -> PathOutcome:
        if on_nondeterminism is None:
            raise exc
        debug(
            "Ignoring nondeterministic path:",
            "".join(format_exception(type(exc), exc, exc.__traceback__)),
        )
        on_nondeterminism()
        return PathOutcome()

    return Exploration(
        options, search_root, lambda: gen_args(sig), run_path, ignore_nondeterminism
    )


def make_counterexample_message(
    conditions: Conditions,
    args: BoundArguments,
    return_val: object = None,
    copy_note: str = "",
) -> str:
    reprer = context_statespace().extra(LazyCreationRepr)

    with NoTracing():
        args = reprer.deep_realize(args)

    return_val = deep_realize(return_val)

    with NoTracing():
        invocation, retstring = conditions.format_counterexample(
            args, return_val, reprer.reprs
        )

        patch_expr = context_statespace().extra(FunctionInterps).patch_string()
        if patch_expr:
            invocation += f" with {patch_expr}"
        if retstring == "None":
            message = f"when calling {invocation}"
        else:
            message = f"when calling {invocation} (which returns {retstring})"
        if copy_note:
            message += f" ({copy_note})"
        return message


class ArgumentSnapshot:
    """Best-effort deep copies of arguments."""

    def __init__(self, args: Mapping[str, object]):
        self.originals = args
        self._memo: Dict = {}
        self.copies: Dict[str, object] = {}
        self.uncopied_names: List[str] = []
        for name, value in args.items():
            num_failures = len(self.failures())
            cpy = deepcopyext(value, CopyMode.BEST_EFFORT, self._memo)
            self.copies[name] = cpy
            if cpy is value and len(self.failures()) > num_failures:
                self.uncopied_names.append(name)

    def failures(self) -> List[CopyFailure]:
        """
        Get the failures of the copies.

        Includes failures to copy parts of symbolic containers that the copies have
        created so far.
        """
        return copy_failures(self._memo)

    def _failed_subject(self) -> str:
        if self.uncopied_names:
            return ", ".join(f'"{name}"' for name in self.uncopied_names)
        typenames = list(dict.fromkeys(name_of_type(f.typ) for f in self.failures()))
        if len(typenames) == 1:
            return f"an object of type {typenames[0]}"
        return f"objects of type {', '.join(typenames)}"

    def describe_failures(self) -> str:
        details = "; ".join(dict.fromkeys(map(str, self.failures())))
        return f"{self._failed_subject()} could not be copied ({details})"

    def counterexample_note(self) -> str:
        if not self.failures():
            return ""
        if self.uncopied_names:
            subject = self._failed_subject()
        else:
            subject = "parts of the arguments"
        return f"could not copy {subject}; shown as after the call"


class _OldUnavailable(BaseException):
    pass


class _UnavailableOld:
    """Stands in for `__old__`; raises _OldUnavailable when read."""

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__" or not name.startswith("__"):
            raise _OldUnavailable
        return object.__getattribute__(self, name)


def _contract_error(
    msg_gen: MessageGenerator, post_condition: ConditionExpr, detail: str
) -> CallAnalysis:
    debug("Contract problem:", detail)
    message = msg_gen.make(
        MessageType.POST_ERR,
        detail,
        post_condition.filename,
        post_condition.line,
        "",
    )
    return CallAnalysis(VerificationStatus.REFUTED, [message])


@assert_tracing(False)
def _copy_compares_equal(value: object) -> bool:
    """Whether a deep copy of `value` (realized) compares equal to it."""
    realized = deep_realize(value)
    try:
        copied = deepcopyext(realized, CopyMode.REGULAR, {})
        with ResumedTracing():
            return bool(copied == realized)
    except Exception:
        return False


def attempt_call(
    conditions: Conditions,
    original_args: BoundArguments,
    short_circuit: ShortCircuitingContext,
    enforced_conditions: EnforcedConditions,
    on_preconditions_met: Callable[[], None],
) -> CallAnalysis:
    """
    Check the function's contract on the given arguments.

    Calls `on_preconditions_met` once the arguments satisfy every precondition,
    before running the function body.
    """
    assert not is_tracing()
    fn = conditions.fn
    space = context_statespace()
    msg_gen = MessageGenerator(conditions.src_fn)
    with enforced_conditions.enabled_enforcement():
        snapshot = ArgumentSnapshot(original_args.arguments)
    bound_args = BoundArguments(conditions.sig, snapshot.copies)  # type: ignore

    lcls: Mapping[str, object] = bound_args.arguments
    # In preconditions, __old__ exists but is just bound to the same args.
    # This lets people write class invariants using `__old__` to, for example,
    # demonstrate immutability.
    lcls = {"__old__": AttributeHolder(lcls), **lcls}
    for precondition in conditions.pre:
        if not precondition.evaluate:
            continue
        with ExceptionFilter() as efilter:
            with enforced_conditions.enabled_enforcement(), short_circuit:
                with ResumedTracing():
                    precondition_ok = precondition.evaluate(lcls)
                precondition_ok = realize(prefer_true(precondition_ok))
            if not precondition_ok:
                debug("Failed to meet precondition", precondition.expr_source)
                return CallAnalysis(failing_precondition=precondition)
        if efilter.ignore:
            debug("Ignored exception in precondition.", efilter.analysis)
            return efilter.analysis
        elif efilter.user_exc is not None:
            user_exc, tb = efilter.user_exc
            with ResumedTracing():
                user_exc = space.detach_path(user_exc)
            formatted_tb = tb.format()
            debug(
                "Exception attempting to meet precondition",
                precondition.expr_source,
                ":",
                user_exc,
                formatted_tb,
            )
            return CallAnalysis(
                failing_precondition=precondition,
                failing_precondition_reason=f'it raised "{repr(user_exc)} at {formatted_tb[-1]}"',
            )
    on_preconditions_met()

    expected_exceptions = conditions.raises
    with ExceptionFilter(expected_exceptions) as efilter:
        unenforced_fn = NoEnforce(fn)
        bargs, bkwargs = bound_args.args, bound_args.kwargs
        debug("Starting function body")
        with enforced_conditions.enabled_enforcement(), short_circuit, ResumedTracing():
            __return__ = unenforced_fn(*bargs, **bkwargs)
        old_args = (
            _UnavailableOld()
            if snapshot.failures()
            else AttributeHolder(original_args.arguments)
        )
        lcls = {
            **bound_args.arguments,
            "__return__": __return__,
            "_": __return__,
            "__old__": old_args,
            fn.__name__: fn,
        }

    if efilter.ignore:
        debug("Ignored exception in function.", efilter.analysis)
        return efilter.analysis
    elif efilter.user_exc is not None:
        e, tb = efilter.user_exc
        tb_desc = tb.format()
        frame_filename, frame_lineno = frame_summary_for_fn(conditions.src_fn, tb)
        with ResumedTracing():
            e = space.detach_path(e)
        detail = name_of_type(type(e)) + ": " + str(e)
        detail += " " + make_counterexample_message(
            conditions, original_args, copy_note=snapshot.counterexample_note()
        )
        debug("exception while evaluating function body:", detail)
        debug("exception traceback:", ch_stack(tb))
        return CallAnalysis(
            VerificationStatus.REFUTED,
            [
                msg_gen.make(
                    MessageType.EXEC_ERR,
                    detail,
                    frame_filename,
                    frame_lineno,
                    "".join(tb_desc),
                )
            ],
        )

    (post_condition,) = conditions.post
    assert post_condition.evaluate is not None
    if conditions.mutable_args is not None:
        checked_args = [
            name for name in bound_args.arguments if name not in conditions.mutable_args
        ]
        if checked_args and snapshot.failures():
            with ResumedTracing():
                space.detach_path()
            detail = (
                "Cannot check that arguments are unchanged: "
                f"{snapshot.describe_failures()}. "
                "Define __deepcopy__, or list every argument in post[...]."
            )
            return _contract_error(msg_gen, post_condition, detail)
        for argname in checked_args:
            old_val = original_args.arguments[argname]
            new_val = bound_args.arguments[argname]
            with ResumedTracing():
                try:
                    unchanged = old_val is new_val or bool(old_val == new_val)
                except Exception:
                    unchanged = False
            if unchanged:
                continue
            with ResumedTracing():
                space.detach_path()
            if _copy_compares_equal(old_val):
                detail = f'Argument "{argname}" changed ' + make_counterexample_message(
                    conditions, original_args, __return__
                )
            else:
                typename = name_of_type(type(deep_realize(old_val)))
                detail = (
                    f'Cannot check that argument "{argname}" is unchanged: '
                    "a copy of it does not compare equal to the original "
                    f"(does {typename} define __eq__?). "
                    f'Define __eq__, or list "{argname}" in post[...].'
                )
            return _contract_error(msg_gen, post_condition, detail)

    old_unavailable = False
    with ExceptionFilter(expected_exceptions) as efilter:
        # TODO: re-enable post-condition short circuiting. This will require refactoring how
        # enforced conditions and short curcuiting interact, so that post-conditions are
        # selectively run when, and only when, performing a short circuit.
        # with enforced_conditions.enabled_enforcement(), short_circuit:
        debug("Starting postcondition")
        with ResumedTracing():
            try:
                isok = bool(post_condition.evaluate(lcls))
            except _OldUnavailable:
                old_unavailable = True
    if old_unavailable:
        with ResumedTracing():
            space.detach_path()
        detail = (
            f"Cannot read __old__: {snapshot.describe_failures()}. "
            "Define __deepcopy__, or avoid __old__."
        )
        return _contract_error(msg_gen, post_condition, detail)
    if efilter.ignore:
        debug("Ignored exception in postcondition.", efilter.analysis)
        return efilter.analysis
    elif efilter.user_exc is not None:
        e, tb = efilter.user_exc
        with ResumedTracing():
            e = space.detach_path(e)
        detail = name_of_type(type(e)) + ": " + str(e)
        detail += " " + make_counterexample_message(
            conditions, original_args, __return__, snapshot.counterexample_note()
        )
        debug("exception while calling postcondition:", detail)
        debug("exception traceback:", ch_stack(tb))
        failures = [
            msg_gen.make(
                MessageType.POST_ERR,
                detail,
                post_condition.filename,
                post_condition.line,
                "".join(tb.format()),
            )
        ]
        return CallAnalysis(VerificationStatus.REFUTED, failures)
    if isok:
        debug("Postcondition confirmed.")
        return CallAnalysis(VerificationStatus.CONFIRMED)
    else:
        with ResumedTracing():
            space.detach_path()
        detail = "false " + make_counterexample_message(
            conditions, original_args, __return__, snapshot.counterexample_note()
        )
        debug(detail)
        failures = [
            msg_gen.make(
                MessageType.POST_FAIL,
                detail,
                post_condition.filename,
                post_condition.line,
                "",
            )
        ]
        return CallAnalysis(VerificationStatus.REFUTED, failures)


def _mutability_testing_hash(o: object) -> int:
    if hasattr(o, "__ch_is_deeply_immutable__"):
        if o.__ch_is_deeply_immutable__():  # type: ignore
            return 0
        else:
            raise TypeError
    if isinstance(o, ATOMIC_IMMUTABLE_TYPES):
        return 0
    typ = type(o)
    if not hasattr(typ, "__hash__"):  # TODO: test for __hash__ = None (list has this)
        raise TypeError
    # We err on the side of mutability if this object is using the default hash,
    # or if hashing would run Python code (which may also cache the result):
    if typ.__hash__ is object.__hash__ or isinstance(typ.__hash__, types.FunctionType):
        raise TypeError
    return typ.__hash__(o)


def is_deeply_immutable(o: object) -> bool:
    if not is_tracing():
        raise CrossHairInternal("is_deeply_immutable must be run with tracing enabled")
    orig_modules = COMPOSITE_TRACER.get_modules()
    hash_intercept_module = PatchingModule({hash: _mutability_testing_hash})
    for module in reversed(orig_modules):
        COMPOSITE_TRACER.pop_config(module)
    COMPOSITE_TRACER.push_module(hash_intercept_module)
    try:
        try:
            hash(o)
            return True
        except TypeError:
            return False
    finally:
        COMPOSITE_TRACER.pop_config(hash_intercept_module)
        for module in orig_modules:
            COMPOSITE_TRACER.push_module(module)


def find_best_sig(
    sigs: List[Signature],
    *args: object,
    **kwargs: Dict[str, object],
) -> Optional[Signature]:
    """Return the first signature which complies with the args."""
    for sig in sigs:
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        bindings: typing.ChainMap[object, type] = ChainMap()
        is_valid = True
        for param in sig.parameters.values():
            argval = bound.arguments[param.name]
            value_type = python_type(argval)
            if not dynamic_typing.unify(value_type, param.annotation, bindings):
                is_valid = False
                break
        if is_valid:
            return sig
    return None


def consider_shortcircuit(
    fn: Callable,
    sig: Signature,
    bound: BoundArguments,
    subconditions: Conditions,
    allow_interpretation: bool,
) -> Optional[type]:
    """
    Consider the feasibility of short-circuiting (skipping) a function with the given arguments.

    :return: The type of a symbolic value that could be returned by ``fn``.
    :return: None if a short-circuiting should not be attempted.
    """
    return_type = sig.return_annotation
    if return_type == Signature.empty:
        return_type = object
    elif return_type is None:
        return_type = type(None)

    mutable_args = subconditions.mutable_args
    if allow_interpretation:
        if mutable_args is None or len(mutable_args) > 0:
            # we don't deal with mutation inside the skipped function yet.
            debug("aborting shortcircuit: function has matuable args")
            return None

    # Deduce type vars if necessary
    if len(typing_inspect.get_parameters(return_type)) > 0 or typing_inspect.is_typevar(
        return_type
    ):
        typevar_bindings: typing.ChainMap[object, type] = ChainMap()
        bound.apply_defaults()
        for param in sig.parameters.values():
            argval = bound.arguments[param.name]
            # We don't need all args to be symbolic, but we don't currently
            # short circuit in that case as a heuristic.
            if allow_interpretation and not isinstance(argval, CrossHairValue):
                debug("aborting shortcircuit:", param.name, "is not symbolic")
                return None
            value_type = python_type(argval)
            if not dynamic_typing.unify(value_type, param.annotation, typevar_bindings):
                if allow_interpretation:
                    debug("aborting shortcircuit", param.name, "fails unification")
                    return None
                else:
                    raise CrosshairUnsupported
        return_type = dynamic_typing.realize(sig.return_annotation, typevar_bindings)

    if not allow_interpretation:
        return return_type

    space = context_statespace()
    short_stats, callinto_stats = space.stats_lookahead()
    if callinto_stats.unknown_pct < short_stats.unknown_pct:
        callinto_probability = 1.0
    else:
        callinto_probability = 0.7

    debug("short circuit: call-into probability", callinto_probability)
    do_short_circuit = space.fork_parallel(
        callinto_probability, desc=f"shortcircuit {fn.__name__}"
    )
    return return_type if do_short_circuit else None


def shortcircuit(
    fn: Callable, sig: Signature, bound: BoundArguments, return_type: Type
) -> object:
    space = context_statespace()
    debug("short circuit: Deduced return type was ", return_type)

    # Deep copy the arguments for reconciliation later.
    # (we know that this function won't mutate them, but not that others won't)
    argscopy = {}
    for name, val in bound.arguments.items():
        if is_deeply_immutable(val):
            argscopy[name] = val
        else:
            with NoTracing():
                argscopy[name] = deepcopyext(val, CopyMode.BEST_EFFORT, {})
    bound_copy = BoundArguments(sig, argscopy)  # type: ignore

    retval = None
    if return_type is not type(None):
        # note that the enforcement wrapper ensures postconditions for us, so
        # we can just return a free variable here.
        retval = proxy_for_type(return_type, "proxyreturn" + space.uniq())

    def reconciled() -> bool:
        return retval == fn(*bound_copy.args, **bound_copy.kwargs)

    space.defer_assumption("Reconcile short circuit", reconciled)

    return retval
