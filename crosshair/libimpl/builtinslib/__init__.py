import copy
import enum
import functools
import io
import operator as ops
import os
import re
import struct
import sys
import types
import typing
import warnings
from dataclasses import dataclass
from fractions import Fraction
from inspect import CO_OPTIMIZED
from math import inf, isfinite, isinf, isnan, nan, nextafter
from numbers import Integral, Number, Real
from sys import version_info
from types import (
    CodeType,
    FunctionType,
    MethodDescriptorType,
    WrapperDescriptorType,
)
from typing import (
    Any,
    BinaryIO,
    Callable,
    Dict,
    Final,
    Hashable,
    Iterable,
    List,
    MutableMapping,
    NamedTuple,
    NoReturn,
    Optional,
    Set,
    SupportsAbs,
    SupportsBytes,
    SupportsComplex,
    SupportsFloat,
    SupportsInt,
    SupportsRound,
    TextIO,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
    get_type_hints,
)

import typing_extensions
import typing_inspect  # type: ignore

from crosshair import smt
from crosshair.copyext import CopyMode, deepcopyext, memoize_copy
from crosshair.core import (
    HashProbing,
    SymbolicFactory,
    _argument_is_symbolic,
    deep_realize,
    normalize_pytype,
    proxy_for_one_of,
    proxy_for_type,
    python_type,
    realize,
    register_patch,
    register_type,
    smt_for_python_eq,
    with_checked_self,
    with_realized_args,
    with_uniform_probabilities,
)
from crosshair.statespace import (
    HeapRef,
    StateSpace,
    SymbolicHeap,
    VerificationStatus,
    context_statespace,
)
from crosshair.tracers import (
    COMPOSITE_TRACER,
    NoTracing,
    ResumedTracing,
    is_tracing,
    tracing_iter,
)
from crosshair.util import (
    MAX_REALIZED_INT_BITS,
    CrossHairInternal,
    CrosshairUnsupported,
    CrossHairValue,
    IdKeyedDict,
    IgnoreAttempt,
    assert_tracing,
    debug,
    fully_qualified_name,
    is_hashable,
    memo,
    name_of_type,
    smtlib_typename,
    type_arg_of,
)

if sys.version_info >= (3, 12):
    from collections.abc import Buffer
else:
    from collections.abc import ByteString as Buffer


_T = TypeVar("_T")
_VT = TypeVar("_VT")


class _Missing(enum.Enum):
    value = 0


_MISSING: Final[_Missing] = _Missing.value
NoneType = type(None)


def smt_and(a: bool, b: bool) -> bool:
    with NoTracing():
        if isinstance(a, SymbolicBool) and isinstance(b, SymbolicBool):
            return SymbolicBool(smt.and_(a.var, b.var))
    return a and b


def smt_or(a: bool, b: bool) -> bool:
    with NoTracing():
        if isinstance(a, SymbolicBool) and isinstance(b, SymbolicBool):
            return SymbolicBool(smt.or_(a.var, b.var))
    return a or b


def smt_xor(a: bool, b: bool) -> bool:
    with NoTracing():
        if isinstance(a, SymbolicBool) or isinstance(b, SymbolicBool):
            if isinstance(a, SymbolicBool) and isinstance(b, SymbolicBool):
                return SymbolicBool(smt.xor(a.var, b.var))
            elif isinstance(a, bool):
                return SymbolicBool(smt.not_(b.var)) if a else b
            elif isinstance(b, bool):
                return SymbolicBool(smt.not_(a.var)) if b else a
    return a ^ b


def smt_not(x: object) -> Union[bool, "SymbolicBool"]:
    with NoTracing():
        if isinstance(x, SymbolicBool):
            return SymbolicBool(smt.not_(x.var))
    return not x


_NONHEAP_PYTYPES = set([int, float, bool, NoneType, complex])


# TODO: isn't this pretty close to isinstance(typ, AtomicSymbolicValue)?
def pytype_uses_heap(typ: Type) -> bool:
    return typ not in _NONHEAP_PYTYPES


def typeable_value(val: object) -> object:
    """
    Foces values of unknown type (SymbolicObject) into a typed (but possibly still symbolic) value.
    """
    while type(val) is SymbolicObject:
        val = cast(SymbolicObject, val)._wrapped()
    return val


@memo
def possibly_missing(sort: smt.SortRef) -> smt.Datatype:
    return smt.declare_datatype(
        "optional_" + str(sort) + "_",
        {"missing": [], "present": [("valueat", sort)]},
    )


SymbolicGenerator = Callable[[Union[str, smt.ExprRef], type], object]


def origin_of(typ: Type) -> Type:
    if hasattr(typ, "__origin__"):
        return typ.__origin__
    return typ


_UNBOUND_METHOD_TYPES = (FunctionType, MethodDescriptorType, WrapperDescriptorType)


def lookup_dunder(obj_type: type, method_name: str) -> object:
    """
    Find a special method on a type, ignoring metaclass attribute overrides.

    Returns _MISSING when no class in the MRO defines `method_name`.
    """
    for klass in type.__dict__["__mro__"].__get__(obj_type):  # type: ignore
        method = type.__dict__["__dict__"].__get__(klass).get(method_name, _MISSING)  # type: ignore
        if method is not _MISSING:
            return method
    return _MISSING


def invoke_dunder(obj: object, method_name: str, *args, **kwargs):
    """
    Invoke a special method in the same way Python does.


    Emulates how Python calls special methods, avoiding:
    (1) methods directly set on the instance, and
    (2) normal attribute resolution logic (descriptors, etc)
    See https://docs.python.org/3/reference/datamodel.html#special-method-lookup
    """
    with NoTracing():
        obj_type = type(obj)
        method = lookup_dunder(obj_type, method_name)
        if method is _MISSING:
            return _MISSING
        is_unbound_method = type(method) in _UNBOUND_METHOD_TYPES
        bind = None if is_unbound_method else getattr(type(method), "__get__", None)
    if is_unbound_method:
        return method(obj, *args, **kwargs)  # type: ignore
    if bind is None:
        return method(*args, **kwargs)  # type: ignore
    return bind(method, obj, obj_type)(*args, **kwargs)


def _is_unpatched_native_method(method: object) -> bool:
    if type(method) not in (MethodDescriptorType, WrapperDescriptorType):
        return False
    return method not in COMPOSITE_TRACER.patching_module.overrides


def _non_string_error(obj: object, method_name: str, result: object) -> TypeError:
    result_type = type(result)
    if sys.version_info >= (3, 15):
        return TypeError(
            f"{fully_qualified_name(type(obj))}.{method_name}() must return a str, "
            f"not {fully_qualified_name(result_type)}"
        )
    return TypeError(
        f"{method_name} returned non-string (type {name_of_type(result_type)})"
    )


@assert_tracing(True)
def invoke_dunder_or_realize(obj: object, method_name: str) -> object:
    """
    Invoke a special method that takes no arguments.

    If a native implementation raises a TypeError, it is attempted again with a
    realized copy of `obj`.
    """
    with NoTracing():
        method = lookup_dunder(type(obj), method_name)
        can_retry = _is_unpatched_native_method(method)
    try:
        return invoke_dunder(obj, method_name)
    except TypeError:
        if not can_retry:
            raise
    return method(deep_realize(obj))  # type: ignore


@assert_tracing(True)
def invoke_text_dunder(obj: object, method_name: str) -> str:
    """Invoke `__repr__` or `__str__`, producing a possibly symbolic string."""
    result = invoke_dunder_or_realize(obj, method_name)
    if not isinstance(result, str):
        raise _non_string_error(obj, method_name, result)
    return result


class SymbolicValue(CrossHairValue):
    # A type comment, because a class annotation would be visible on instances
    # via __annotations__ (e.g. to typing.get_type_hints):
    heap = None  # type: Optional[SymbolicHeap]

    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type):
        if is_tracing():
            raise CrossHairInternal
        self.python_type = typ
        if type(smtvar) is str:
            self.var: Any = self.__init_var__(typ, smtvar)
        else:
            self.var = smtvar
            # TODO test that smtvar's sort matches expected?

    def __init_var__(self, typ, varname):
        raise CrossHairInternal(f"__init_var__ not implemented in {type(self)}")

    def __deepcopy__(self, memo):
        with NoTracing():
            result = copy.copy(self)
            if self.heap is not None:
                memoize_copy(self, result, memo)
                result.heap = deepcopyext(self.heap, CopyMode.BEST_EFFORT, memo)
        return result

    def __bool__(self):
        return NotImplemented

    # TODO: do we need these comparison rejections?:
    def __lt__(self, other):
        raise TypeError

    def __gt__(self, other):
        raise TypeError

    def __le__(self, other):
        raise TypeError

    def __ge__(self, other):
        raise TypeError

    def __add__(self, other):
        raise TypeError

    def __sub__(self, other):
        raise TypeError

    def __mul__(self, other):
        raise TypeError

    def __pow__(self, other, mod=None):
        raise TypeError

    def __truediv__(self, other):
        return numeric_binop(ops.truediv, self, other)

    def __floordiv__(self, other):
        raise TypeError

    def __mod__(self, other):
        raise TypeError

    def __ch_pytype__(self):
        return self.python_type

    def _smt_for_python_eq(self, other_value: Any):
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        return None


_WIDENING_CONVERSIONS = {(bool, int), (bool, float), (int, float)}


class AtomicSymbolicValue(SymbolicValue):
    _smt_eq_matches_python_eq = True

    def __init_var__(self, typ, varname):
        if is_tracing():
            raise CrossHairInternal("Tracing while creating symbolic")
        smt_sort = self.__class__._ch_smt_sort()
        return smt.const(varname, smt_sort)

    def __ch_is_deeply_immutable__(self) -> bool:
        return True

    def __deepcopy__(self, memo):
        return self

    @classmethod
    def _ch_smt_sort(cls) -> smt.SortRef:
        raise CrossHairInternal(f"_ch_smt_sort not implemented in {cls}")

    @classmethod
    def _pytype(cls) -> Type:
        # TODO: unify this with __ch_pytype__()? (this is classmethod though)
        raise CrossHairInternal(f"_pytype not implemented in {cls}")

    @classmethod
    def _smt_promote_literal(cls, literal: object) -> Optional[smt.ExprRef]:
        raise CrossHairInternal(f"_smt_promote_literal not implemented in {cls}")

    @classmethod
    @assert_tracing(False)
    def _coerce_to_smt_sort(cls, input_value: Any) -> Optional[smt.ExprRef]:
        input_value = typeable_value(input_value)
        target_pytype = cls._pytype()

        # check the likely cases first
        if isinstance(input_value, cls):
            return input_value.var
        elif isinstance(input_value, target_pytype):
            return cls._smt_promote_literal(input_value)

        # see whether we can safely cast and retry
        if isinstance(input_value, Number) and issubclass(cls, Number):
            if isinstance(input_value, CrossHairValue):
                if (
                    python_type(input_value),
                    target_pytype,
                ) not in _WIDENING_CONVERSIONS:
                    return None
            elif not isinstance(input_value, (int, float)):
                return None
            casting_fn_name = "__" + target_pytype.__name__ + "__"
            caster = getattr(input_value, casting_fn_name, None)
            if not caster:
                return None
            try:
                converted = caster()
            except (TypeError, ValueError, OverflowError):
                return None
            if not isinstance(input_value, CrossHairValue) and (
                converted != input_value
            ):
                return None
            return cls._coerce_to_smt_sort(converted)
        return None

    def _smt_for_python_eq(self, other_value: Any):
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        coerced = type(self)._coerce_to_smt_sort(other_value)
        return None if coerced is None else smt.eq(self.var, coerced)

    def __eq__(self, other):
        with NoTracing():
            coerced = type(self)._coerce_to_smt_sort(other)
            if coerced is None:
                return False
            return SymbolicBool(smt.eq(self.var, coerced))

    def __ne__(self, other):
        with NoTracing():
            coerced = type(self)._coerce_to_smt_sort(other)
            if coerced is None:
                return True
            return SymbolicBool(smt.distinct(self.var, coerced))


_PYTYPE_TO_WRAPPER_TYPE: Dict[
    type, Tuple[Tuple[Type[AtomicSymbolicValue], float], ...]
] = {}


def register_atomic_representations(
    typ: type, representations: Tuple[Tuple[Type[AtomicSymbolicValue], float], ...]
) -> None:
    """
    Declare the symbolic types that may represent `typ` as a single SMT value.

    Each representation is paired with the probability of choosing it.
    """
    _PYTYPE_TO_WRAPPER_TYPE[typ] = representations


def crosshair_types_for_python_type(
    typ: Type,
) -> Tuple[Tuple[Type[AtomicSymbolicValue], float], ...]:
    typ = normalize_pytype(typ)
    origin = origin_of(typ)
    return _PYTYPE_TO_WRAPPER_TYPE.get(origin, ())


def python_types_using_atomic_symbolics() -> Iterable[Type[AtomicSymbolicValue]]:
    return _PYTYPE_TO_WRAPPER_TYPE.keys()


class ModelingDirector:
    def __init__(self, *a) -> None:
        # Maps python type to the symbolic type we've chosen to represent it (on this iteration)
        self.global_representations: MutableMapping[
            type, Optional[Type[AtomicSymbolicValue]]
        ] = IdKeyedDict()

    def get(self, typ: Type) -> Optional[Type[AtomicSymbolicValue]]:
        representation_type = self.global_representations.get(typ, _MISSING)
        if representation_type is _MISSING:
            ch_types = crosshair_types_for_python_type(typ)
            if not ch_types:
                representation_type = None
            elif len(ch_types) == 1:
                representation_type = ch_types[0][0]
            else:
                space = context_statespace()
                for option, probability in ch_types[:-1]:
                    if space.fork_parallel(
                        false_probability=1.0 - probability,
                        desc=f"use_{option.__name__}",
                    ):
                        representation_type = option
                        break
                else:
                    representation_type = ch_types[-1][0]
            self.global_representations[typ] = representation_type
        return representation_type

    def choose(self, typ: Type) -> Type[AtomicSymbolicValue]:
        chosen = self.get(typ)
        if chosen is None:
            raise CrossHairInternal(f"No symbolics for {typ}")
        return chosen


@assert_tracing(False)
def smt_to_ch_value(
    space: StateSpace,
    heap: Optional[SymbolicHeap],
    smt_val: smt.ExprRef,
    pytype: type,
) -> object:
    def proxy_generator(typ: Type) -> object:
        return proxy_for_type(
            typ, smtlib_typename(typ) + "_inheap" + space.uniq(), allow_subtypes=True
        )

    if isinstance(pytype, SymbolicType):
        pytype = realize(pytype)

    if smt.sort_of(smt_val) == HeapRef:
        if heap is None:
            raise CrossHairInternal("HeapRef value without a heap")
        return space.find_key_in_heap(smt_val, pytype, proxy_generator, heap)
    ch_type = space.extra(ModelingDirector).choose(pytype)
    return ch_type(smt_val, pytype)


def force_to_smt_sort(
    input_value: Any, desired_ch_type: Type[AtomicSymbolicValue]
) -> smt.ExprRef:
    with NoTracing():
        ret = desired_ch_type._coerce_to_smt_sort(input_value)
        if ret is None:
            raise TypeError
        return ret


# The Python numeric tower is (at least to me) fairly confusing.
# A summary here, with some example implementations:
#
# Number
# |
# Complex
# | \- complex
# Real
# | \- float
# Rational
# | \- Fraction
# Integral
# |
# int
# |
# bool   (yes, bool is a subtype of int!)
#

TypePair = Tuple[type, type]
BinFn = Callable[[Any, Any], Any]
SmtBinFn = Callable[[smt.ExprRef, smt.ExprRef], smt.ExprRef]
SmtUnaryFn = Callable[[smt.ExprRef], smt.ExprRef]
OpHandler = Union[_Missing, Callable[[BinFn, Any, Any], Any]]

_BIN_OPS: Dict[Tuple[BinFn, type, type], OpHandler] = {}
_BIN_OPS_SEARCH_ORDER: List[Tuple[BinFn, type, type, OpHandler]] = []

_NO_OVERRIDE = object()

_REFLECTED_METHOD_FOR_OP: Dict[BinFn, str] = {
    ops.lt: "__gt__",
    ops.gt: "__lt__",
    ops.le: "__ge__",
    ops.ge: "__le__",
    ops.eq: "__eq__",
    ops.ne: "__ne__",
    ops.add: "__radd__",
    ops.sub: "__rsub__",
    ops.mul: "__rmul__",
    ops.truediv: "__rtruediv__",
    ops.floordiv: "__rfloordiv__",
    ops.mod: "__rmod__",
    ops.pow: "__rpow__",
    ops.lshift: "__rlshift__",
    ops.rshift: "__rrshift__",
    ops.and_: "__rand__",
    ops.or_: "__ror__",
    ops.xor: "__rxor__",
}


@assert_tracing(False)
def _subclass_reflected_method(
    base_type: type, right: object, rmethod_name: str
) -> Optional[Callable]:
    right_type = type(right)
    if right_type is base_type or not issubclass(right_type, base_type):
        return None
    if base_type is int and right_type is bool:
        return None
    rmethod = getattr(right_type, rmethod_name, None)
    if rmethod is None or rmethod is getattr(base_type, rmethod_name, None):
        return None
    return rmethod


def try_subclass_reflected(
    base_type: type, left: object, right: object, rmethod_name: str
) -> object:
    with NoTracing():
        rmethod = _subclass_reflected_method(base_type, right, rmethod_name)
    if rmethod is None:
        return _NO_OVERRIDE
    res = rmethod(right, left)
    return _NO_OVERRIDE if res is NotImplemented else res


@dataclass
class KindedFloat:
    val: float


class FiniteFloat(KindedFloat):
    pass


class NonFiniteFloat(KindedFloat):
    def get_finite_comparable(self, other: Union[FiniteFloat, "SymbolicFloat"]):
        # These three cases help cover operations like `a * -inf` which is either
        # positive of negative infinity depending on the sign of `a`.
        if isinstance(other, FiniteFloat):
            comparable: Union[float, SymbolicFloat] = other.val
        else:
            comparable = other
        if comparable > 0:  # type: ignore
            return 1
        elif comparable < 0:
            return -1
        else:
            return 0


def numeric_binop(op: BinFn, a: Number, b: Number):
    if not is_tracing():
        raise CrossHairInternal("Numeric operation on symbolic while not tracing")
    with NoTracing():
        return numeric_binop_internal(op, a, b)


def numeric_binop_internal(op: BinFn, a: Number, b: Number):
    a_type, b_type = type(a), type(b)
    binfn = _BIN_OPS.get((op, a_type, b_type))
    if binfn is None:
        for curop, cur_a_type, cur_b_type, curfn in reversed(_BIN_OPS_SEARCH_ORDER):
            if op != curop:
                continue
            if issubclass(a_type, cur_a_type) and issubclass(b_type, cur_b_type):
                _BIN_OPS[(op, a_type, b_type)] = curfn  # cache concrete types for later
                binfn = curfn
                break
        if binfn is None:
            binfn = _MISSING
            _BIN_OPS[(op, a_type, b_type)] = _MISSING
    if binfn is _MISSING:
        return NotImplemented
    with ResumedTracing():  # TODO: <-- can we instead selectively resume? Am I only doing this to satisfy the binop tracing check?
        return binfn(op, a, b)


def _binop_type_hints(fn: Callable):
    hints = get_type_hints(fn)
    a, b = hints["a"], hints["b"]
    if typing_inspect.get_origin(a) == Union:
        a = typing_inspect.get_args(a)
    else:
        a = [a]
    if typing_inspect.get_origin(b) == Union:
        b = typing_inspect.get_args(b)
    else:
        b = [b]
    return (a, b)


def setup_promotion(
    fn: Callable[[Number, Number], Tuple[Number, Number]], reg_ops: Set[BinFn]
):
    a, b = _binop_type_hints(fn)
    for a_type in a:
        for b_type in b:
            for op in reg_ops:

                def promotion_forward(o, x, y):
                    x2, y2 = fn(x, y)
                    return numeric_binop(o, x2, y2)

                def promotion_backward(o, x, y):
                    y2, x2 = fn(y, x)
                    return numeric_binop(o, x2, y2)

                _BIN_OPS_SEARCH_ORDER.append((op, a_type, b_type, promotion_forward))
                _BIN_OPS_SEARCH_ORDER.append((op, b_type, a_type, promotion_backward))


_FLIPPED_OPS: Dict[BinFn, BinFn] = {
    ops.ge: ops.le,
    ops.gt: ops.lt,
    ops.le: ops.ge,
    ops.lt: ops.gt,
}


def setup_binop(fn: Callable[[BinFn, Any, Any], Any], reg_ops: Set[BinFn]):
    a, b = _binop_type_hints(fn)
    _BIN_OPS.clear()
    for a_type in a:
        for b_type in b:
            for op in reg_ops:
                _BIN_OPS_SEARCH_ORDER.append((op, a_type, b_type, fn))

                # Also, handle flipped comparisons transparently:
                ## (a >= b)   <==>   (b <= a)
                if op in (ops.ge, ops.gt, ops.le, ops.lt):

                    def flipped(o: BinFn, x: Any, y: Any) -> Any:
                        return fn(_FLIPPED_OPS[o], y, x)

                    _BIN_OPS_SEARCH_ORDER.append(
                        (_FLIPPED_OPS[op], b_type, a_type, flipped)
                    )


_COMPARISON_OPS: Set[BinFn] = {
    ops.eq,
    ops.ne,
    ops.ge,
    ops.gt,
    ops.le,
    ops.lt,
}
_ARITHMETIC_OPS: Set[BinFn] = {
    ops.add,
    ops.sub,
    ops.mul,
    ops.truediv,
    ops.floordiv,
    ops.mod,
    ops.pow,
}
_BITWISE_OPS: Set[BinFn] = {
    ops.and_,
    ops.or_,
    ops.xor,
    ops.rshift,
    ops.lshift,
}
_VALID_OPS_ON_COMPLEX_TYPES: Set[BinFn] = {
    ops.eq,
    ops.ne,
    ops.add,
    ops.sub,
    ops.mul,
    ops.truediv,
    ops.pow,
}


_ARITHMETIC_AND_COMPARISON_OPS = _ARITHMETIC_OPS.union(_COMPARISON_OPS)
_ALL_OPS = _ARITHMETIC_AND_COMPARISON_OPS.union(_BITWISE_OPS)

_SMT_INT_ZERO = smt.int_val(0)
_SMT_INT_ONE = smt.int_val(1)
_SMT_INT_TWO = smt.int_val(2)
_SMT_REAL_ZERO = smt.real_val(0)

_SMT_ORDERED_COMPARISONS: Dict[BinFn, SmtBinFn] = {
    ops.eq: smt.eq,
    ops.ne: smt.distinct,
    ops.lt: smt.lt,
    ops.le: smt.le,
    ops.gt: smt.gt,
    ops.ge: smt.ge,
}

# Keep base**exp symbolic (so the solver can invert it, e.g. a**3 == 343) only up
# to this exponent; z3 can't reason about a higher-degree power anyway.
_MAX_SYMBOLIC_POW_DEGREE = 64


@assert_tracing(False)
def _symbolic_int_pow(base: Union[int, "SymbolicInt"], exp: int) -> Number:
    """base ** exp for a concrete exponent >= 1."""
    if isinstance(base, SymbolicInt) and exp <= _MAX_SYMBOLIC_POW_DEGREE:
        return SymbolicInt(smt.to_int(smt.power(base.var, smt.int_val(exp))))
    concrete_base = realize(base)
    if concrete_base not in (-1, 0, 1) and (
        exp * concrete_base.bit_length() > MAX_REALIZED_INT_BITS
    ):
        raise CrosshairUnsupported("integer power too large to realize")
    return concrete_base**exp


def _int_term(value: Union[int, "SymbolicInt"]) -> smt.ExprRef:
    return value.var if isinstance(value, SymbolicInt) else smt.int_val(value)


def _float_term(
    symbolic_type: Type["SymbolicFloat"], value: Union["SymbolicFloat", KindedFloat]
) -> smt.ExprRef:
    if isinstance(value, KindedFloat):
        return symbolic_type._smt_promote_literal(value.val)  # type: ignore
    return value.var


def _float_operand_type(
    a: Union["SymbolicFloat", KindedFloat], b: Union["SymbolicFloat", KindedFloat]
) -> Type["SymbolicFloat"]:
    return type(b) if isinstance(a, KindedFloat) else type(a)  # type: ignore


def setup_binops():
    # Lower entries take precendence when searching.
    _BIN_OPS.clear()
    _BIN_OPS_SEARCH_ORDER.clear()

    # We check NaN and infitity immediately;
    # RealBasedSymbolicFloats don't support these cases.
    def _(a: Real, b: float):
        if isfinite(b):
            return (a, FiniteFloat(b))  # type: ignore
        return (a, NonFiniteFloat(b))

    setup_promotion(_, _ARITHMETIC_AND_COMPARISON_OPS)

    # Almost all operators involving booleans should upconvert to integers.
    def _(a: SymbolicBool, b: Number):
        with NoTracing():
            return (SymbolicInt(smt.ite(a.var, _SMT_INT_ONE, _SMT_INT_ZERO)), b)

    setup_promotion(_, _ALL_OPS)

    # Implicitly upconvert symbolic ints to floats.
    def _(a: SymbolicInt, b: Union[float, FiniteFloat, SymbolicFloat, complex]):
        with NoTracing():
            return (a.__float__(), b)

    setup_promotion(_, _ARITHMETIC_AND_COMPARISON_OPS)

    # Implicitly upconvert native ints to floats.
    def _(a: int, b: Union[float, FiniteFloat, SymbolicFloat, complex]):
        return (float(a), b)

    setup_promotion(_, _ARITHMETIC_AND_COMPARISON_OPS)

    # Implicitly upconvert native bools to ints.
    def _(a: bool, b: Union[SymbolicInt, SymbolicFloat]):
        return (int(a), b)

    setup_promotion(_, _ARITHMETIC_AND_COMPARISON_OPS)

    def _compare_int_float(
        op: BinFn, a: Union[int, SymbolicInt], b: Union[float, SymbolicFloat]
    ):
        with NoTracing():
            smt_a = smt.to_real(_int_term(a))
            real_op = RealBasedSymbolicFloat._smt_binops[op]
            if isinstance(b, RealBasedSymbolicFloat):
                return SymbolicBool(real_op(smt_a, b.var))
            if isinstance(b, PreciseIeeeSymbolicFloat):
                is_nan = smt.fp_is_nan(b.var)
                is_infinite = smt.fp_is_infinite(b.var)
                finite_comparison = real_op(smt_a, smt.fp_to_real(b.var))
                if op is ops.eq:
                    result = smt.and_(smt.not_(is_infinite), finite_comparison)
                elif op is ops.ne:
                    return SymbolicBool(smt.or_(is_nan, is_infinite, finite_comparison))
                elif op in (ops.lt, ops.le):
                    result = smt.or_(
                        smt.and_(is_infinite, smt.fp_is_positive(b.var)),
                        smt.and_(smt.not_(is_infinite), finite_comparison),
                    )
                else:
                    result = smt.or_(
                        smt.and_(is_infinite, smt.fp_is_negative(b.var)),
                        smt.and_(smt.not_(is_infinite), finite_comparison),
                    )
                return SymbolicBool(smt.and_(smt.not_(is_nan), result))
            if not isinstance(b, float):
                raise CrossHairInternal
            if isnan(b):
                return op is ops.ne
            if isinf(b):
                return op(0, b)
            numerator, denominator = b.as_integer_ratio()
            smt_b = smt.real_div(smt.real_val(numerator), smt.real_val(denominator))
            return SymbolicBool(real_op(smt_a, smt_b))

    setup_binop(_compare_int_float, _COMPARISON_OPS)

    def _compare_float_int(op: BinFn, a: SymbolicFloat, b: Union[int, SymbolicInt]):
        return _compare_int_float(op, b, a)

    setup_binop(_compare_float_int, {ops.eq, ops.ne})

    def _compare_concrete_int_ieee(op: BinFn, a: int, b: PreciseIeeeSymbolicFloat):
        with NoTracing():
            try:
                nearest = float(a)
            except OverflowError:
                nearest = inf if a > 0 else -inf
            sort = _PRECISE_IEEE_FLOAT_SORT
            if nearest == a:
                return SymbolicBool(
                    PreciseIeeeSymbolicFloat._smt_binops[op](
                        smt.fp_val(nearest, sort), b.var
                    )
                )
            if op is ops.eq:
                return False
            if op is ops.ne:
                return True
            if nearest > a:
                below, above = nextafter(nearest, -inf), nearest
            else:
                below, above = nearest, nextafter(nearest, inf)
            if op in (ops.lt, ops.le):
                return SymbolicBool(smt.fp_ge(b.var, smt.fp_val(above, sort)))
            return SymbolicBool(smt.fp_le(b.var, smt.fp_val(below, sort)))

    setup_binop(_compare_concrete_int_ieee, _COMPARISON_OPS)

    def _compare_ieee_concrete_int(op: BinFn, a: PreciseIeeeSymbolicFloat, b: int):
        return _compare_concrete_int_ieee(op, b, a)

    setup_binop(_compare_ieee_concrete_int, {ops.eq, ops.ne})

    # complex
    def _(op: BinFn, a: SymbolicNumberAble, b: complex):
        if op not in _VALID_OPS_ON_COMPLEX_TYPES:
            raise TypeError
        return op(complex(a), b)  # type: ignore

    setup_binop(_, _ALL_OPS)

    def _(op: BinFn, a: complex, b: SymbolicNumberAble):
        if op not in _VALID_OPS_ON_COMPLEX_TYPES:
            raise TypeError
        return op(a, realize(b))

    setup_binop(_, _ARITHMETIC_OPS.union(_BITWISE_OPS))

    # float
    def _(op: BinFn, a: SymbolicFloat, b: Union[SymbolicFloat, KindedFloat]):
        with NoTracing():
            symbolic_type = type(a)
            smt_op = symbolic_type._smt_binops[op]
            return SymbolicBool(smt_op(a.var, _float_term(symbolic_type, b)))

    setup_binop(_, _COMPARISON_OPS)

    def _(
        op: BinFn,
        a: Union[SymbolicFloat, KindedFloat],
        b: Union[SymbolicFloat, KindedFloat],
    ):
        with NoTracing():
            symbolic_type = _float_operand_type(a, b)
            smt_op = symbolic_type._smt_binops[op]
            return symbolic_type(
                smt_op(_float_term(symbolic_type, a), _float_term(symbolic_type, b)),
                float,
            )

    setup_binop(_, {ops.add, ops.sub, ops.mul})

    def _(
        op: BinFn,
        a: Union[SymbolicFloat, KindedFloat],
        b: Union[SymbolicFloat, KindedFloat],
    ):
        with NoTracing():
            symbolic_type = _float_operand_type(a, b)
            smt_ops = symbolic_type._smt_binops
            smt_a = _float_term(symbolic_type, a)
            smt_b = _float_term(symbolic_type, b)
            smt_zero = _float_term(symbolic_type, FiniteFloat(0.0))
            if context_statespace().smt_fork(smt_ops[ops.eq](smt_b, smt_zero)):
                raise ZeroDivisionError
            return symbolic_type(smt_ops[ops.truediv](smt_a, smt_b), float)

    setup_binop(_, {ops.truediv})

    def _(
        op: BinFn,
        a: Union[PreciseIeeeSymbolicFloat, KindedFloat],
        b: Union[PreciseIeeeSymbolicFloat, KindedFloat],
    ):
        with NoTracing():
            a_val = a.val if isinstance(a, KindedFloat) else realize(a)
            b_val = b.val if isinstance(b, KindedFloat) else realize(b)
            return PreciseIeeeSymbolicFloat(
                smt.fp_val(op(a_val, b_val), _PRECISE_IEEE_FLOAT_SORT)
            )

    setup_binop(_, {ops.floordiv, ops.mod})

    def _(op: BinFn, a: Union[FiniteFloat, RealBasedSymbolicFloat], b: NonFiniteFloat):
        return op(b.get_finite_comparable(a), b.val)

    setup_binop(_, _ARITHMETIC_AND_COMPARISON_OPS)

    def _(op: BinFn, a: NonFiniteFloat, b: Union[FiniteFloat, RealBasedSymbolicFloat]):
        return op(a.val, a.get_finite_comparable(b))

    setup_binop(_, _ARITHMETIC_AND_COMPARISON_OPS)

    # A real-valued SMT power only matches Python for an integral exponent: Python
    # gives complex results for negative bases, and the solver can't reason about
    # irrational ones.
    def _(
        op: BinFn,
        a: Union[SymbolicFloat, KindedFloat],
        b: Union[SymbolicFloat, KindedFloat],
    ):
        with NoTracing():
            exp = b.val if isinstance(b, KindedFloat) else realize(b)
            if exp == 0:
                return 1.0
            if (
                isinstance(a, RealBasedSymbolicFloat)
                and exp.is_integer()
                and 1 <= exp <= _MAX_SYMBOLIC_POW_DEGREE
            ):
                return RealBasedSymbolicFloat(smt.power(a.var, smt.real_val(int(exp))))
            base = a.val if isinstance(a, KindedFloat) else realize(a)
            return base**exp

    setup_binop(_, {ops.pow})

    # int
    def _(op: BinFn, a: Union[int, SymbolicInt], b: Union[int, SymbolicInt]):
        with NoTracing():
            smt_op = SymbolicInt._smt_binops[op]
            return SymbolicInt(smt_op(_int_term(a), _int_term(b)))

    setup_binop(_, {ops.add, ops.sub, ops.mul})

    def _(op: BinFn, a: SymbolicInt, b: SymbolicInt):
        with NoTracing():
            return SymbolicBool(SymbolicInt._smt_binops[op](a.var, b.var))

    setup_binop(_, _COMPARISON_OPS)

    def _(op: BinFn, a: SymbolicInt, b: int):
        with NoTracing():
            return SymbolicBool(SymbolicInt._smt_binops[op](a.var, smt.int_val(b)))

    setup_binop(_, _COMPARISON_OPS)

    def _(op: BinFn, a: Union[int, SymbolicInt], b: Union[int, SymbolicInt]):
        with NoTracing():
            x, y = _int_term(a), _int_term(b)
            space = context_statespace()
            if space.smt_fork(smt.eq(y, _SMT_INT_ZERO)):
                raise ZeroDivisionError
            if space.smt_fork(smt.ge(y, _SMT_INT_ZERO)):
                if space.smt_fork(smt.ge(x, _SMT_INT_ZERO)):
                    return SymbolicInt(smt.div(x, y))
                adjusted = smt.sub(smt.sub(y, x), _SMT_INT_ONE)
                return SymbolicInt(smt.neg(smt.div(adjusted, y)))
            if space.smt_fork(smt.ge(x, _SMT_INT_ZERO)):
                adjusted = smt.sub(smt.sub(x, y), _SMT_INT_ONE)
                return SymbolicInt(smt.neg(smt.div(adjusted, smt.neg(y))))
            return SymbolicInt(smt.div(smt.neg(x), smt.neg(y)))

    setup_binop(_, {ops.floordiv})

    def _(op: BinFn, a: Union[int, SymbolicInt], b: Union[int, SymbolicInt]):
        with NoTracing():
            x, y = _int_term(a), _int_term(b)
            space = context_statespace()
            if space.smt_fork(smt.eq(y, _SMT_INT_ZERO)):
                raise ZeroDivisionError
            remainder = smt.mod(x, y)
            if space.smt_fork(
                smt.or_(smt.ge(y, _SMT_INT_ZERO), smt.eq(remainder, _SMT_INT_ZERO))
            ):
                return SymbolicInt(remainder)
            return SymbolicInt(smt.add(remainder, y))

    setup_binop(_, {ops.mod})

    # An SMT int power, ToInt(x**y), is right only for a positive exponent: a
    # negative one truncates to 0 (Python gives a float) and 0**0 evaluates to 0
    # (Python gives 1). A symbolic exponent also defeats the solver.
    def _(op: BinFn, a: SymbolicInt, b: SymbolicInt):
        with NoTracing():
            space = context_statespace()
            if space.smt_fork(smt.lt(b.var, _SMT_INT_ZERO)):
                return realize(a) ** realize(b)
            if space.smt_fork(smt.eq(b.var, _SMT_INT_ZERO)):
                return 1
            return _symbolic_int_pow(a, realize(b))

    setup_binop(_, {ops.pow})

    def _(op: BinFn, a: SymbolicInt, b: int):
        with NoTracing():
            if b < 0:
                return realize(a) ** b
            if b == 0:
                return 1
            return _symbolic_int_pow(a, b)

    setup_binop(_, {ops.pow})

    def _(op: BinFn, a: int, b: SymbolicInt):
        with NoTracing():
            space = context_statespace()
            if space.smt_fork(smt.lt(b.var, _SMT_INT_ZERO)):
                return a ** realize(b)
            if space.smt_fork(smt.eq(b.var, _SMT_INT_ZERO)):
                return 1
            return _symbolic_int_pow(a, realize(b))

    setup_binop(_, {ops.pow})

    def _(op: BinFn, a: Integral, b: Integral):
        # Some bitwise operators require realization presently.
        # TODO: when one side is already realized, we could do something smarter.
        return op(a.__index__(), b.__index__())  # type: ignore

    setup_binop(_, {ops.or_, ops.xor})

    def _(op: BinFn, a: Integral, b: Integral):
        if b < 0:
            raise ValueError("negative shift count")
        b = realize(b)  # Symbolic exponents defeat the solver
        if b > MAX_REALIZED_INT_BITS:  # type: ignore
            with NoTracing():
                a_is_symbolic = not isinstance(a, int)
            if op == ops.rshift and a_is_symbolic:
                # Any realizable value of `a` is narrower than the shift count:
                return -(a < 0)
            return op(realize(a), b)
        if op == ops.lshift:
            return a * (2**b)
        else:
            return a // (2**b)

    setup_binop(_, {ops.lshift, ops.rshift})

    def _(op: BinFn, a: Integral, b: Integral):
        with NoTracing():
            if isinstance(b, SymbolicInt):
                # Have `a` be symbolic, if possible
                a, b = (b, a)

            # Check whether we can interpret the mask as a mod operation:
            mask: int = realize(b)  # type: ignore
            if mask == 0:
                return 0
            # It's common to use & to mask low bits. We can avoid realization by converting
            # these situations into mod operations.
            mask_mod = mask + 1
            if mask > 0 and mask_mod & mask == 0 and isinstance(a, SymbolicInt):
                space = context_statespace()
                smt_mask_mod = smt.int_val(mask_mod)
                if space.smt_fork(smt.ge(a.var, _SMT_INT_ZERO), probability_true=0.75):
                    return SymbolicInt(smt.mod(a.var, smt_mask_mod))
                else:
                    complement = smt.sub(smt.neg(a.var), _SMT_INT_ONE)
                    return SymbolicInt(
                        smt.sub(smt.int_val(mask), smt.mod(complement, smt_mask_mod))
                    )

            # Fall back to full realization
            return op(realize(a), mask)

    setup_binop(_, {ops.and_})

    def _int_truediv(
        op: BinFn,
        a: Union[int, SymbolicInt],
        b: Union[int, SymbolicInt],
    ):
        with NoTracing():
            smt_a, smt_b = _int_term(a), _int_term(b)
            space = context_statespace()
            if space.smt_fork(smt.eq(smt_b, _SMT_INT_ZERO)):
                raise ZeroDivisionError("division by zero")
            b_is_negative = smt.lt(smt_b, _SMT_INT_ZERO)
            abs_b = smt.ite(b_is_negative, smt.neg(smt_b), smt_b)
            overflow_limit = smt.mul(
                smt.int_val(_INT_TO_FLOAT_OVERFLOW_BOUNDARY), abs_b
            )
            if space.smt_fork(
                smt.or_(
                    smt.ge(smt_a, overflow_limit),
                    smt.le(smt_a, smt.neg(overflow_limit)),
                )
            ):
                raise OverflowError("integer division result too large for a float")
            quotient = smt.real_div(smt.to_real(smt_a), smt.to_real(smt_b))
            symbolic_type = space.extra(ModelingDirector).choose(float)
            if symbolic_type is RealBasedSymbolicFloat:
                return RealBasedSymbolicFloat(quotient)
            if symbolic_type is PreciseIeeeSymbolicFloat:
                converted = smt.real_to_fp(smt.RNE, quotient, _PRECISE_IEEE_FLOAT_SORT)
                signed_zero = smt.ite(
                    b_is_negative,
                    smt.fp_minus_zero(_PRECISE_IEEE_FLOAT_SORT),
                    smt.fp_plus_zero(_PRECISE_IEEE_FLOAT_SORT),
                )
                return PreciseIeeeSymbolicFloat(
                    smt.ite(smt.eq(smt_a, _SMT_INT_ZERO), signed_zero, converted)
                )
            raise CrossHairInternal

    setup_binop(_int_truediv, {ops.truediv})

    # TODO : precise float divmod
    def _float_divmod(
        a: Union[NonFiniteFloat, FiniteFloat, RealBasedSymbolicFloat],
        b: Union[NonFiniteFloat, FiniteFloat, RealBasedSymbolicFloat],
    ):
        with NoTracing():
            space = context_statespace()
            # division by zero is checked first
            if not isinstance(b, NonFiniteFloat):
                smt_b = _float_term(RealBasedSymbolicFloat, b)
                if space.smt_fork(smt.eq(smt_b, _SMT_REAL_ZERO)):
                    raise ZeroDivisionError
            # then the non-finite cases:
            if isinstance(a, NonFiniteFloat):
                return (nan, nan)
            smt_a = _float_term(RealBasedSymbolicFloat, a)
            if isinstance(b, NonFiniteFloat):
                if isnan(b.val):
                    return (nan, nan)
                # Deduced the rules for infinitiy based on experimentation!:
                positive_a = space.smt_fork(smt.ge(smt_a, _SMT_REAL_ZERO))
                positive_b = b.val == inf
                if positive_a ^ positive_b:
                    if space.smt_fork(smt.eq(smt_a, _SMT_REAL_ZERO)):
                        return (0.0, 0.0) if positive_b else (-0.0, -0.0)
                    return (-1.0, b.val)
                else:
                    return (0.0, a.val if isinstance(a, FiniteFloat) else a)

            remainder = smt.const(f"remainder{space.uniq()}", smt.real_sort)
            modproduct = smt.const(f"modproduct{space.uniq()}", smt.int_sort)
            # From https://docs.python.org/3.3/reference/expressions.html#binary-arithmetic-operations:
            # The modulo operator always yields a result with the same sign as its second operand (or zero).
            # absolute value of the result is strictly smaller than the absolute value of the second operand.
            product = smt.mul(smt_b, smt.to_real(modproduct))
            space.add(smt.eq(smt.add(product, remainder), smt_a))
            if space.smt_fork(smt.gt(smt_b, _SMT_REAL_ZERO)):
                space.add(smt.ge(remainder, _SMT_REAL_ZERO))
                space.add(smt.lt(remainder, smt_b))
            else:
                space.add(smt.le(remainder, _SMT_REAL_ZERO))
                space.add(smt.lt(smt_b, remainder))
            return (SymbolicInt(modproduct), RealBasedSymbolicFloat(remainder))

    def _(
        op: BinFn,
        a: Union[NonFiniteFloat, FiniteFloat, RealBasedSymbolicFloat],
        b: Union[NonFiniteFloat, FiniteFloat, RealBasedSymbolicFloat],
    ):
        return _float_divmod(a, b)[1]

    setup_binop(_, {ops.mod})

    def _(
        op: BinFn,
        a: Union[NonFiniteFloat, FiniteFloat, RealBasedSymbolicFloat],
        b: Union[NonFiniteFloat, FiniteFloat, RealBasedSymbolicFloat],
    ):
        quotient = _float_divmod(a, b)[0]
        # float // float yields a float; _float_divmod's quotient is an integer.
        # Convert through SymbolicInt.__float__ so the result uses this path's
        # float modeling (real- or IEEE-based) rather than forcing one.
        with NoTracing():
            if isinstance(quotient, SymbolicInt):
                return quotient.__float__()
            return float(quotient)

    setup_binop(_, {ops.floordiv})

    # bool
    def _(op: BinFn, a: SymbolicBool, b: SymbolicBool):
        with NoTracing():
            return SymbolicBool(SymbolicBool._smt_binops[op](a.var, b.var))

    # Bitwise &/|/^ on bools is logical and/or/xor; keep it symbolic instead of
    # upconverting to int (the SMT Int sort has no bitwise ops, forcing realization).
    setup_binop(_, {ops.eq, ops.ne, ops.and_, ops.or_, ops.xor})

    def _(op: BinFn, a: Union[bool, SymbolicBool], b: Union[bool, SymbolicBool]):
        with NoTracing():
            smt_a = a.var if isinstance(a, SymbolicBool) else smt.bool_val(a)
            smt_b = b.var if isinstance(b, SymbolicBool) else smt.bool_val(b)
            return SymbolicBool(SymbolicBool._smt_binops[op](smt_a, smt_b))

    setup_binop(_, {ops.and_, ops.or_, ops.xor})


#
#  END new numbers
#


class SymbolicNumberAble(SymbolicValue, Real):
    _smt_unary_ops = cast(Dict[Callable, SmtUnaryFn], {})

    def __pos__(self):
        return self

    def __neg__(self):
        with NoTracing():
            smt_neg = self._smt_unary_ops[ops.neg]
            return self.__class__(smt_neg(self.var), self.python_type)

    def __abs__(self):
        with NoTracing():
            smt_abs = self._smt_unary_ops[ops.abs]
            return self.__class__(smt_abs(self.var), self.python_type)

    def _forward_binop(self, op: BinFn, other: Any):
        rmethod_name = _REFLECTED_METHOD_FOR_OP[op]
        with NoTracing():
            base_type = self.__ch_pytype__()
            float_override = (
                base_type in (int, bool)
                and _subclass_reflected_method(float, other, rmethod_name) is not None
            )
        res = try_subclass_reflected(base_type, self, other, rmethod_name)
        if res is not _NO_OVERRIDE:
            return res
        if float_override:
            return NotImplemented
        return numeric_binop(op, self, other)

    def __lt__(self, other):
        return self._forward_binop(ops.lt, other)

    def __gt__(self, other):
        return self._forward_binop(ops.gt, other)

    def __le__(self, other):
        return self._forward_binop(ops.le, other)

    def __ge__(self, other):
        return self._forward_binop(ops.ge, other)

    def __eq__(self, other):
        return self._forward_binop(ops.eq, other)

    def __ne__(self, other):
        return self._forward_binop(ops.ne, other)

    def __add__(self, other):
        return self._forward_binop(ops.add, other)

    def __radd__(self, other):
        return numeric_binop(ops.add, other, self)

    def __sub__(self, other):
        return self._forward_binop(ops.sub, other)

    def __rsub__(self, other):
        return numeric_binop(ops.sub, other, self)

    def __mul__(self, other):
        return self._forward_binop(ops.mul, other)

    def __rmul__(self, other):
        return numeric_binop(ops.mul, other, self)

    def __pow__(self, other, mod=None):
        if mod is not None:
            return pow(realize(self), realize(other), realize(mod))
        return self._forward_binop(ops.pow, other)

    def __rpow__(self, other, mod=None):
        if mod is not None:
            return pow(other, realize(self), mod)
        return numeric_binop(ops.pow, other, self)

    def __lshift__(self, other):
        return self._forward_binop(ops.lshift, other)

    def __rlshift__(self, other):
        return numeric_binop(ops.lshift, other, self)

    def __rshift__(self, other):
        return self._forward_binop(ops.rshift, other)

    def __rrshift__(self, other):
        return numeric_binop(ops.rshift, other, self)

    def __and__(self, other):
        return self._forward_binop(ops.and_, other)

    def __rand__(self, other):
        return numeric_binop(ops.and_, other, self)

    def __or__(self, other):
        return self._forward_binop(ops.or_, other)

    def __ror__(self, other):
        return numeric_binop(ops.or_, other, self)

    def __xor__(self, other):
        return self._forward_binop(ops.xor, other)

    def __rxor__(self, other):
        return numeric_binop(ops.xor, other, self)

    def __truediv__(self, other):
        return self._forward_binop(ops.truediv, other)

    def __rtruediv__(self, other):
        return numeric_binop(ops.truediv, other, self)

    def __floordiv__(self, other):
        return self._forward_binop(ops.floordiv, other)

    def __rfloordiv__(self, other):
        return numeric_binop(ops.floordiv, other, self)

    def __mod__(self, other):
        return self._forward_binop(ops.mod, other)

    def __rmod__(self, other):
        return numeric_binop(ops.mod, other, self)

    def __divmod__(self, other):
        with NoTracing():
            base_type = self.__ch_pytype__()
            float_override = (
                base_type in (int, bool)
                and _subclass_reflected_method(float, other, "__rdivmod__") is not None
            )
        res = try_subclass_reflected(base_type, self, other, "__rdivmod__")
        if res is not _NO_OVERRIDE:
            return res
        if float_override:
            return NotImplemented
        return (self // other, self % other)

    def __rdivmod__(self, other):
        return (other // self, other % self)

    def __format__(self, fmt: str):
        return realize(self).__format__(realize(fmt))


class SymbolicIntable(SymbolicNumberAble, Integral):
    # bitwise operators
    def __invert__(self):
        return -(self + 1)

    def __floor__(self):
        return self

    def __ceil__(self):
        return self

    def __trunc__(self):
        return self

    def __mul__(self, other):
        if isinstance(other, str):
            with NoTracing():
                exact_str = type(other) is str
            if exact_str:
                if self <= 0:
                    return ""
                return other * realize(self)
            return realize(self) * other
        return self._forward_binop(ops.mul, other)

    def __rmul__(self, other):
        if isinstance(other, str):
            with NoTracing():
                exact_str = type(other) is str
            if exact_str and self <= 0:
                return ""
            return other * realize(self)
        return numeric_binop(ops.mul, other, self)

    def bit_count(self):
        if self < 0:
            return (-self).bit_count()
        count = 0
        threshold = 2
        halfway = 1
        while self >= halfway:
            if self % threshold >= halfway:
                count += 1
            threshold *= 2
            halfway *= 2
        return count


class SymbolicBool(SymbolicIntable, AtomicSymbolicValue):
    _smt_binops = {
        ops.eq: smt.eq,
        ops.ne: smt.distinct,
        ops.and_: smt.and_,
        ops.or_: smt.or_,
        ops.xor: smt.xor,
    }

    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type = bool):
        assert typ == bool
        SymbolicValue.__init__(self, smtvar, typ)
        self._ch_decision_triggers: List[Callable[[bool], None]] = []

    @classmethod
    def _ch_smt_sort(cls) -> smt.SortRef:
        return smt.bool_sort

    @classmethod
    def _pytype(cls) -> Type:
        return bool

    @classmethod
    def _smt_promote_literal(cls, literal) -> Optional[smt.ExprRef]:
        if isinstance(literal, bool):
            return smt.bool_val(literal)
        return None

    def __ch_realize__(self) -> bool:
        with NoTracing():
            realized = context_statespace().choose_possible(self.var)
            for trigger in self._ch_decision_triggers:
                trigger(realized)
            return realized

    def __abs__(self):
        with NoTracing():
            return SymbolicInt(smt.ite(self.var, smt.int_val(1), smt.int_val(0)))

    def __neg__(self):
        with NoTracing():
            return SymbolicInt(smt.ite(self.var, smt.int_val(-1), smt.int_val(0)))

    def __repr__(self):
        return self.__bool__().__repr__()

    def __hash__(self):
        return self.__bool__().__hash__()

    def __index__(self):
        return int(self.__ch_realize__())

    def __bool__(self) -> bool:
        return self.__ch_realize__()

    def __int__(self):
        with NoTracing():
            return SymbolicInt(smt.ite(self.var, smt.int_val(1), smt.int_val(0)))

    __pos__ = __floor__ = __ceil__ = __trunc__ = __int__

    def __float__(self):
        with NoTracing():
            symbolic_type = context_statespace().extra(ModelingDirector).choose(float)
            smt_false = symbolic_type._coerce_to_smt_sort(0)
            smt_true = symbolic_type._coerce_to_smt_sort(1)
            return symbolic_type(smt.ite(self.var, smt_true, smt_false))

    def __complex__(self):
        with NoTracing():
            return complex(self.__float__())

    def __round__(self, ndigits=None):
        # This could be smarter, but nobody rounds a bool right?:
        return round(realize(self), realize(ndigits))


class SymbolicInt(SymbolicIntable, AtomicSymbolicValue):
    _smt_binops = {
        **_SMT_ORDERED_COMPARISONS,
        ops.add: smt.add,
        ops.sub: smt.sub,
        ops.mul: smt.mul,
    }
    _smt_unary_ops = {ops.neg: smt.neg, ops.abs: smt.abs_}

    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type = int):
        assert typ == int
        if (not isinstance(smtvar, str)) and (not smt.has_int_sort(smtvar)):
            raise CrossHairInternal(
                f"non-integer SMT value given to SymbolicInt ({smtvar})"
            )
        SymbolicIntable.__init__(self, smtvar, typ)

    @classmethod
    def _ch_smt_sort(cls) -> smt.SortRef:
        return smt.int_sort

    @classmethod
    def _pytype(cls) -> Type:
        return int

    @classmethod
    def _smt_promote_literal(cls, literal) -> Optional[smt.ExprRef]:
        if isinstance(literal, int):
            return smt.int_val(literal)
        return None

    @classmethod
    def from_bytes(cls, b: bytes, byteorder: str, signed=False) -> int:
        return int.from_bytes(b, byteorder, signed=signed)  # type: ignore

    def __ch_realize__(self) -> object:
        return context_statespace().find_model_value(self.var)

    def __repr__(self):
        if self < 0:
            return "-" + (-self).__repr__()
        if self < 10:
            return LazyIntSymbolicStr([48 + self])
        codepoints = [48 + (self % 10)]
        cur_divisor = 10
        while True:
            leftover = self // cur_divisor
            if leftover != 0:
                codepoints.append(48 + (leftover % 10))
                cur_divisor *= 10
            else:
                break
        with NoTracing():
            codepoints.reverse()
            return LazyIntSymbolicStr(codepoints)

    def _symbolic_repr(self):
        # Create a symbolic string representation. Only used in targeted situations.
        # (much of CPython isn't tolerant to symbolic strings)
        is_negative = realize(self < 0)
        if is_negative:
            self = -self
        threshold = 10
        digits = [48 + self % 10]
        while self >= threshold:
            digits.append(48 + (self // threshold) % 10)
            threshold *= 10
        if is_negative:
            digits.append(ord("-"))
        digits.reverse()
        return LazyIntSymbolicStr(digits)

    def __hash__(self):
        return self.__index__().__hash__()

    def __float__(self):
        with NoTracing():
            space = context_statespace()
            overflow_boundary = smt.int_val(_INT_TO_FLOAT_OVERFLOW_BOUNDARY)
            if space.smt_fork(
                smt.or_(
                    smt.ge(self.var, overflow_boundary),
                    smt.le(self.var, smt.neg(overflow_boundary)),
                )
            ):
                raise OverflowError("int too large to convert to float")
            symbolic_type = space.extra(ModelingDirector).choose(float)
            if symbolic_type is RealBasedSymbolicFloat:
                return RealBasedSymbolicFloat(smt.to_real(self.var))
            elif symbolic_type is PreciseIeeeSymbolicFloat:
                converted = smt.real_to_fp(
                    smt.RNE, smt.to_real(self.var), _PRECISE_IEEE_FLOAT_SORT
                )
                return PreciseIeeeSymbolicFloat(converted)
            else:
                raise CrossHairInternal

    def __complex__(self):
        return complex(self.__float__())

    def __index__(self):
        with NoTracing():
            space = context_statespace()
            ret = space.find_model_value(self.var)
            assert type(ret) is int, (
                f"SymbolicInt with wrong SMT var type ({type(ret)})"
            )
            return ret

    def __bool__(self):
        with NoTracing():
            return SymbolicBool(
                smt.distinct(self.var, _SMT_INT_ZERO)
            ).__bool__()  # TODO: can we leave this symbolic?

    def __int__(self):
        return self.__index__()

    def __round__(self, ndigits=None):
        if ndigits is None or ndigits >= 0:
            return self
        if self < 0:
            return -((-self).__round__(ndigits))
        with NoTracing():
            space = context_statespace()
            var = self.var
            factor_int = 10 ** (-realize(ndigits))
            factor = smt.int_val(factor_int)
            half = smt.int_val(factor_int // 2)
            on_border = smt.eq(smt.mod(smt.add(var, half), factor), _SMT_INT_ZERO)
            if space.smt_fork(on_border):
                floor = smt.sub(var, smt.mod(var, factor))
                quotient = smt.div(var, factor)
                if space.smt_fork(
                    smt.eq(smt.mod(quotient, _SMT_INT_TWO), _SMT_INT_ZERO)
                ):
                    smt_ret = floor
                else:
                    smt_ret = smt.add(floor, factor)
            else:
                var = smt.add(var, half)
                smt_ret = smt.sub(var, smt.mod(var, factor))
            return SymbolicInt(smt_ret)

    def bit_length(self) -> "SymbolicInt":
        abs_self = -self if self < 0 else self
        if abs_self >= 256:
            return (abs_self // 256).bit_length() + 8
        with NoTracing():
            val = abs_self.var
            length = smt.int_val(8)
            for bits in range(7, 0, -1):
                below = smt.lt(val, smt.int_val(2**bits))
                length = smt.ite(below, smt.int_val(bits), length)
            return SymbolicInt(
                smt.ite(smt.eq(val, _SMT_INT_ZERO), _SMT_INT_ZERO, length)
            )

    if version_info >= (3, 12):

        def is_integer(self):
            return True

    def to_bytes(self, length=_MISSING, byteorder=_MISSING, *, signed=False):
        # length/byteorder became optional (default 1 / "big") in Python 3.11.
        if length is _MISSING:
            if version_info < (3, 11):
                raise TypeError("to_bytes() missing required argument 'length' (pos 1)")
            length = 1
        if byteorder is _MISSING:
            if version_info < (3, 11):
                raise TypeError(
                    "to_bytes() missing required argument 'byteorder' (pos 2)"
                )
            byteorder = "big"
        if not isinstance(length, int):
            raise TypeError
        if not isinstance(byteorder, str):
            raise TypeError
        if not isinstance(signed, bool):
            raise TypeError
        length = realize(length)
        if signed:
            half = (256**length) >> 1
            if self < -half or self >= half:
                raise OverflowError
            if self < 0:
                self = 256**length + self
        else:
            if self < 0 or self >= 256**length:
                raise OverflowError
        with NoTracing():
            byte_modulus = smt.int_val(256)
            intarray = [
                SymbolicInt(
                    smt.mod(smt.div(self.var, smt.int_val(256**i)), byte_modulus)
                )
                for i in range(length)
            ]
            if realize(byteorder) == "big":
                intarray.reverse()
            return SymbolicBytes(intarray)

    def as_integer_ratio(self) -> Tuple["SymbolicInt", int]:
        return (self, 1)


class SymbolicBoundedInt(SymbolicInt):
    def __init__(
        self,
        smtvar: Union[str, smt.ExprRef],
        typ: Type,
        minimum: Optional[int] = None,
        maximum: Optional[int] = None,
    ):
        SymbolicInt.__init__(self, smtvar, typ)
        space = context_statespace()
        self._ch_minimum = minimum
        self._ch_maximum = maximum
        if minimum is not None:
            space.add(smt.ge(self.var, smt.int_val(minimum)))
        if maximum is not None:
            space.add(smt.le(self.var, smt.int_val(maximum)))

    def __lt__(self, other):
        with NoTracing():
            is_plain_int = type(other) is int
            if is_plain_int:
                if self._ch_minimum is not None and other < self._ch_minimum:
                    return False
                if self._ch_maximum is not None and other > self._ch_maximum:
                    return True
            with ResumedTracing():
                ret = super().__lt__(other)
            if is_plain_int:
                if isinstance(ret, SymbolicBool):
                    ret._ch_decision_triggers.append(
                        lambda islt: (
                            self._ch_intersect_bounds(None, other - 1)
                            if islt
                            else self._ch_intersect_bounds(other, None)
                        )
                    )
        return ret

    def __gt__(self, other):
        with NoTracing():
            is_plain_int = type(other) is int
            if is_plain_int:
                if self._ch_maximum is not None and other > self._ch_maximum:
                    return False
                if self._ch_minimum is not None and other < self._ch_minimum:
                    return True
            with ResumedTracing():
                ret = super().__gt__(other)
            if is_plain_int:
                if isinstance(ret, SymbolicBool):
                    ret._ch_decision_triggers.append(
                        lambda isgt: (
                            self._ch_intersect_bounds(other + 1, None)
                            if isgt
                            else self._ch_intersect_bounds(None, other)
                        )
                    )
        return ret

    def __ch_realize__(self) -> object:
        # TODO: Bisect-search with small bounded ranges?
        choice_conformity = (
            1.0 if self._ch_minimum is None and self._ch_maximum is None else 0.9
        )
        return context_statespace().find_model_value(self.var, choice_conformity)

    def _ch_intersect_bounds(
        self, new_min: Optional[int], new_max: Optional[int]
    ) -> None:
        space = context_statespace()
        if new_min is not None:
            if self._ch_minimum is None or new_min > self._ch_minimum:
                self._ch_minimum = new_min
                space.add(smt.ge(self.var, smt.int_val(new_min)))
        if new_max is not None:
            if self._ch_maximum is None or new_max < self._ch_maximum:
                self._ch_maximum = new_max
                space.add(smt.le(self.var, smt.int_val(new_max)))

    def __neg__(self):
        with NoTracing():
            low, high = self._ch_minimum, self._ch_maximum
            return SymbolicBoundedInt(
                smt.neg(self.var),
                int,
                None if high is None else -high,
                None if low is None else -low,
            )

    def __abs__(self):
        with NoTracing():
            low, high = self._ch_minimum, self._ch_maximum
            if low is not None and low >= 0:
                return self
            if high is not None and high <= 0:
                return SymbolicBoundedInt(
                    smt.neg(self.var), int, -high, None if low is None else -low
                )
            max_abs = None if low is None or high is None else max(-low, high)
            return SymbolicBoundedInt(smt.abs_(self.var), int, 0, max_abs)


def make_bounded_int(
    varname: str, minimum: Optional[int] = None, maximum: Optional[int] = None
) -> SymbolicInt:
    return SymbolicBoundedInt(varname, int, minimum, maximum)


class SymbolicFloat(SymbolicNumberAble, AtomicSymbolicValue):
    _smt_binops = cast(Dict[BinFn, SmtBinFn], {})

    @classmethod
    def _pytype(cls) -> Type:
        return float

    def __ch_realize__(self) -> object:
        return context_statespace().find_model_value(self.var).__float__()  # type: ignore

    def __repr__(self):
        return context_statespace().find_model_value(self.var).__repr__()

    def __hash__(self):
        return context_statespace().find_model_value(self.var).__hash__()

    def __bool__(self):
        with NoTracing():
            return SymbolicBool(
                smt.distinct(self.var, self._smt_promote_literal(0.0))
            ).__bool__()

    def __float__(self):
        with NoTracing():
            return self.__ch_realize__()

    def __complex__(self):
        with NoTracing():
            return complex(self.__float__())

    def hex(self) -> str:
        return realize(self).hex()

    def __round__(self, ndigits=None):
        if ndigits is None:
            return self._round_to_int()
        if not isinstance(ndigits, int):
            raise TypeError(
                f"'{name_of_type(type(ndigits))}' object cannot be interpreted as an integer"
            )
        ndigits = realize(ndigits)
        if not isfinite(self) or ndigits > _ROUND_NDIGITS_MAX:
            return self
        if ndigits < _ROUND_NDIGITS_MIN:
            return 0.0 * self
        return self._round_to_ndigits(ndigits)

    def _round_to_int(self) -> int:
        raise NotImplementedError

    def _round_to_ndigits(self, ndigits: int) -> "SymbolicFloat":
        """Round a finite float to `ndigits` decimal digits, half to even."""
        raise NotImplementedError


_ROUND_NDIGITS_MAX = int((sys.float_info.mant_dig - sys.float_info.min_exp) * 0.30103)
_ROUND_NDIGITS_MIN = -int((sys.float_info.max_exp + 1) * 0.30103)


_PRECISE_IEEE_FLOAT_SORT = {
    11: smt.float16_sort,
    24: smt.float32_sort,
    53: smt.float64_sort,
}[sys.float_info.mant_dig]

_INT_TO_FLOAT_OVERFLOW_BOUNDARY = 2**1024 - 2**970
_SMT_REAL_FLOAT_MAX = smt.real_val(int(sys.float_info.max))

_FLOAT_SIGNIFICAND_BITS = sys.float_info.mant_dig - 1
_FLOAT_EXPONENT_BITS = (2 * sys.float_info.max_exp - 1).bit_length()
_FLOAT_WIDTH = 1 + _FLOAT_EXPONENT_BITS + _FLOAT_SIGNIFICAND_BITS
_FLOAT_MIN_EXPONENT = sys.float_info.min_exp - sys.float_info.mant_dig


class FloatParts(NamedTuple):
    """
    A finite float: `-1**negative * significand * 2**exponent`.

    `significand` is a bit-vector term of `sys.float_info.mant_dig` bits.
    """

    negative: bool
    exponent: int
    significand: smt.ExprRef


@assert_tracing(False)
def _fp_decompose(space: StateSpace, var: smt.ExprRef) -> FloatParts:
    """Split finite float term `var` into parts; realizes its sign and exponent."""
    pattern = smt.fp_to_ieee_bv(var)
    sign_and_exponent: int = space.find_model_value(
        smt.ubv_to_int(
            smt.bv_extract(pattern, _FLOAT_WIDTH - 1, _FLOAT_SIGNIFICAND_BITS)
        )
    )
    biased_exponent = sign_and_exponent & ((1 << _FLOAT_EXPONENT_BITS) - 1)
    hidden_bit = int(biased_exponent != 0)
    return FloatParts(
        negative=bool(sign_and_exponent >> _FLOAT_EXPONENT_BITS),
        exponent=max(biased_exponent, 1) - 1 + _FLOAT_MIN_EXPONENT,
        significand=smt.bv_concat(
            smt.bv_val(hidden_bit, 1),
            smt.bv_extract(pattern, _FLOAT_SIGNIFICAND_BITS - 1, 0),
        ),
    )


_MAX_EXACT_FLOAT_POWER_OF_TEN = max(
    k for k in range(sys.float_info.max_10_exp) if 5**k < 2**sys.float_info.mant_dig
)


@assert_tracing(False)
def _fp_round_to_ndigits(
    space: StateSpace, var: smt.ExprRef, ndigits: int
) -> smt.ExprRef:
    """
    Finite float term `var` rounded to `ndigits` decimal digits like CPython:
    exactly, half to even, then to the nearest float.

    Requires `0 < abs(ndigits) <= _MAX_EXACT_FLOAT_POWER_OF_TEN`. Forks on whether
    the scaled value is near a tie.
    """
    sort = _PRECISE_IEEE_FLOAT_SORT

    def val(value: float) -> smt.ExprRef:
        return smt.fp_val(value, sort)

    rne = smt.RNE
    power = val(10.0 ** abs(ndigits))
    if ndigits > 0:
        scaled = smt.fp_mul(rne, var, power)
    else:
        scaled = smt.fp_div(rne, var, power)
    nearest = smt.fp_round_to_integral(rne, scaled)
    offset = smt.fp_sub(rne, scaled, nearest)
    abs_scaled = smt.fp_abs(scaled)
    near_tie = smt.or_(
        smt.fp_eq(smt.fp_abs(offset), val(0.5)),
        smt.not_(smt.fp_lt(abs_scaled, val(2.0**_FLOAT_SIGNIFICAND_BITS))),
    )
    digits = nearest
    if space.smt_fork(near_tie, desc="round_near_tie", probability_true=0.1):
        # `scaled` is inexact; the exact value is `scaled + error` (n > 0) or
        # `scaled + error / power` (n < 0).
        if ndigits > 0:
            error = smt.fp_fma(rne, var, power, smt.fp_neg(scaled))
            half = val(0.5)
        else:
            error = smt.fp_fma(rne, smt.fp_neg(scaled), power, var)
            half = val(0.5 * 10.0**-ndigits)
        half_nearest = smt.fp_mul(rne, nearest, val(0.5))
        nearest_is_odd = smt.not_(
            smt.fp_eq(smt.fp_round_to_integral(rne, half_nearest), half_nearest)
        )
        rounds_up = smt.or_(
            smt.and_(smt.fp_eq(offset, val(0.5)), smt.fp_gt(error, val(0.0))),
            smt.and_(smt.fp_is_zero(offset), smt.fp_eq(error, half), nearest_is_odd),
        )
        rounds_down = smt.or_(
            smt.and_(smt.fp_eq(offset, val(-0.5)), smt.fp_lt(error, val(0.0))),
            smt.and_(
                smt.fp_is_zero(offset),
                smt.fp_eq(error, smt.fp_neg(half)),
                nearest_is_odd,
            ),
        )
        digits = smt.ite(
            rounds_up,
            smt.fp_add(rne, nearest, val(1.0)),
            smt.ite(rounds_down, smt.fp_sub(rne, nearest, val(1.0)), digits),
        )
    if ndigits > 0:
        rounded = smt.fp_div(rne, digits, power)
    else:
        rounded = smt.fp_mul(rne, digits, power)
    # Beyond 2**53, rounding moves the value by less than half of var's precision.
    unchanged = smt.not_(smt.fp_lt(abs_scaled, val(2.0**sys.float_info.mant_dig)))
    return smt.ite(unchanged, var, rounded)


class PreciseIeeeSymbolicFloat(SymbolicFloat):
    _smt_eq_matches_python_eq = False
    _smt_binops = {
        ops.eq: smt.fp_eq,
        ops.ne: smt.fp_neq,
        ops.lt: smt.fp_lt,
        ops.le: smt.fp_le,
        ops.gt: smt.fp_gt,
        ops.ge: smt.fp_ge,
        ops.add: functools.partial(smt.fp_add, smt.RNE),
        ops.sub: functools.partial(smt.fp_sub, smt.RNE),
        ops.mul: functools.partial(smt.fp_mul, smt.RNE),
        ops.truediv: functools.partial(smt.fp_div, smt.RNE),
    }
    _smt_unary_ops = {ops.neg: smt.fp_neg, ops.abs: smt.fp_abs}

    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type = float):
        if not isinstance(smtvar, str) and not smt.has_fp_sort(smtvar):
            raise CrossHairInternal(
                f"non-float SMT value ({name_of_type(type(smtvar))}) given to PreciseIeeeSymbolicFloat"
            )
        SymbolicValue.__init__(self, smtvar, typ)

    @classmethod
    def _ch_smt_sort(cls) -> smt.SortRef:
        return _PRECISE_IEEE_FLOAT_SORT

    @classmethod
    def _smt_promote_literal(cls, literal) -> Optional[smt.ExprRef]:
        if isinstance(literal, float):
            return smt.fp_val(literal, cls._ch_smt_sort())
        return None

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        if isinstance(other_value, float) and isnan(other_value):
            return None
        coerced = type(self)._coerce_to_smt_sort(other_value)
        return None if coerced is None else smt.fp_eq(self.var, coerced)

    def _smt_for_unification(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_unification`"""
        if not isinstance(other_value, float):
            return self._smt_for_python_eq(other_value)
        return smt.eq(self.var, smt.fp_val(other_value, self._ch_smt_sort()))

    def __bool__(self):
        with NoTracing():
            return not SymbolicBool(smt.fp_is_zero(self.var))

    def __int__(self):
        with NoTracing():
            return self._to_int(smt.RTZ)

    def _round_to_int(self) -> int:
        with NoTracing():
            return self._to_int(smt.RNE)  # type: ignore

    def _round_to_ndigits(self, ndigits: int) -> "SymbolicFloat":
        if ndigits == 0:
            with NoTracing():
                rounded = smt.fp_round_to_integral(smt.RNE, self.var)
                return PreciseIeeeSymbolicFloat(rounded)
        if abs(ndigits) > _MAX_EXACT_FLOAT_POWER_OF_TEN:
            return round(realize(self), ndigits)  # type: ignore
        with NoTracing():
            rounded = _fp_round_to_ndigits(context_statespace(), self.var, ndigits)
            return PreciseIeeeSymbolicFloat(rounded)

    @assert_tracing(False)
    def _to_int(self, rounding_mode: smt.ExprRef) -> "SymbolicInt":
        """Round to an integer, raising like ``int(float)`` on non-finite values."""
        space = context_statespace()
        if space.smt_fork(smt.fp_is_infinite(self.var)):
            raise OverflowError("cannot convert float infinity to integer")
        if space.smt_fork(smt.fp_is_nan(self.var)):
            raise ValueError("cannot convert float NaN to integer")
        rounded = smt.fp_round_to_integral(rounding_mode, self.var)
        return SymbolicInt(smt.to_int(smt.fp_to_real(rounded)))

    def __floor__(self):
        with NoTracing():
            return self._to_int(smt.RTN)

    def __ceil__(self):
        with NoTracing():
            return self._to_int(smt.RTP)

    def __trunc__(self):
        with NoTracing():
            return self._to_int(smt.RTZ)

    def as_integer_ratio(self) -> Tuple[Integral, Integral]:
        with NoTracing():
            space = context_statespace()
            if space.smt_fork(smt.fp_is_infinite(self.var)):
                raise OverflowError("cannot convert Infinity to integer ratio")
            if space.smt_fork(smt.fp_is_nan(self.var)):
                raise ValueError("cannot convert NaN to integer ratio")
            try:
                parts = _fp_decompose(space, self.var)
            except CrosshairUnsupported:
                return realize(self).as_integer_ratio()
            significand, exponent = parts.significand, parts.exponent
            if exponent >= 0:
                numerator = smt.mul(
                    smt.ubv_to_int(significand), smt.int_val(2**exponent)
                )
                denominator = _SMT_INT_ONE
            else:
                # Cancel the factors of two that the significand and 2**exponent
                # share.
                if -exponent < sys.float_info.mant_dig:
                    numerator = smt.ubv_to_int(
                        smt.bv_extract(
                            significand, sys.float_info.mant_dig - 1, -exponent
                        )
                    )
                else:
                    numerator = _SMT_INT_ZERO
                denominator = _SMT_INT_ONE
                for twos in reversed(range(min(-exponent, sys.float_info.mant_dig))):
                    has_twos = smt.eq(
                        smt.bv_extract(significand, twos, 0),
                        smt.bv_val(2**twos, twos + 1),
                    )
                    remaining_bits = smt.bv_extract(
                        significand, sys.float_info.mant_dig - 1, twos
                    )
                    numerator = smt.ite(
                        has_twos, smt.ubv_to_int(remaining_bits), numerator
                    )
                    denominator = smt.ite(
                        has_twos, smt.int_val(2 ** (-exponent - twos)), denominator
                    )
            if parts.negative:
                numerator = smt.neg(numerator)
            return (SymbolicInt(numerator), SymbolicInt(denominator))  # type: ignore

    def is_integer(self) -> SymbolicBool:
        with NoTracing():
            rounded = smt.fp_round_to_integral(smt.RTZ, self.var)
            # Infinity rounds to itself; NaN never compares equal:
            return SymbolicBool(
                smt.and_(
                    smt.not_(smt.fp_is_infinite(self.var)),
                    smt.fp_eq(self.var, rounded),
                )
            )


_SMT_ONE_HALF = smt.real_val("1/2")


def _smt_real_round_half_even(var: smt.ExprRef) -> smt.ExprRef:
    """The integer nearest to real `var`, ties to even."""
    floor = smt.to_int(var)
    floor_is_even = smt.eq(smt.mod(floor, _SMT_INT_TWO), _SMT_INT_ZERO)
    return smt.ite(
        smt.distinct(var, smt.add(smt.to_real(floor), _SMT_ONE_HALF)),
        smt.to_int(smt.add(var, _SMT_ONE_HALF)),
        smt.ite(floor_is_even, floor, smt.add(floor, _SMT_INT_ONE)),
    )


def _smt_real_round_to_ndigits(var: smt.ExprRef, ndigits: int) -> smt.ExprRef:
    """Real `var` rounded to `ndigits` decimal digits, ties to even."""
    scale = smt.real_val(Fraction(10) ** ndigits)
    scaled = _smt_real_round_half_even(smt.mul(var, scale))
    return smt.real_div(smt.to_real(scaled), scale)


def _smt_real_trunc(var: smt.ExprRef) -> smt.ExprRef:
    return smt.ite(
        smt.ge(var, _SMT_REAL_ZERO),
        smt.to_int(var),
        smt.neg(smt.to_int(smt.neg(var))),
    )


class RealBasedSymbolicFloat(SymbolicFloat):
    _smt_binops = {
        **_SMT_ORDERED_COMPARISONS,
        ops.add: smt.add,
        ops.sub: smt.sub,
        ops.mul: smt.mul,
        ops.truediv: smt.real_div,
    }
    _smt_unary_ops = {ops.neg: smt.neg, ops.abs: smt.abs_}

    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type = float):
        assert typ is float, (
            f"RealBasedSymbolicFloat with unexpected python type ({type(typ)})"
        )
        context_statespace().mark_approximate()
        SymbolicValue.__init__(self, smtvar, typ)

    @classmethod
    def _ch_smt_sort(cls) -> smt.SortRef:
        return smt.real_sort

    def __init_var__(self, typ, varname):
        var = super().__init_var__(typ, varname)
        space = context_statespace()
        space.add(smt.le(smt.neg(_SMT_REAL_FLOAT_MAX), var))
        space.add(smt.le(var, _SMT_REAL_FLOAT_MAX))
        return var

    @classmethod
    def _smt_promote_literal(cls, literal) -> Optional[smt.ExprRef]:
        if isinstance(literal, float) and isfinite(literal):
            return smt.real_val(literal)
        return None

    def __int__(self):
        with NoTracing():
            return SymbolicInt(_smt_real_trunc(self.var))

    def _round_to_int(self) -> int:
        with NoTracing():
            return SymbolicInt(_smt_real_round_half_even(self.var))  # type: ignore

    def _round_to_ndigits(self, ndigits: int) -> "SymbolicFloat":
        with NoTracing():
            rounded = _smt_real_round_to_ndigits(self.var, ndigits)
            return RealBasedSymbolicFloat(rounded)

    def __floor__(self):
        with NoTracing():
            return SymbolicInt(smt.to_int(self.var))

    def __ceil__(self):
        with NoTracing():
            var, floor = self.var, smt.to_int(self.var)
            return SymbolicInt(
                smt.ite(
                    smt.eq(var, smt.to_real(floor)), floor, smt.add(floor, _SMT_INT_ONE)
                )
            )

    def __trunc__(self):
        with NoTracing():
            return SymbolicInt(_smt_real_trunc(self.var))

    def as_integer_ratio(self) -> Tuple[Integral, Integral]:
        with NoTracing():
            space = context_statespace()
            numerator = SymbolicInt("numerator" + space.uniq())
            denominator = SymbolicInt("denominator" + space.uniq())
            space.add(smt.gt(denominator.var, _SMT_INT_ZERO))
            space.add(
                smt.eq(
                    smt.to_real(numerator.var),
                    smt.mul(smt.to_real(denominator.var), self.var),
                )
            )

        # There are many valid integer ratios to return. Experimentally, both
        # z3 and CPython tend to pick the same ones. But verify this, while
        # deferring materialization:
        def ratio_is_chosen_by_cpython() -> bool:
            return realize(self).as_integer_ratio() == (numerator, denominator)

        space.defer_assumption(
            "float.as_integer_ratio gets the right ratio", ratio_is_chosen_by_cpython
        )
        return (numerator, denominator)

    def is_integer(self) -> SymbolicBool:
        with NoTracing():
            return SymbolicBool(smt.is_int(self.var))


class ArraySplit(NamedTuple):
    """An SMT array, as one key and the array without that key."""

    key: smt.ExprRef
    remaining: smt.ExprRef


class ArraySplits:
    """The recorded split of each SMT array, by array term."""

    def __init__(self, *a) -> None:
        self._splits: Dict[int, ArraySplit] = {}

    def get(self, array: smt.ExprRef) -> Optional[ArraySplit]:
        return self._splits.get(smt.term_id(array))

    def record(self, array: smt.ExprRef, split: ArraySplit) -> None:
        self._splits[smt.term_id(array)] = split


def smt_eq_agrees_with_python_eq(*ch_types: Type[AtomicSymbolicValue]) -> bool:
    """Whether SMT equality over values of each of `ch_types` agrees with Python's `==`."""
    return all(ch_type._smt_eq_matches_python_eq for ch_type in ch_types)


@assert_tracing(False)
def symbolic_python_eq(value: object, other: object) -> Optional["SymbolicBool"]:
    """`value == other` as a SymbolicBool, or None when it has no SMT form."""
    expr = smt_for_python_eq(value, other)
    return None if expr is None else SymbolicBool(expr)


class SymbolicDictOrSet(SymbolicValue):
    """
    TODO: Ordering is a challenging issue here.
    Modern pythons have in-order iteration for dictionaries but not sets.
    """

    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type):
        self.key_pytype = normalize_pytype(type_arg_of(typ, 0))
        space = context_statespace()
        ch_type = space.extra(ModelingDirector).get(self.key_pytype)
        if ch_type:
            self.ch_key_type: Optional[Type[AtomicSymbolicValue]] = ch_type
            self.smt_key_sort = self.ch_key_type._ch_smt_sort()
        else:
            self.ch_key_type = None
            self.smt_key_sort = HeapRef
            self.heap = space.heap
        SymbolicValue.__init__(self, smtvar, typ)
        space.add(smt.ge(self._len(), _SMT_INT_ZERO))

    def __ch_realize__(self):
        return origin_of(self.python_type)(self)

    def _arr(self):
        return self.var[0]

    def _len(self):
        return self.var[1]

    def __len__(self):
        with NoTracing():
            return SymbolicInt(self._len())

    def __bool__(self):
        with NoTracing():
            return SymbolicBool(smt.distinct(self._len(), _SMT_INT_ZERO)).__bool__()


#
# Symbolic-making helpers
#


def make_union_choice(creator: SymbolicFactory, *pytypes):
    for typ, probability_true in with_uniform_probabilities(pytypes)[:-1]:
        if creator.space.smt_fork(
            probability_true=probability_true,
            desc=f"{creator.varname}_is_{smtlib_typename(typ)}",
        ):
            return creator(typ)
    return creator(pytypes[-1])


def make_literal_choice(creator: SymbolicFactory, *values: object) -> object:
    if not values:
        raise CrosshairUnsupported("Literal without values")
    return proxy_for_one_of(values, creator.varname)


def make_concrete_or_symbolic(typ: type):
    def make(creator: SymbolicFactory, *type_args):
        nonlocal typ
        space = context_statespace()
        varname, pytype = creator.varname, creator.pytype
        ret = typ(creator.varname, pytype)

        premature_stats, symbolic_stats = space.stats_lookahead()
        bad_iters = (
            # SMT unknowns, unsupported, timeouts:
            symbolic_stats[VerificationStatus.UNKNOWN]
            +
            # Or, we ended up realizing this var anyway:
            symbolic_stats[f"realize_{varname}"]
        )
        bad_pct = bad_iters / (symbolic_stats.iterations + 10)
        symbolic_probability = (
            1.0 - (bad_pct * 0.8) if creator.allow_premature_realization else 1.0
        )
        if space.fork_parallel(
            false_probability=symbolic_probability, desc=f"premature realize {varname}"
        ):
            debug(
                f"Prematurely realizing",
                pytype,
                f"value (~{1.0 - symbolic_probability:.1%} chance)",
            )
            ret = realize(ret)
        return ret

    return make


@assert_tracing(False)
def make_float(varname: str, pytype: Type):
    if os.environ.get("CROSSHAIR_ONLY_FINITE_FLOATS") == "1":
        warnings.warn(
            "Support for CROSSHAIR_ONLY_FINITE_FLOATS will be removed in CrossHair v0.0.75",
            FutureWarning,
        )
        return RealBasedSymbolicFloat(varname, pytype)
    space = context_statespace()
    chosen_typ = space.extra(ModelingDirector).choose(float)
    if chosen_typ is RealBasedSymbolicFloat:
        if space.smt_fork(desc=f"{varname}_isfinite", probability_true=0.8):
            return RealBasedSymbolicFloat(varname, pytype)
        if space.smt_fork(desc=f"{varname}_isnan", probability_true=0.5):
            return nan
        if space.smt_fork(desc=f"{varname}_neginf", probability_true=0.25):
            return -inf
        return inf
    else:
        return chosen_typ(varname, pytype)


def make_raiser(exc, *a) -> Callable:
    def do_raise(*ra, **rkw) -> NoReturn:
        raise exc(*a)

    return do_raise


#
# Function Patches
#


def fork_on_useful_attr_names(obj: object, name: "AnySymbolicStr") -> None:
    # This function appears to do nothing at all! However, it exists to
    # force a symbolic string into useful candidate states.
    obj = realize(obj)
    for key in reversed(dir(obj)):
        # We use reverse() above to handle __dunder__ methods last.
        with ResumedTracing():
            # Double negative to make the comparison more likely to succeed:
            if not smt_not(name == key):
                return


def _ascii(obj: object, /) -> str:
    text = repr(obj)
    with NoTracing():
        return realize(text).encode("ascii", "backslashreplace").decode("ascii")


def _fold_all(items: Iterable, may_read_ahead: bool) -> Union[SymbolicBool, bool]:
    with NoTracing():
        # a lazy accumulation of symbolic expressions:
        smt_prefix: List[smt.ExprRef] = []
        space = context_statespace()
        for item in tracing_iter(items):
            if not isinstance(item, (CrossHairValue, bool)):
                # Discharge accumulated SMT clauses, because we don't know whether
                # our evaluation of `item.__bool__()` will raise an exception.
                if smt_prefix:
                    if not space.smt_fork(smt.and_(*smt_prefix)):
                        return False
                    smt_prefix.clear()
            if not isinstance(item, (SymbolicBool, bool)):
                with ResumedTracing():
                    item = bool(item)
            if isinstance(item, SymbolicBool):
                if may_read_ahead:
                    smt_prefix.append(item.var)
                elif not space.smt_fork(item.var):
                    return False
            elif not item:
                return False
        if not smt_prefix:
            return True
        return SymbolicBool(smt.and_(*smt_prefix))


def _fold_any(items: Iterable, may_read_ahead: bool) -> Union[SymbolicBool, bool]:
    with NoTracing():
        # a lazy accumulation of symbolic expressions:
        smt_prefix: List[smt.ExprRef] = []
        space = context_statespace()
        for item in tracing_iter(items):
            if not isinstance(item, (CrossHairValue, bool)):
                # Discharge accumulated SMT clauses, because we don't know whether
                # our evaluation of `item.__bool__()` will raise an exception.
                if smt_prefix:
                    if space.smt_fork(smt.or_(*smt_prefix)):
                        return True
                    smt_prefix.clear()
            if not isinstance(item, (SymbolicBool, bool)):
                with ResumedTracing():
                    item = bool(item)
            if isinstance(item, SymbolicBool):
                if may_read_ahead:
                    smt_prefix.append(item.var)
                elif space.smt_fork(item.var):
                    return True
            elif item:
                return True
        if not smt_prefix:
            return False
        return SymbolicBool(smt.or_(*smt_prefix))


def _is_list_or_tuple(items: object) -> bool:
    with NoTracing():
        return python_type(items) in (list, tuple)


def _all(items: Iterable) -> Union[SymbolicBool, bool]:
    return _fold_all(items, may_read_ahead=_is_list_or_tuple(items))


def _any(items: Iterable) -> Union[SymbolicBool, bool]:
    return _fold_any(items, may_read_ahead=_is_list_or_tuple(items))


_bin = with_realized_args(bin)


_callable = with_realized_args(callable)


def _eval_namespaces(_globals, _locals) -> Tuple[Any, Any]:
    # This is fragile: consider detecting _crosshair_wrapper(s):
    calling_frame = sys._getframe(2)
    _globals, _locals = realize(_globals), realize(_locals)
    if _locals is None:
        _locals = calling_frame.f_locals if _globals is None else _globals
    if _globals is None:
        _globals = calling_frame.f_globals
    return _globals, _locals


if sys.version_info >= (3, 13):

    def _eval(expr: str, /, globals=None, locals=None) -> object:
        return eval(realize(expr), *_eval_namespaces(globals, locals))

else:

    def _eval(expr: str, _globals=None, _locals=None, /) -> object:
        return eval(realize(expr), *_eval_namespaces(_globals, _locals))


if sys.version_info >= (3, 13):

    def _exec_namespaces(globals: Any = None, locals: Any = None) -> Tuple[Any, Any]:
        return globals, locals

else:

    def _exec_namespaces(globals: Any = None, locals: Any = None, /) -> Tuple[Any, Any]:
        return globals, locals


def _exec(source: Any, /, *args: Any, **kwargs: Any) -> None:
    closure = {"closure": kwargs.pop("closure")} if "closure" in kwargs else {}
    globals, locals = _exec_namespaces(*args, **kwargs)
    source = realize(source)
    if globals is None:
        frame = sys._getframe(1)
        globals = frame.f_globals
        if locals is None:
            locals = frame.f_locals
            if sys.version_info >= (3, 13) and frame.f_code.co_flags & CO_OPTIMIZED:
                with NoTracing():
                    locals = dict(locals)
    with NoTracing():
        needs_real_globals = isinstance(globals, MapBase)
    if not needs_real_globals:
        exec(source, globals, locals, **closure)
        return
    before = to_builtin_dict(globals)
    real_globals = before.copy()
    try:
        exec(
            source,
            real_globals,
            real_globals if locals is globals else locals,
            **closure,
        )
    finally:
        for key in before.keys() - real_globals.keys():
            del globals[key]
        for key, value in real_globals.items():
            if key not in before or before[key] is not value:
                globals[key] = value


def _compile(*args, **kwargs):
    # compile() rejects a symbolic source outright; realize before compiling.
    with NoTracing():
        return compile(*deep_realize(args), **deep_realize(kwargs))


def _getattr(obj: object, name: str, default=_MISSING) -> object:
    with NoTracing():
        if isinstance(name, AnySymbolicStr):
            fork_on_useful_attr_names(obj, name)  # type: ignore
            name = realize(name)
    if default is _MISSING:
        return getattr(obj, name)
    else:
        return getattr(obj, name, default)


def _hasattr(obj: object, name: str) -> bool:
    with NoTracing():
        if isinstance(name, AnySymbolicStr):
            fork_on_useful_attr_names(obj, name)  # type: ignore
            name = realize(name)
    return hasattr(obj, name)


def _hash(obj: Hashable) -> int:
    """
    post[]: smt_and(-2**63 <= _, _ < 2**63)
    """
    # Skip the built-in hash if possible, because it requires the output
    # to be a native int.
    with NoTracing():
        if not is_hashable(obj):
            return hash(obj)  # error in the native way
        probing = context_statespace().extra(HashProbing).depth > 0
    if probing:
        return hashing.probing_hash(obj)
    return invoke_dunder(obj, "__hash__")


_ORD_OF_ZERO = ord("0")


@assert_tracing(True)
def _int_from_dunder(val: object) -> object:
    """
    Convert to a possibly symbolic int with a Python-level `__int__` or `__index__`.

    Returns _MISSING if `val` has no such method.
    """
    with NoTracing():
        method_name = "__int__"
        method = lookup_dunder(type(val), method_name)
        if method is _MISSING:
            method_name = "__index__"
            method = lookup_dunder(type(val), method_name)
        if method is _MISSING or method is None or _is_unpatched_native_method(method):
            return _MISSING
    result = invoke_dunder(val, method_name)
    with NoTracing():
        if isinstance(result, SymbolicBool):
            with ResumedTracing():
                return result.__int__()
        if isinstance(result, SymbolicInt):
            return result
        result = realize(result)
        if isinstance(result, int):
            return int.__int__(result)
        raise TypeError(
            f"{method_name} returned non-int (type {name_of_type(type(result))})"
        )


def _int(val: Any = 0, base=_MISSING):
    with NoTracing():
        if isinstance(val, SymbolicInt):
            if base is not _MISSING:
                raise TypeError("int() can't convert non-string with explicit base")
            return val
        if isinstance(val, AnySymbolicStr):
            with ResumedTracing():
                if base is _MISSING:
                    base = 10
                elif not hasattr(base, "__index__"):
                    raise TypeError(
                        f"{name_of_type(type(base))} object cannot be interpreted as an integer"
                    )
                if any([base < 2, base > 10, not val]):
                    # TODO: bses 11-36 are allowed, but require parsing the a-z and A-Z ranges.
                    # TODO: base can be 0, which means to interpret the string as a literal e.g. '0b100'
                    return int(realize(val), base=realize(base))
                ret = 0
                for ch in val:
                    ch_num = ord(ch) - _ORD_OF_ZERO
                    # Use `any()` to collapse symbolc conditions
                    if any((ch_num < 0, ch_num >= base)):
                        # TODO parse other digits with data from unicodedata.decimal()
                        return int(realize(val), base=realize(base))
                    else:
                        ret = (ret * base) + ch_num
                return ret
        elif isinstance(val, CrossHairValue):
            val = deep_realize(val)
            base = deep_realize(base)
        try_dunder = base is _MISSING and type(val) not in (int, str, float)

    if try_dunder:
        ret = _int_from_dunder(val)
        if ret is not _MISSING:
            return ret
    return int(val) if base is _MISSING else int(val, base=base)


_FLOAT_REGEX = re.compile(
    r"""
      (?P<posneg> (\+|\-|))
      (?P<intpart>(\d+))
      (\.(?P<fraction>\d*))?
""",
    re.VERBOSE | re.ASCII,
    # (ASCII because we only bother to handle the easy cases symbolically)
)
# TODO handle exponents: ((e|E)(\+|\-|) (\d+)(\.\d+)?)?
# TODO allow underscores (only in between digits)
# TODO handle special floats (nan, inf, -inf)
# TODO once regex is perfect, return ValueError directly, instead of realizing input
#      (this is important because realization impacts search heuristics)


def _filter(fn, *iters):
    # Wrap the `filter` callback in a pure Python lambda.
    # This de-optimization ensures that the callback can be intercepted.
    if fn is None:
        filterfn = lambda x: x
    else:
        filterfn = lambda x: fn(x)
    return filter(filterfn, *iters)


def _float(val=0.0):
    with NoTracing():
        if isinstance(val, SymbolicFloat):
            return val
        is_symbolic_str = isinstance(val, AnySymbolicStr)
        is_symbolic_int = isinstance(val, SymbolicInt)
    if is_symbolic_str:
        match = _FLOAT_REGEX.fullmatch(val)
        if match:
            int_digits = match.group("intpart")
            decimal_digits = match.group("fraction")
            if decimal_digits:
                denominator = realize(len(decimal_digits))
                ret = int(int_digits + decimal_digits) / (10**denominator)
            else:
                ret = _float(int(int_digits))
            if match.group("posneg") == "-":
                ret = -ret
            return ret
    elif is_symbolic_int:
        return val.__float__()
    return float(realize(val))


# Trick the system into believing that symbolic values are
# native types.
def _issubclass(subclass, superclass):
    with NoTracing():
        if not isinstance(subclass, (type, SymbolicType)):
            raise TypeError
        if isinstance(subclass, SymbolicType):
            if typing.get_origin(superclass) in (Union, types.UnionType):
                if (
                    sys.version_info < (3, 11)
                    and isinstance(superclass, types.UnionType)
                    and any(
                        isinstance(a, types.GenericAlias) for a in superclass.__args__
                    )
                ):
                    raise TypeError(
                        "issubclass() argument 2 cannot contain a parameterized generic"
                    )
                superclass = superclass.__args__
            elif not isinstance(superclass, (type, tuple, SymbolicType)):
                subclass = realize(subclass)
        if type(superclass) is tuple:
            for cur_super in superclass:
                if _issubclass(subclass, cur_super):
                    return True
            return False
        if isinstance(subclass, SymbolicType) or isinstance(superclass, SymbolicType):
            if isinstance(superclass, SymbolicType):
                method = superclass._is_superclass_of_
                if (
                    method(subclass)
                    if hasattr(method, "__self__")
                    else method(subclass, superclass)
                ):
                    return True
            if isinstance(subclass, SymbolicType):
                method = subclass._is_subclass_of_
                return (
                    method(superclass)
                    if hasattr(method, "__self__")
                    else method(subclass, superclass)
                )
            return False
    return issubclass(subclass, superclass)


def _isinstance(obj, types):
    with NoTracing():
        is_concrete = type(obj) is python_type(obj) and not _argument_is_symbolic(types)
    if is_concrete:
        return isinstance(obj, types)
    return _issubclass(type(obj), types)


# CPython's len() forces the return value to be a native integer.
# Avoid that requirement by making it only call __len__().
def _len(ls, /):
    length = invoke_dunder(ls, "__len__")
    if length is not _MISSING:
        return length
    if isinstance(ls, type):
        return len(realize(ls))
    raise TypeError(f"object of type '{name_of_type(type(ls))}' has no len()")


def _map(fn, *iters, **kw):
    # Wrap the `map` callback in a pure Python lambda.
    # This de-optimization ensures that the callback can be intercepted.
    return map(lambda *a: fn(*a), *iters, **kw)


def _pow(base, exp, mod=None):
    # TODO: we should be able to loosen this up a little.
    # TODO: move this into the __pow__ definitions. (different smt vars will have different needs)
    return pow(realize(base), realize(exp), realize(mod))


def _print(*a: object, **kw: Any) -> None:
    # Realizing `file` may copy it, so pass it through as is.
    kw = {k: v if k == "file" else realize(v) for k, v in kw.items()}
    print(*[realize(str(x)) for x in a], **kw)


def _repr(obj: object) -> str:
    """
    post[]: True
    """
    # Skip the built-in repr if possible, because it requires the output
    # to be a native string:
    return invoke_text_dunder(obj, "__repr__")


def _setattr(obj: object, name: str, value: object) -> None:
    with NoTracing():
        if isinstance(obj, SymbolicValue):
            obj = realize(obj)
        if isinstance(name, AnySymbolicStr):
            fork_on_useful_attr_names(obj, name)
            name = realize(name)
    setattr(obj, name, value)


def _with_exception_self(native_method: Callable, impl: Callable) -> Callable:
    exc_type = native_method.__objclass__  # type: ignore

    def call_with_exception_self(self):
        if not isinstance(self, exc_type):
            return native_method(self)
        return impl(self)

    functools.update_wrapper(call_with_exception_self, native_method)
    return call_with_exception_self


def _base_exception_repr(self: BaseException) -> str:
    name = type(self).__name__
    args = self.args
    if len(args) == 1:
        return name + "(" + repr(args[0]) + ")"
    return name + repr(args)


def _base_exception_str(self: BaseException) -> str:
    args = self.args
    if len(args) == 0:
        return ""
    if len(args) == 1:
        return str(args[0])
    return str(args)


def _import_error_str(self: ImportError) -> str:
    msg = self.msg
    if type(msg) is str:
        return msg
    return _base_exception_str(self)


def _import_error_repr(self: ImportError) -> str:
    reduced = ImportError.__reduce__(self)
    state = reduced[2] if len(reduced) > 2 else None
    fields = [f for f in ("name", "path") if isinstance(state, dict) and f in state]
    base_repr = _base_exception_repr(self)
    if not fields:
        return base_repr
    parts = [base_repr[:-1]]
    if len(self.args) != 0:
        parts.append(", ")
    parts.append(", ".join(f + "=" + repr(getattr(self, f)) for f in fields))
    return "".join(parts) + ")"


def _key_error_str(self: KeyError) -> str:
    args = self.args
    if len(args) == 1:
        return repr(args[0])
    return _base_exception_str(self)


def _os_error_filename_message(prefix: str, filename: object, filename2: object) -> str:
    message = prefix + ": " + repr(filename)
    if filename2 is not None:
        message += " -> " + repr(filename2)
    return message


def _os_error_str(self: OSError) -> str:
    errno, strerror = self.errno, self.strerror
    filename, filename2 = self.filename, self.filename2
    # Constructing with 2-5 arguments sets errno and strerror (and with 4-5
    # arguments, winerror), even to None:
    arg_count = len(self.args)
    if sys.platform == "win32":
        winerror = self.winerror
        if winerror is not None or 4 <= arg_count <= 5:
            prefix = "[WinError " + str(winerror) + "] " + str(strerror)
            if filename is not None:
                return _os_error_filename_message(prefix, filename, filename2)
            if strerror is not None or 4 <= arg_count <= 5:
                return prefix
    prefix = "[Errno " + str(errno) + "] " + str(strerror)
    if filename is not None:
        return _os_error_filename_message(prefix, filename, filename2)
    if (errno is not None and strerror is not None) or 2 <= arg_count <= 5:
        return prefix
    return _base_exception_str(self)


_C_LONG_MAX = 2 ** (struct.calcsize("l") * 8 - 1) - 1


def _syntax_error_str(self: SyntaxError) -> str:
    msg = str(self.msg)
    filename, lineno = self.filename, self.lineno
    details = []
    if isinstance(filename, str):
        details.append(filename.rpartition(os.sep)[2])
    if type(lineno) is int:
        if not (-_C_LONG_MAX - 1 <= lineno <= _C_LONG_MAX):
            lineno = -1
        details.append("line " + str(lineno))
    if not details:
        return msg
    return msg + " (" + ", ".join(details) + ")"


# TODO: is this important? Feels like the builtin might do the same?
def _sorted(ls, /, *, key=None, reverse=False):
    ret = list(iter(ls))
    ret.sort(key=key, reverse=realize(reverse))
    return ret


# TODO: consider what to do here
# def sum(i: Iterable[_T]) -> Union[_T, int]:
#    '''
#    post[]: _ == 0 or len(i) > 0
#    '''
#    return sum(i)


def _class_args(
    name: str, bases: tuple, namespace: Any, caller_globals: dict
) -> Tuple[str, tuple, Any]:
    """
    Return the arguments for `type.__new__` (after the metaclass) from code with
    `caller_globals`.

    A mapping namespace becomes a builtin dict, with its keys and the values that
    `type.__new__` checks realized. `__module__` defaults to the `__name__` of
    `caller_globals`.
    """
    with NoTracing():
        is_mapping = isinstance(namespace, (dict, MapBase))
    if is_mapping:
        namespace = to_builtin_dict(namespace)
        with NoTracing():
            for key in ("__qualname__", "__slots__"):
                if key in namespace:
                    namespace[key] = deep_realize(namespace[key])
            if "__name__" in caller_globals:
                namespace.setdefault("__module__", caller_globals["__name__"])
    with NoTracing():
        return (realize(name), deep_realize(bases), namespace)


def _type(*a, **kw) -> type:
    with NoTracing():
        if len(a) == 1 and not kw:
            return python_type(a[0])
    if len(a) == 3:
        a = _class_args(*a, sys._getframe(1).f_globals)
    return type(*a, **kw)


def _type_new(*args: Any, **kwargs: Any) -> type:
    if len(args) == 4:
        metacls, name, bases, namespace = args
        caller_globals = sys._getframe(1).f_globals
        args = (metacls, *_class_args(name, bases, namespace, caller_globals))
    return type.__new__(*args, **kwargs)


def _function_type(
    code: CodeType, globals: dict, *args: Any, **kwargs: Any
) -> FunctionType:
    with NoTracing():
        is_symbolic = isinstance(globals, MapBase)
    if is_symbolic:
        globals = to_builtin_dict(globals)
    return FunctionType(code, globals, *args, **kwargs)


#
# Patches on builtin classes
#


#
# Registrations
#


def make_registrations():

    register_type(typing.Literal, make_literal_choice)
    if typing_extensions.Literal is not typing.Literal:
        register_type(typing_extensions.Literal, make_literal_choice)
    register_type(Union, make_union_choice)

    # Types modeled in the SMT solver:
    register_atomic_representations(bool, ((SymbolicBool, 1.0),))
    register_atomic_representations(int, ((SymbolicInt, 1.0),))
    register_atomic_representations(
        float, ((RealBasedSymbolicFloat, 0.98), (PreciseIeeeSymbolicFloat, 0.02))
    )

    register_type(NoneType, lambda *a: None)
    register_type(bool, make_concrete_or_symbolic(SymbolicBool))
    # register_type(int, make_concrete_or_symbolic(SymbolicInt))
    register_type(int, make_concrete_or_symbolic(SymbolicBoundedInt))
    register_type(float, make_concrete_or_symbolic(make_float))

    # Most types are not directly modeled in the solver, rather they are built
    # on top of the modeled types. Such types are enumerated here:

    # TODO: Need a symbolic version of complex (currently, this realizes immediately):
    register_type(complex, lambda p: complex(p(float, "_real"), p(float, "_imag")))
    register_type(
        slice,
        lambda p: slice(
            p(Optional[int], "_start"),
            p(Optional[int], "_stop"),
            p(Optional[int], "_step"),
        ),
    )
    register_type(
        NoReturn,
        make_raiser(IgnoreAttempt, "Attempted to short circuit a NoReturn function"),
    )  # type: ignore

    # AsyncContextManager, lambda p: p(contextlib.AbstractAsyncContextManager),
    # AsyncGenerator: ,
    # AsyncIterable,
    # AsyncIterator,
    # Awaitable,
    # Coroutine: (handled via typeshed)
    # Generator: (handled via typeshed)

    # re.Pattern and re.Match are registered in relib.py.

    # Text: (elsewhere - identical to str)
    # AnyStr,  (it's a type var)

    register_type(typing.BinaryIO, lambda p: io.BytesIO(realize(p(bytes))))
    register_type(typing.TextIO, lambda p: p(io.StringIO))
    # TODO: handle Any/AnyStr with a custom class that accepts str/bytes interchangably?:
    register_type(typing.IO, lambda p, t=Any: p(BinaryIO) if t is bytes else p(TextIO))

    register_type(SupportsAbs, lambda p: p(int))
    register_type(SupportsFloat, lambda p: p(float))
    register_type(SupportsInt, lambda p: p(int))
    register_type(SupportsRound, lambda p: p(float))
    register_type(SupportsBytes, lambda p: p(Buffer))
    register_type(SupportsComplex, lambda p: p(complex))

    # Patches

    register_patch(all, _all)
    register_patch(any, _any)
    register_patch(ascii, _ascii)
    register_patch(bin, _bin)
    register_patch(callable, _callable)
    register_patch(eval, _eval)
    register_patch(exec, _exec)
    register_patch(compile, _compile)
    register_patch(filter, _filter)
    register_patch(getattr, _getattr)
    register_patch(hasattr, _hasattr)
    register_patch(hash, _hash)
    register_patch(hex, with_realized_args(hex))
    register_patch(isinstance, _isinstance)
    register_patch(issubclass, _issubclass)
    register_patch(len, _len)
    register_patch(map, _map)
    register_patch(pow, _pow)
    register_patch(print, _print)
    register_patch(repr, _repr)
    register_patch(setattr, _setattr)
    register_patch(sorted, _sorted)
    register_patch(type, _type)
    register_patch(type.__new__, _type_new)
    register_patch(FunctionType, _function_type)

    # Patches on constructors
    register_patch(float, _float)
    register_patch(int, _int)

    # Patches on int
    register_patch(int.__repr__, with_checked_self(int, "__repr__"))
    register_patch(int.as_integer_ratio, with_checked_self(int, "as_integer_ratio"))
    register_patch(int.bit_count, with_checked_self(int, "bit_count"))
    register_patch(int.bit_length, with_checked_self(int, "bit_length"))
    register_patch(int.conjugate, with_checked_self(int, "conjugate"))
    if version_info >= (3, 12):
        register_patch(int.is_integer, with_checked_self(int, "is_integer"))
    register_patch(int.to_bytes, with_checked_self(int, "to_bytes"))

    # Patches on float
    register_patch(float.__repr__, with_checked_self(float, "__repr__"))
    register_patch(float.fromhex, with_realized_args(float.fromhex))
    register_patch(float.as_integer_ratio, with_checked_self(float, "as_integer_ratio"))
    register_patch(float.conjugate, with_checked_self(float, "conjugate"))
    register_patch(float.hex, with_checked_self(float, "hex"))
    register_patch(float.is_integer, with_checked_self(float, "is_integer"))

    # Patches on exceptions
    for exc_type, method_name, impl in [
        (BaseException, "__repr__", _base_exception_repr),
        (BaseException, "__str__", _base_exception_str),
        (AttributeError, "__str__", _base_exception_str),
        (NameError, "__str__", _base_exception_str),
        (ImportError, "__repr__", _import_error_repr),
        (ImportError, "__str__", _import_error_str),
        (KeyError, "__str__", _key_error_str),
        (OSError, "__str__", _os_error_str),
        (SyntaxError, "__str__", _syntax_error_str),
    ]:
        native_method = exc_type.__dict__.get(method_name)
        if native_method is not None:
            register_patch(native_method, _with_exception_self(native_method, impl))

    setup_binops()

    sequences.make_registrations()
    sets.make_registrations()
    mappings.make_registrations()
    strings.make_registrations()
    byteslike.make_registrations()
    objects.make_registrations()


# Submodules import from this module, so they are imported last.
from crosshair.libimpl.builtinslib import (
    byteslike,
    hashing,
    mappings,
    objects,
    sequences,
    sets,
    strings,
)
from crosshair.libimpl.builtinslib.byteslike import SymbolicBytes
from crosshair.libimpl.builtinslib.mappings import MapBase, to_builtin_dict
from crosshair.libimpl.builtinslib.objects import SymbolicObject, SymbolicType
from crosshair.libimpl.builtinslib.sequences import (
    SymbolicBoundedIntTuple as SymbolicBoundedIntTuple,  # used by hypothesis-crosshair
)
from crosshair.libimpl.builtinslib.strings import AnySymbolicStr
from crosshair.libimpl.builtinslib.strings import (
    LazyIntSymbolicStr as LazyIntSymbolicStr,  # used by hypothesis-crosshair
)
