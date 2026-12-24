import codecs
import collections
import copy
import enum
import functools
import io
import operator as ops
import os
import re
import string
import struct
import sys
import typing
import warnings
from abc import ABCMeta, abstractmethod
from array import array
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import zip_longest
from math import inf, isfinite, isinf, isnan, nan, nextafter
from numbers import Integral, Number, Real
from sys import maxunicode, version_info
from types import FunctionType, MethodDescriptorType, WrapperDescriptorType
from typing import (
    AbstractSet,
    Any,
    BinaryIO,
    Callable,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    List,
    MutableMapping,
    NamedTuple,
    NoReturn,
    Optional,
    Sequence,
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
from crosshair.abcstring import AbcString
from crosshair.copyext import CopyMode, deepcopyext, memoize_copy
from crosshair.core import (
    SymbolicFactory,
    deep_realize,
    iter_types,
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
    with_symbolic_self,
    with_uniform_probabilities,
)
from crosshair.objectproxy import ObjectProxy
from crosshair.simplestructs import (
    FrozenSetBase,
    LinearSet,
    SequenceConcatenation,
    ShellMutableMap,
    ShellMutableSequence,
    ShellMutableSet,
    ShellSequence,
    SimpleDict,
    SliceView,
    compose_slices,
    concatenate_sequences,
)
from crosshair.statespace import (
    HeapRef,
    StateSpace,
    SymbolicHeap,
    VerificationStatus,
    context_statespace,
    optional_context_statespace,
    prefer_true,
)
from crosshair.tracers import (
    NoTracing,
    ResumedTracing,
    Untracable,
    is_tracing,
    tracing_iter,
)
from crosshair.type_repo import PYTYPE_SORT, SymbolicTypeRepository
from crosshair.unicode_categories import (
    SmtFn,
    smt_casefold_1st,
    smt_casefold_2nd,
    smt_casefold_3rd,
    smt_casefold_changes,
    smt_casefold_has_2nd,
    smt_casefold_has_3rd,
    smt_is_alnum,
    smt_is_alpha,
    smt_is_ascii,
    smt_is_case_ignorable,
    smt_is_cased,
    smt_is_decimal,
    smt_is_digit,
    smt_is_lower,
    smt_is_newline,
    smt_is_numeric,
    smt_is_printable,
    smt_is_space,
    smt_is_title,
    smt_is_upper,
    smt_lower_1st,
    smt_lower_2nd,
    smt_lower_changes,
    smt_lower_has_2nd,
    smt_title_1st,
    smt_title_2nd,
    smt_title_3rd,
    smt_title_changes,
    smt_title_has_2nd,
    smt_title_has_3rd,
    smt_upper_1st,
    smt_upper_2nd,
    smt_upper_3rd,
    smt_upper_changes,
    smt_upper_has_2nd,
    smt_upper_has_3rd,
)
from crosshair.util import (
    ATOMIC_IMMUTABLE_TYPES,
    MAX_REALIZED_INT_BITS,
    CrossHairInternal,
    CrosshairUnsupported,
    CrossHairValue,
    EmulatesTypeAttributes,
    IdKeyedDict,
    IgnoreAttempt,
    UnknownSatisfiability,
    assert_tracing,
    ch_stack,
    debug,
    is_bytes_like,
    is_hashable,
    is_iterable,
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


_LIST_INDEX_START_DEFAULT = 0
_LIST_INDEX_STOP_DEFAULT = 9223372036854775807
_MISSING = _Missing.value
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
        result = copy.copy(self)
        if self.heap is not None:
            with NoTracing():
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
] = {}  # to be populated later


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
OpHandler = Union[_Missing, Callable[[BinFn, Number, Number], Number]]

_BIN_OPS: Dict[Tuple[BinFn, type, type], OpHandler] = {}
_BIN_OPS_SEARCH_ORDER: List[Tuple[BinFn, type, type, OpHandler]] = []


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


def setup_binop(fn: Callable[[BinFn, Number, Number], Number], reg_ops: Set[BinFn]):
    a, b = _binop_type_hints(fn)
    for a_type in a:
        for b_type in b:
            for op in reg_ops:
                _BIN_OPS_SEARCH_ORDER.append((op, a_type, b_type, fn))

                # Also, handle flipped comparisons transparently:
                ## (a >= b)   <==>   (b <= a)
                if op in (ops.ge, ops.gt, ops.le, ops.lt):

                    def flipped(o: BinFn, x: Number, y: Number) -> Number:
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
            quotient = smt.real_div(smt.to_real(smt_a), smt.to_real(smt_b))
            symbolic_type = space.extra(ModelingDirector).choose(float)
            if symbolic_type is RealBasedSymbolicFloat:
                return RealBasedSymbolicFloat(quotient)
            if symbolic_type is PreciseIeeeSymbolicFloat:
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

    def __lt__(self, other):
        return numeric_binop(ops.lt, self, other)

    def __gt__(self, other):
        return numeric_binop(ops.gt, self, other)

    def __le__(self, other):
        return numeric_binop(ops.le, self, other)

    def __ge__(self, other):
        return numeric_binop(ops.ge, self, other)

    def __eq__(self, other):
        return numeric_binop(ops.eq, self, other)

    def __ne__(self, other):
        return numeric_binop(ops.ne, self, other)

    def __add__(self, other):
        return numeric_binop(ops.add, self, other)

    def __radd__(self, other):
        return numeric_binop(ops.add, other, self)

    def __sub__(self, other):
        return numeric_binop(ops.sub, self, other)

    def __rsub__(self, other):
        return numeric_binop(ops.sub, other, self)

    def __mul__(self, other):
        return numeric_binop(ops.mul, self, other)

    def __rmul__(self, other):
        return numeric_binop(ops.mul, other, self)

    def __pow__(self, other, mod=None):
        if mod is not None:
            return pow(realize(self), realize(other), realize(mod))
        return numeric_binop(ops.pow, self, other)

    def __rpow__(self, other, mod=None):
        if mod is not None:
            return pow(other, realize(self), mod)
        return numeric_binop(ops.pow, other, self)

    def __lshift__(self, other):
        return numeric_binop(ops.lshift, self, other)

    def __rlshift__(self, other):
        return numeric_binop(ops.lshift, other, self)

    def __rshift__(self, other):
        return numeric_binop(ops.rshift, self, other)

    def __rrshift__(self, other):
        return numeric_binop(ops.rshift, other, self)

    def __and__(self, other):
        return numeric_binop(ops.and_, self, other)

    def __rand__(self, other):
        return numeric_binop(ops.and_, other, self)

    def __or__(self, other):
        return numeric_binop(ops.or_, self, other)

    def __ror__(self, other):
        return numeric_binop(ops.or_, other, self)

    def __xor__(self, other):
        return numeric_binop(ops.xor, self, other)

    def __rxor__(self, other):
        return numeric_binop(ops.xor, other, self)

    def __rtruediv__(self, other):
        return numeric_binop(ops.truediv, other, self)

    def __floordiv__(self, other):
        return numeric_binop(ops.floordiv, self, other)

    def __rfloordiv__(self, other):
        return numeric_binop(ops.floordiv, other, self)

    def __mod__(self, other):
        return numeric_binop(ops.mod, self, other)

    def __rmod__(self, other):
        return numeric_binop(ops.mod, other, self)

    def __divmod__(self, other):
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
            if self <= 0:
                return ""
            return other * realize(self)
        return numeric_binop(ops.mul, self, other)

    __rmul__ = __mul__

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
        with NoTracing():
            return SymbolicInt(smt.ite(self.var, smt.int_val(1), smt.int_val(0)))

    def __bool__(self) -> bool:
        return self.__ch_realize__()

    def __int__(self):
        with NoTracing():
            return SymbolicInt(smt.ite(self.var, smt.int_val(1), smt.int_val(0)))

    __floor__ = __ceil__ = __trunc__ = __int__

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
            symbolic_type = context_statespace().extra(ModelingDirector).choose(float)
            if symbolic_type is RealBasedSymbolicFloat:
                return RealBasedSymbolicFloat(smt.to_real(self.var))
            elif symbolic_type is PreciseIeeeSymbolicFloat:
                space = context_statespace()
                overflow_boundary = smt.int_val(_INT_TO_FLOAT_OVERFLOW_BOUNDARY)
                if space.smt_fork(
                    smt.or_(
                        smt.ge(self.var, overflow_boundary),
                        smt.le(self.var, smt.neg(overflow_boundary)),
                    )
                ):
                    raise OverflowError("int too large to convert to float")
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
            if isinstance(other, int):
                if self._ch_minimum is not None and other < self._ch_minimum:
                    return False
                if self._ch_maximum is not None and other > self._ch_maximum:
                    return True
            with ResumedTracing():
                ret = super().__lt__(other)
            if isinstance(other, int):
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
            if isinstance(other, int):
                if self._ch_maximum is not None and other > self._ch_maximum:
                    return False
                if self._ch_minimum is not None and other < self._ch_minimum:
                    return True
            with ResumedTracing():
                ret = super().__gt__(other)
            if isinstance(other, int):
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
        return self == self.__int__()
        # with NoTracing():
        #     return SymbolicBool(smt.is_int(self.var))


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


# TODO: rename to SymbolicImmutableMap (ShellMutableMap is the real symbolic `dict` class)
class SymbolicDict(SymbolicDictOrSet, collections.abc.Mapping):
    """An immutable symbolic dictionary."""

    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type):
        space = context_statespace()
        self.val_pytype = normalize_pytype(type_arg_of(typ, 1))
        val_ch_type = space.extra(ModelingDirector).get(self.val_pytype)
        if val_ch_type:
            self.ch_val_type: Optional[Type[AtomicSymbolicValue]] = val_ch_type
            self.smt_val_sort = self.ch_val_type._ch_smt_sort()
        else:
            self.ch_val_type = None
            self.smt_val_sort = HeapRef
            self.heap = space.heap
        SymbolicDictOrSet.__init__(self, smtvar, typ)
        arr_var = self._arr()
        len_var = self._len()
        maybe_val = possibly_missing(self.smt_val_sort)
        self.val_missing_checker = maybe_val.recognizers["missing"]
        self.val_constructor = maybe_val.constructors["present"]
        self.val_accessor = maybe_val.accessors["valueat"]
        self.empty = smt.const_array(
            self.smt_key_sort, smt.apply(maybe_val.constructors["missing"])
        )
        space.add(smt.eq(smt.eq(arr_var, self.empty), smt.eq(len_var, _SMT_INT_ZERO)))

        def dict_can_be_iterated():
            list(self.__iter__())
            return True

        space.defer_assumption(
            "dict iteration is consistent with items", dict_can_be_iterated
        )

    def __init_var__(self, typ, varname):
        assert typ == self.python_type
        arr_smt_sort = smt.array_sort(
            self.smt_key_sort, possibly_missing(self.smt_val_sort).sort
        )
        space = context_statespace()
        return (
            smt.const(varname + "_map" + space.uniq(), arr_smt_sort),
            smt.const(varname + "_len" + space.uniq(), smt.int_sort),
        )

    def _smt_for_python_eq(self, other_dict: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        ch_key_type, ch_val_type = self.ch_key_type, self.ch_val_type
        if (
            ch_key_type is None
            or ch_val_type is None
            or not smt_eq_agrees_with_python_eq(ch_key_type, ch_val_type)
        ):
            return None
        if isinstance(other_dict, SymbolicDict):
            if (other_dict.ch_key_type, other_dict.ch_val_type) != (
                ch_key_type,
                ch_val_type,
            ):
                return None
            (self_arr, self_len), (other_arr, other_len) = self.var, other_dict.var
            return smt.and_(smt.eq(self_len, other_len), smt.eq(self_arr, other_arr))
        if type(other_dict) is not dict:
            return None
        otherlen = len(other_dict)
        comparison_smt_array = self.empty
        for other_key, other_value in other_dict.items():
            other_key_smt = ch_key_type._coerce_to_smt_sort(other_key)
            other_value_smt = ch_val_type._coerce_to_smt_sort(other_value)
            if other_key_smt is None or other_value_smt is None:
                return None
            comparison_smt_array = smt.store(
                comparison_smt_array,
                other_key_smt,
                smt.apply(self.val_constructor, other_value_smt),
            )
        return smt.and_(
            smt.eq(self._len(), smt.int_val(otherlen)),
            smt.eq(comparison_smt_array, self._arr()),
        )

    def __eq__(self, other):
        with NoTracing():
            symbolic_eq = symbolic_python_eq(self, other)
        if symbolic_eq is not None:
            return symbolic_eq
        # Manually check equality. Drive the loop from the (likely) concrete value 'other':
        if not isinstance(other, collections.abc.Mapping):
            return False
        if len(self) != len(other):
            return False
        for k, v in other.items():
            self_v = self.get(k, _MISSING)
            if self_v is _MISSING or self[k] != v:
                return False
        return True

    def __repr__(self):
        return str(dict(self.items()))
        # TODO: symbolic repr; something like this?:
        # itemiter = self.items()
        # with NoTracing():
        #     return "{" + ", ".join(f"{repr(deep_realize(k))}: {repr(deep_realize(v))}" for k, v in tracing_iter(itemiter)) + "}"

    # TODO: __contains__ could be implemented without any path forks

    def __getitem__(self, k):
        with NoTracing():
            smt_key = None
            if self.ch_key_type:
                smt_key = self.ch_key_type._coerce_to_smt_sort(k)
            if smt_key is None:
                # TODO: this class isn't used with heap-able keys any more I think.
                # So, remove?
                if getattr(k, "__hash__", None) is None:
                    raise TypeError("unhashable type")
                for self_k in iter(self):
                    if self_k == k:
                        return self[self_k]
                raise KeyError
            possibly_missing = smt.select(self._arr(), smt_key)
            is_missing = smt.apply(self.val_missing_checker, possibly_missing)
            if SymbolicBool(is_missing).__bool__():
                raise KeyError
            if SymbolicBool(smt.eq(self._len(), _SMT_INT_ZERO)).__bool__():
                raise IgnoreAttempt("SymbolicDict in inconsistent state")
            return smt_to_ch_value(
                context_statespace(),
                self.heap,
                smt.apply(self.val_accessor, possibly_missing),
                self.val_pytype,
            )

    def __reversed__(self):
        return reversed(list(self))

    def __iter__(self):
        with NoTracing():
            arr_var, len_var = self.var
            space = context_statespace()
            splits = space.extra(ArraySplits)
            idx = 0
            key_sort = self.smt_key_sort
            arr_sort = smt.array_sort(
                key_sort, possibly_missing(self.smt_val_sort).sort
            )
            val_constructor = self.val_constructor
            val_sort = self.smt_val_sort
            is_missing = self.val_missing_checker
            while True:
                split = splits.get(arr_var)
                if split is None:
                    if not SymbolicBool(smt.gt(len_var, smt.int_val(idx))).__bool__():
                        break
                    if space.choose_possible(
                        smt.eq(arr_var, self.empty), probability_true=0.0
                    ):
                        raise IgnoreAttempt("SymbolicDict in inconsistent state")
                    k = smt.const("k" + str(idx) + space.uniq(), key_sort)
                    v = smt.const("v" + str(idx) + space.uniq(), val_sort)
                    remaining = smt.const(
                        "remaining" + str(idx) + space.uniq(), arr_sort
                    )
                    space.add(
                        smt.eq(
                            arr_var,
                            smt.store(remaining, k, smt.apply(val_constructor, v)),
                        )
                    )
                    space.add(smt.apply(is_missing, smt.select(remaining, k)))
                    split = ArraySplit(k, remaining)
                    splits.record(arr_var, split)
                idx += 1
                yieldval = smt_to_ch_value(space, self.heap, split.key, self.key_pytype)
                with ResumedTracing():
                    yield yieldval
                arr_var = split.remaining
            # In this conditional, we reconcile the parallel symbolic variables for
            # length and contents:
            if space.choose_possible(
                smt.distinct(arr_var, self.empty), probability_true=0.0
            ):
                raise IgnoreAttempt("SymbolicDict in inconsistent state")

    def copy(self):
        with NoTracing():
            return SymbolicDict(self.var, self.python_type)


class SymbolicFrozenSet(SymbolicDictOrSet, FrozenSetBase):
    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Type):
        if origin_of(typ) != frozenset:
            raise CrossHairInternal
        SymbolicDictOrSet.__init__(self, smtvar, typ)
        self.empty = smt.const_array(self.smt_key_sort, smt.false)
        space = context_statespace()
        space.add(
            smt.eq(smt.eq(self._arr(), self.empty), smt.eq(self._len(), _SMT_INT_ZERO))
        )
        space.defer_assumption("symbolic set is consistent", self._is_consistent)

    @assert_tracing(True)
    def _is_consistent(self) -> SymbolicBool:
        """
        Checks whether the set size is consistent with the SMT array size

        Realizes the size. (but not the values)
        """
        my_len = len(self)
        with NoTracing():
            target_len = 0
            space = context_statespace()
            comparison_smt_array = self.empty
            items = []
            while True:
                with ResumedTracing():
                    if target_len == my_len:
                        break
                item = smt.const(f"set_{target_len}_{space.uniq()}", self.smt_key_sort)
                items.append(item)
                comparison_smt_array = smt.store(comparison_smt_array, item, smt.true)
                target_len += 1
            if len(items) >= 2:
                space.add(smt.distinct(*items))
            return SymbolicBool(smt.eq(comparison_smt_array, self._arr()))

    def __ch_is_deeply_immutable__(self) -> bool:
        return True

    def __ch_realize__(self):
        return python_type(self)(map(realize, self))

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        ch_key_type = self.ch_key_type
        if ch_key_type is None or not smt_eq_agrees_with_python_eq(ch_key_type):
            return None
        if isinstance(other_value, SymbolicFrozenSet):
            if other_value.ch_key_type is not ch_key_type:
                return None
            (self_arr, self_len), (other_arr, other_len) = self.var, other_value.var
            return smt.and_(smt.eq(self_len, other_len), smt.eq(self_arr, other_arr))
        if type(other_value) not in (set, frozenset):
            return None
        otherlen = len(other_value)
        comparison_smt_array = self.empty
        for other_item in other_value:
            other_item_smt = ch_key_type._coerce_to_smt_sort(other_item)
            if other_item_smt is None:
                return None
            comparison_smt_array = smt.store(
                comparison_smt_array, other_item_smt, smt.true
            )
        return smt.and_(
            smt.eq(self._len(), smt.int_val(otherlen)),
            smt.eq(comparison_smt_array, self._arr()),
        )

    def __repr__(self):
        if self:
            return "frozenset({" + ", ".join(map(repr, self)) + "})"
        else:
            return "frozenset()"

    def __hash__(self):
        return deep_realize(self).__hash__()

    def __eq__(self, other):
        with NoTracing():
            symbolic_eq = symbolic_python_eq(self, other)
        if symbolic_eq is not None:
            return symbolic_eq
        if not isinstance(
            other, (set, frozenset, SymbolicFrozenSet, collections.abc.Set)
        ):
            return False
        # Manually check equality. Drive size from the (likely) concrete value 'other':
        if len(self) != len(other):
            return False
        # Then iterate on self (iteration will create a lot of good symbolic constraints):
        for item in self:
            # We iterate over other instead of just checking "if item in other:" because we
            # don't want to hash our symbolic item, which would materialize it.
            found = False
            for oitem in other:
                if item == oitem:
                    found = True
                    break
            if not found:
                return False
        return True

    def __init_var__(self, typ, varname):
        assert typ == self.python_type
        space = context_statespace()
        return (
            smt.const(
                varname + "_map" + space.uniq(),
                smt.array_sort(self.smt_key_sort, smt.bool_sort),
            ),
            smt.const(varname + "_len" + space.uniq(), smt.int_sort),
        )

    def __contains__(self, key):
        with NoTracing():
            if getattr(key, "__hash__", None) is None:
                raise TypeError("unhashable type")
            if self.ch_key_type:
                k = self.ch_key_type._coerce_to_smt_sort(key)
            else:
                k = None
            if k is not None:
                present = smt.select(self._arr(), k)
                return SymbolicBool(present)
        # Fall back to standard equality and iteration
        for self_item in self:
            if self_item == key:
                return True
        return False

    def __iter__(self):
        with NoTracing():
            arr_var, len_var = self.var
            space = context_statespace()
            splits = space.extra(ArraySplits)
            idx = 0
            key_sort = self.smt_key_sort
            arr_sort = smt.array_sort(key_sort, smt.bool_sort)
            keys_on_heap = key_sort == HeapRef
            already_yielded = []
            while True:
                split = splits.get(arr_var)
                if split is None:
                    if not SymbolicBool(smt.gt(len_var, smt.int_val(idx))).__bool__():
                        break
                    if space.choose_possible(
                        smt.eq(arr_var, self.empty), probability_true=0.0
                    ):
                        raise IgnoreAttempt("SymbolicFrozenSet in inconsistent state")
                    k = smt.const("k" + str(idx) + space.uniq(), key_sort)
                    remaining = smt.const(
                        "remaining" + str(idx) + space.uniq(), arr_sort
                    )
                    space.add(smt.eq(arr_var, smt.store(remaining, k, smt.true)))
                    # TODO: this seems like it won't work the same for heaprefs which can be distinct but equal:
                    space.add(smt.not_(smt.select(remaining, k)))
                    split = ArraySplit(k, remaining)
                    splits.record(arr_var, split)
                idx += 1
                ch_value = smt_to_ch_value(space, self.heap, split.key, self.key_pytype)
                with ResumedTracing():
                    if keys_on_heap:
                        # need to confirm that we do not yield two keys that are __eq__
                        for previous_value in already_yielded:
                            unequal = ch_value != previous_value
                            with NoTracing():
                                if not prefer_true(unequal):
                                    raise IgnoreAttempt("Duplicate items in set")
                        already_yielded.append(ch_value)
                    # NOTE: yield from within tracing/notracing context managers should
                    # be avoided. In the case of a NoTracing + ResumedTracing (only!),
                    # this work out, because it leaves the config stack as it left it,
                    # and, whenever __del__ runs, it also won't harm the config stack.
                    yield ch_value
                arr_var = split.remaining
            # In this conditional, we reconcile the parallel symbolic variables for length
            # and contents:
            if space.choose_possible(
                smt.distinct(arr_var, self.empty), probability_true=0.0
            ):
                raise IgnoreAttempt("SymbolicFrozenSet in inconsistent state")

    def _set_op(self, attr, other):
        # We need to check the type of other here, because builtin sets
        # do not accept iterable args (but the abc Set does)
        if isinstance(other, collections.abc.Set):
            return getattr(collections.abc.Set, attr)(self, other)
        else:
            raise TypeError

    # Hardwire some operations into abc methods
    # (SymbolicValue defaults these operations into
    # TypeErrors, but must appear first in the mro)
    def __ge__(self, other):
        return self._set_op("__ge__", other)

    def __gt__(self, other):
        return self._set_op("__gt__", other)

    def __le__(self, other):
        return self._set_op("__le__", other)

    def __lt__(self, other):
        return self._set_op("__lt__", other)

    def __and__(self, other):
        return self._set_op("__and__", other)

    __rand__ = __and__

    def __or__(self, other):
        return self._set_op("__or__", other)

    __ror__ = __or__

    def __xor__(self, other):
        return self._set_op("__xor__", other)

    __rxor__ = __xor__

    def __sub__(self, other):
        return self._set_op("__sub__", other)


def flip_slice_vs_bounded_len(
    i: Union[int, slice],
    bounded_len: SymbolicBoundedInt,
) -> Union[int, Tuple[int, int]]:
    def normalize_symbolic_index(idx: int) -> int:
        return idx if idx >= 0 else (bounded_len + idx)

    if isinstance(i, Integral):
        if any([i >= bounded_len, i < -bounded_len]):
            raise IndexError
        return normalize_symbolic_index(i)
    elif isinstance(i, slice):
        start, stop, step = (i.start, i.stop, i.step)
        for x in (start, stop, step):
            if (x is not None) and (not hasattr(x, "__index__")):
                raise TypeError(
                    "slice indices must be integers or None or have an __index__ method"
                )
        if i.start is None:
            start = 0
        else:
            start = normalize_symbolic_index(start)
        if i.stop is None:
            stop = bounded_len
        else:
            stop = normalize_symbolic_index(stop)
        return (start, stop)
    else:
        raise TypeError("indices must be integers or slices, not " + str(type(i)))


def clip_range_to_bounded_len(
    start: int,
    stop: int,
    bounded_len: SymbolicBoundedInt,
) -> Tuple[int, int]:
    if start < 0:
        start = 0
    elif bounded_len < start:
        start = bounded_len  # type: ignore
    if stop < 0:
        stop = 0
    elif bounded_len < stop:
        stop = bounded_len  # type: ignore
    return (start, stop)


def process_slice_vs_bounded_len(
    i: Union[int, slice],
    bounded_len: SymbolicBoundedInt,
) -> Union[int, Tuple[int, int]]:
    ret = flip_slice_vs_bounded_len(i, bounded_len)
    if isinstance(ret, tuple):
        start, stop = ret
        return clip_range_to_bounded_len(start, stop, bounded_len)
    return ret


class SymbolicSequence(SymbolicValue, collections.abc.Sequence):
    def __ch_realize__(self):
        return origin_of(self.python_type)(self)

    def __iter__(self):
        idx = 0
        while len(self) > idx:
            yield self[idx]
            idx += 1

    def __len__(self):
        with NoTracing():
            return SymbolicInt(smt.seq_len(self.var))

    def __bool__(self):
        with NoTracing():
            return SymbolicBool(smt.gt(smt.seq_len(self.var), _SMT_INT_ZERO)).__bool__()

    def __mul__(self, other):
        if not isinstance(other, int):
            raise TypeError("can't multiply by non-int")
        if other <= 0:
            return self[0:0]
        ret = self
        for idx in range(1, other):
            ret = self.__add__(ret)
        return ret

    def __rmul__(self, other):
        return self.__mul__(other)


class SymbolicArrayBasedUniformTuple(SymbolicSequence):
    def __init__(self, smtvar: Union[str, smt.ExprRef], typ: Any):
        if type(smtvar) == str:
            pass
        else:
            assert type(smtvar) is tuple, f"incorrect type {type(smtvar)}"
            assert len(smtvar) == 2

        self.val_pytype = normalize_pytype(type_arg_of(typ, 0))
        space = context_statespace()
        val_ch_type = space.extra(ModelingDirector).get(self.val_pytype)
        if val_ch_type:
            self.ch_item_type: Optional[Type[AtomicSymbolicValue]] = val_ch_type
            self.item_smt_sort = self.ch_item_type._ch_smt_sort()
        else:
            self.ch_item_type = None
            self.item_smt_sort = HeapRef
            self.heap = space.heap

        SymbolicValue.__init__(self, smtvar, typ)
        self._len_int = SymbolicBoundedInt(self._len(), int, minimum=0)

    def __init_var__(self, typ, varname):
        assert typ == self.python_type
        arr_smt_type = smt.array_sort(smt.int_sort, self.item_smt_sort)
        space = context_statespace()
        return (
            smt.const(varname + "_map" + space.uniq(), arr_smt_type),
            smt.const(varname + "_len" + space.uniq(), smt.int_sort),
        )

    def _arr(self):
        return self.var[0]

    def _len(self):
        return self.var[1]

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """
        See :func:`~crosshair.core.smt_for_python_eq`.

        Compares contents only: the operand may be any sequence type.
        """
        ch_item_type = self.ch_item_type
        if ch_item_type is None or not smt_eq_agrees_with_python_eq(ch_item_type):
            return None
        if isinstance(other_value, SymbolicArrayBasedUniformTuple):
            if other_value.ch_item_type is not ch_item_type:
                return None
            self_len = self._len()
            idx = smt.const("eq_idx" + context_statespace().uniq(), smt.int_sort)
            in_range = smt.and_(smt.le(_SMT_INT_ZERO, idx), smt.lt(idx, self_len))
            items_equal = smt.eq(
                smt.select(self._arr(), idx), smt.select(other_value._arr(), idx)
            )
            return smt.and_(
                smt.eq(self_len, other_value._len()),
                smt.forall([idx], smt.or_(smt.not_(in_range), items_equal)),
            )
        if isinstance(other_value, CrossHairValue) or not isinstance(
            other_value, collections.abc.Sequence
        ):
            return None
        otherlen = len(other_value)
        requirements = [smt.eq(self._len(), smt.int_val(otherlen))]
        if otherlen == 0:
            return requirements[0]
        arr = self._arr()
        for idx, other_item in enumerate(other_value):
            other_item_smt = ch_item_type._coerce_to_smt_sort(other_item)
            if other_item_smt is None:
                return None
            requirements.append(
                smt.eq(smt.select(arr, smt.int_val(idx)), other_item_smt)
            )
        return smt.and_(*requirements)

    def __len__(self):
        return self._len_int

    def __bool__(self) -> bool:
        return bool(self._len_int > 0)

    def __eq__(self, other):
        with NoTracing():
            if self is other:
                return True
            if isinstance(other, (list, tuple, SymbolicArrayBasedUniformTuple)):
                symbolic_eq = symbolic_python_eq(self, other)
                if symbolic_eq is not None:
                    return symbolic_eq
            if not is_iterable(other):
                return False
        if len(self) != len(other):
            return False
        for idx, otherval in enumerate(other):
            myval = self[idx]
            if myval is otherval:
                continue
            if myval != otherval:
                return False
        return True

    def _lexicographic_compare(self, other, on_first_diff, on_prefix):
        # `on_first_diff` decides the result from the first differing element;
        # `on_prefix` decides it from the lengths when one is a prefix of the
        # other (or they're equal).
        for v1, v2 in zip(self, other):
            if v1 == v2:
                continue
            return on_first_diff(v1, v2)
        return on_prefix(len(self), len(other))

    def __lt__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.lt, ops.lt)

    def __le__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.lt, ops.le)

    def __gt__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.gt, ops.gt)

    def __ge__(self, other):
        if not is_iterable(other):
            return NotImplemented
        return self._lexicographic_compare(other, ops.gt, ops.ge)

    def __repr__(self):
        return str(list(self))

    def __iter__(self):
        with NoTracing():
            space = context_statespace()
            arr_var, _ = self.var
            len_int = self._len_int
            idx = 0
            while idx < len_int:
                val = smt_to_ch_value(
                    space,
                    self.heap,
                    smt.select(arr_var, smt.int_val(idx)),
                    self.val_pytype,
                )
                with ResumedTracing():
                    yield val
                idx += 1

    def __add__(self, other: object):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(self, other)
        return NotImplemented

    def __radd__(self, other: object):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(other, self)
        return NotImplemented

    def __contains__(self, other):
        space = context_statespace()
        with NoTracing():
            if self.item_smt_sort != HeapRef:
                smt_other = self.ch_item_type._coerce_to_smt_sort(other)
                if smt_other is not None:
                    # OK to perform a symbolic comparison
                    idx = smt.const("possible_idx" + space.uniq(), smt.int_sort)
                    idx_in_range = smt.exists(
                        [idx],
                        smt.and_(
                            smt.le(_SMT_INT_ZERO, idx),
                            smt.lt(idx, self._len()),
                            smt.eq(smt.select(self._arr(), idx), smt_other),
                        ),
                    )
                    return SymbolicBool(idx_in_range)
        # Fall back to standard equality and iteration
        for self_item in self:
            if self_item == other:
                return True
        return False

    def __getitem__(self, i):
        space = context_statespace()
        with NoTracing():
            if isinstance(i, slice):
                if i.start is None and i.stop is None and i.step is None:
                    return self
                if i.step is not None:
                    with ResumedTracing():
                        if i.step != 1:
                            return list(self)[i]
            with ResumedTracing():
                idx_or_pair = process_slice_vs_bounded_len(i, self._len_int)
            if isinstance(idx_or_pair, tuple):
                start, stop = idx_or_pair
                with ResumedTracing():
                    return SliceView.slice(self, start, stop)
            else:
                smt_result = smt.select(
                    self._arr(), force_to_smt_sort(idx_or_pair, SymbolicInt)
                )
                return smt_to_ch_value(space, self.heap, smt_result, self.val_pytype)

    def index(
        self,
        value: object,
        start: int = _LIST_INDEX_START_DEFAULT,
        stop: int = _LIST_INDEX_STOP_DEFAULT,
    ) -> int:
        try:
            start, stop = start.__index__(), stop.__index__()
        except AttributeError:
            # Re-create the error that list.index would give on bad start/stop values:
            raise TypeError(
                "slice indices must be integers or have an __index__ method"
            )
        mylen = len(self)
        if start < 0:
            start += mylen
        if stop < 0:
            stop += mylen
        start = 0 if start is _LIST_INDEX_START_DEFAULT else max(start, 0)
        stop = mylen if stop is _LIST_INDEX_STOP_DEFAULT else min(stop, mylen)
        for idx in range(start, stop):
            if self[idx] == value:
                return idx
        raise ValueError


class SymbolicRange(EmulatesTypeAttributes):
    start: Union[int, SymbolicInt]
    stop: Union[int, SymbolicInt]
    step: Union[int, SymbolicInt]

    def __init__(
        self,
        a: Union[int, SymbolicInt],
        b: Union[int, SymbolicInt, _Missing] = _MISSING,
        c: Union[int, SymbolicInt, _Missing] = _MISSING,
    ):
        with NoTracing():
            if not isinstance(a, (int, SymbolicInt)):
                raise TypeError
            if b is _MISSING:
                self.start, self.stop, self.step = 0, a, 1
            else:
                if not isinstance(b, (int, SymbolicInt)):
                    raise TypeError
                if c is _MISSING:
                    c = 1
                else:
                    if not isinstance(c, (int, SymbolicInt)):
                        raise TypeError
                    with ResumedTracing():
                        if c == 0:
                            raise ValueError
                self.start, self.stop, self.step = a, b, c

    @classmethod
    def _ch_create_from_literal(cls, val: object) -> Optional["SymbolicRange"]:
        if not isinstance(val, range):
            return None
        ret = cls.__new__(cls)
        ret.start = val.start
        ret.stop = val.stop
        ret.step = val.step
        return ret

    def __ch_realize__(self):
        start, stop, step = self.start, self.stop, self.step
        return range(realize(start), realize(stop), realize(step))

    def __ch_pytype__(self):
        return range

    def __getitem__(self, idx_or_slice):
        # TODO: compose ranges (Python does this; e.g. `range(10)[:5] == range(5)`)
        with NoTracing():
            if isinstance(idx_or_slice, slice):
                return realize(self).__getitem__(idx_or_slice)
            i = idx_or_slice
            if not isinstance(i, (int, SymbolicIntable)):
                index_method = getattr(type(i), "__index__", None)
                if index_method is None:
                    raise TypeError(
                        "range indices must be integers or slices, not "
                        + name_of_type(type(i))
                    )
                with ResumedTracing():
                    i = index_method(i)
        length = self.__len__()
        i = i + (i < 0) * length
        if any([i < 0, i >= length]):
            raise IndexError("range object index out of range")
        return self.start + self.step * i

    def __contains__(self, value):
        if not isinstance(value, int):
            return any([item == value for item in self])
        start, stop, step = self.start, self.stop, self.step
        if step > 0:
            return all([start <= value, value < stop, (value - start) % step == 0])
        else:
            return all([stop < value, value <= start, (value - start) % step == 0])

    def count(self, value):
        if isinstance(value, int):
            return self.__contains__(value).__int__()
        return sum([item == value for item in self])

    def index(self, value):
        if isinstance(value, int):
            if value in self:
                return (value - self.start) // self.step
        else:
            idx = 0
            for item in self:
                if item == value:
                    return idx
                idx += 1
        raise ValueError("value is not in range")

    def __iter__(self):
        start, stop, step = self.start, self.stop, self.step
        if step < 0:
            while start > stop:
                yield start
                start += step
        else:
            while start < stop:
                yield start
                start += step

    def __hash__(self):
        with NoTracing():
            start = realize(self.start)
            stop = realize(self.stop)
            step = realize(self.step)
            return hash(range(start, stop, step))

    def __eq__(self, other):
        if not isinstance(other, range):
            return False
        if len(self) != len(other):
            return False
        for v1, v2 in zip(self, other):
            if v1 != v2:
                return False
        return True

    def __bool__(self):
        return self.__len__() > 0

    def __len__(self):
        start, stop, step = self.start, self.stop, self.step
        if (step > 0) != (stop > start):
            return 0
        width = abs(stop - start)
        if step != 1:
            step = abs(step)
            return (width // step) + min(1, width % step)
        else:
            return width

    def __repr__(self):
        start, stop, step = self.start, self.stop, self.step
        if step == 1:
            return f"range({start}, {stop})"
        else:
            return f"range({start}, {stop}, {step})"

    def __reversed__(self):
        start, stop, step = self.start, self.stop, self.step
        if step < 1:
            width = start - stop
            if width <= 0:
                return iter(())
            revstep = -step
            ll = (width // revstep) + min(1, width % revstep)
            tail_space = width - ((ll - 1) * revstep)
            return iter(SymbolicRange(stop + tail_space, start + tail_space, revstep))
        else:
            width = stop - start
            if width <= 0:
                return iter(())
            ll = (width // step) + min(1, width % step)
            tail_space = width - ((ll - 1) * step)
            return iter(SymbolicRange(stop - tail_space, start - tail_space, -step))


class SymbolicList(ShellMutableSequence):
    def __init__(self, arg: Union[Sequence, str], typ=list):
        if isinstance(arg, str):
            ShellMutableSequence.__init__(
                self, SymbolicArrayBasedUniformTuple(arg, typ)
            )
        else:
            ShellMutableSequence.__init__(self, arg)

    def __mod__(self, *a):
        raise TypeError


_EAGER_OBJECT_SUBTYPES = with_uniform_probabilities([int, str])


class SymbolicType(AtomicSymbolicValue, SymbolicValue, Untracable):
    def __init__(self, smtvar: Union[str, smt.ExprRef], typ):
        assert not is_tracing()
        self._realization: Optional[Type] = None
        space = context_statespace()
        assert origin_of(typ) is type
        self.pytype_cap = object
        if hasattr(typ, "__args__"):
            captype = typ.__args__[0]
            # no paramaterized types allowed, e.g. SymbolicType("t", Type[List[int]])
            assert not hasattr(captype, "__args__")
            self.pytype_cap = origin_of(captype)
            if isinstance(self.pytype_cap, CrossHairValue):
                raise CrossHairInternal(
                    "Cannot create symbolic type capped at a symbolic type"
                )
        assert isinstance(self.pytype_cap, (type, ABCMeta))
        type_repo = space.extra(SymbolicTypeRepository)
        smt_cap = type_repo.get_type(self.pytype_cap)
        SymbolicValue.__init__(self, smtvar, typ)
        space.add(type_repo.smt_issubclass(self.var, smt_cap))
        # Our __getattr__() forces realization.
        # Explicitly set some attributes to avoid this:
        self.__origin__ = self

    @classmethod
    def _ch_smt_sort(cls) -> smt.SortRef:
        return PYTYPE_SORT

    @classmethod
    def _pytype(cls) -> Type:
        return type

    @classmethod
    def _smt_promote_literal(cls, literal) -> Optional[smt.ExprRef]:
        if isinstance(literal, type):
            return context_statespace().extra(SymbolicTypeRepository).get_type(literal)
        return None

    @assert_tracing(False)
    def _is_superclass_of_(self, other):
        if self is SymbolicType:
            return False
        if type(other) is SymbolicType:
            # Prefer it this way because only _is_subcless_of_ does the type cap lowering.
            return other._is_subclass_of_(self)
        space = context_statespace()
        coerced = SymbolicType._coerce_to_smt_sort(other)
        if coerced is None:
            return False
        type_repo = space.extra(SymbolicTypeRepository)
        if space.smt_fork(
            type_repo.smt_can_subclass(coerced, self.var), probability_true=1.0
        ):
            return SymbolicBool(type_repo.smt_issubclass(coerced, self.var))
        else:
            return issubclass(realize(other), realize(self))

    def _is_subclass_of_(self, other):
        assert not is_tracing()
        if self is SymbolicType:
            return False
        space = context_statespace()
        coerced = SymbolicType._coerce_to_smt_sort(other)
        if coerced is None:
            return False
        type_repo = space.extra(SymbolicTypeRepository)
        if not space.smt_fork(
            type_repo.smt_can_subclass(self.var, coerced), probability_true=1.0
        ):
            return issubclass(realize(self), realize(other))
        ret = SymbolicBool(type_repo.smt_issubclass(self.var, coerced))
        if type(other) is SymbolicType:
            other_pytype = other.pytype_cap
        elif issubclass(other, SymbolicValue):
            if issubclass(other, AtomicSymbolicValue):
                other_pytype = other._pytype()
            else:
                other_pytype = None
        else:
            other_pytype = other
        # consider lowering the type cap
        if (
            other_pytype not in (None, self.pytype_cap)
            and issubclass(other_pytype, self.pytype_cap)
            and space.smt_fork(ret.var, probability_true=0.75)
        ):
            self.pytype_cap = other_pytype
        return ret

    def __ch_realize__(self):
        return self._realized()

    def __getattr__(self, attrname: str) -> object:
        return getattr(self._realized(), attrname)

    @property  # type: ignore
    def __doc__(self) -> Optional[str]:  # type: ignore
        return self._realized().__doc__

    def __dir__(self) -> List[str]:
        return dir(self._realized())

    def _realized(self):
        if self._realization is None:
            self._realization = self._realize()
        return self._realization

    def _realize(self) -> Type:
        with NoTracing():
            cap = self.pytype_cap
            space = context_statespace()
            type_repo = space.extra(SymbolicTypeRepository)
            if cap is object:
                # We don't attempt every possible Python type! Just some basic ones.
                for pytype, probability_true in _EAGER_OBJECT_SUBTYPES:
                    smt_type = type_repo.get_type(pytype)
                    if space.smt_fork(
                        smt.eq(self.var, smt_type), probability_true=probability_true
                    ):
                        return pytype
                raise CrosshairUnsupported(
                    "Will not exhaustively attempt `object` types"
                )
            else:
                for pytype, probability_true in iter_types(cap, include_abstract=True):
                    smt_type = type_repo.get_type(pytype)
                    if space.smt_fork(
                        smt.eq(self.var, smt_type), probability_true=probability_true
                    ):
                        return pytype
                # Do not assume that we have a complete set of possible subclasses:
                raise IgnoreAttempt

    def __call__(self, *a, **kw):
        return self._realized()(*a, **kw)

    def __bool__(self):
        return True

    def __copy__(self):
        return self if self._realization is None else self._realization

    def __repr__(self):
        return repr(self._realized())

    def __hash__(self):
        return hash(self._realized())


@assert_tracing(True)
def symbolic_obj_binop(symbolic_obj: "SymbolicObject", other, op):
    other_type = type(other)
    with NoTracing():
        mytype = symbolic_obj._typ
        if isinstance(mytype, SymbolicType):
            # This just encourages a useful type realization; we discard the result:
            other_smt_type = SymbolicType._coerce_to_smt_sort(other_type)
            if other_smt_type is not None:
                space = context_statespace()
                space.smt_fork(smt.eq(mytype.var, other_smt_type), probability_true=0.9)

            # The following call then lowers the type cap.
            # TODO: This does more work than is really needed. But it might be good for
            # subclass realizations. We want the equality check above mostly because
            # `object`` realizes to int|str and we don't want to spend lots of time
            # considering (usually enum-based) int and str subclasses.
            mytype._is_subclass_of_(other_type)
        obj_with_known_type = symbolic_obj._wrapped()
    return op(obj_with_known_type, other)


def _new_object_of_type(pytype: type, varname: str) -> object:
    if pytype is object:
        return object()
    return proxy_for_type(pytype, varname, allow_subtypes=False)


class SymbolicObject(ObjectProxy, CrossHairValue, Untracable):
    """
    An object with an unknown type.
    We lazily create a more specific smt-based value in hopes that an
    isinstance() check will be called before something is accessed on us.
    Note that this class is not an SymbolicValue, but its _typ and _inner
    members can be.
    """

    @assert_tracing(False)
    def __init__(self, smtvar: str, typ: Type):
        if not isinstance(typ, type):
            raise CrossHairInternal(f"Creating SymbolicObject with non-type {typ}")
        if isinstance(typ, CrossHairValue):
            raise CrossHairInternal(f"Creating SymbolicObject with symbolic type {typ}")
        object.__setattr__(self, "_typ", SymbolicType(smtvar + "_type", Type[typ]))
        object.__setattr__(self, "_space", context_statespace())
        object.__setattr__(self, "_varname", smtvar)
        # Once copied, all copies realize to copies of one shared, unmutated value
        # (created on first realization), each in its own heap:
        object.__setattr__(self, "_unmutated", [])
        object.__setattr__(self, "_heap", None)

    @assert_tracing(False)
    def _realize(self):
        space = object.__getattribute__(self, "_space")
        varname = object.__getattribute__(self, "_varname")

        pytype = realize(object.__getattribute__(self, "_typ"))
        debug(
            "materializing the type of symbolic", varname, "to be", pytype, ch_stack()
        )
        object.__setattr__(self, "_typ", pytype)
        heap = object.__getattribute__(self, "_heap")
        if heap is None:
            return _new_object_of_type(pytype, varname)
        unmutated = object.__getattribute__(self, "_unmutated")
        if not unmutated:
            unmutated.append(_new_object_of_type(pytype, varname))
        return space.copy_into_heap(unmutated[0], heap)

    def __ch_realize__(self):
        return realize(self._wrapped())

    def __deepcopy__(self, memo):
        try:
            inner = object.__getattribute__(self, "_inner")
        except AttributeError:
            with NoTracing():
                heap = object.__getattribute__(self, "_heap")
                if heap is None:
                    heap = object.__getattribute__(self, "_space").heap
                    object.__setattr__(self, "_heap", heap)
                result = object.__new__(SymbolicObject)
                memoize_copy(self, result, memo)
                for attr in ("_typ", "_space", "_varname", "_unmutated"):
                    object.__setattr__(
                        result, attr, object.__getattribute__(self, attr)
                    )
                heap_copy = deepcopyext(heap, CopyMode.BEST_EFFORT, memo)
                object.__setattr__(result, "_heap", heap_copy)
        else:
            result = copy.deepcopy(inner, memo)
            memo[id(self)] = result
        return result

    def __ch_pytype__(self):
        return object.__getattribute__(self, "_typ")

    def __ch_is_deeply_immutable__(self) -> bool:
        return False

    @property
    def __class__(self):
        return SymbolicObject

    @__class__.setter
    def __class__(self, value):
        raise CrosshairUnsupported

    def __lt__(self, other):
        return symbolic_obj_binop(self, other, ops.lt)

    def __le__(self, other):
        return symbolic_obj_binop(self, other, ops.le)

    def __hash__(self):
        return realize(self).__hash__()

    def __eq__(self, other):
        return symbolic_obj_binop(self, other, ops.eq)

    def __ne__(self, other):
        return symbolic_obj_binop(self, other, ops.ne)

    def __gt__(self, other):
        return symbolic_obj_binop(self, other, ops.gt)

    def __ge__(self, other):
        return symbolic_obj_binop(self, other, ops.ge)


class SymbolicCallable:
    __closure__ = None

    def __init__(self, values: Union[list, SymbolicList]):
        """
        A function that will ignore its arguments and produce return values
        from the list given.
        If the given list is exhausted, the function will just repeatedly
        return the final value in the list.

        If `values` is concrete, it must be non-mepty.
        If `values` is a symbolic list, it will be forced to be non-empty
        (the caller must enure that's possible).
        """
        assert not is_tracing()
        with ResumedTracing():
            has_values = len(values) > 0
        if isinstance(values, CrossHairValue):
            space = context_statespace()
            assert space.is_possible(has_values)
            space.add(has_values)
        else:
            assert has_values
        self.values = values
        self.idx = 0
        self.__annotations__ = {}

    def __copy__(self):
        with ResumedTracing():
            start = min(self.idx, len(self.values) - 1)
        return SymbolicCallable(self.values[start:])

    def __eq__(self, other):
        return (
            isinstance(other, SymbolicCallable)
            and self.values[self.idx :] == other.values[self.idx :]
        )

    def __hash__(self):
        # This is needed because contract caching by function uses a hash.
        # And because we want __eq__ for checking equivalence of args post-execution.
        # It's safe to hash to a constant, and doing so defers realization.
        return 42

    def __call__(self, *a, **kw):
        values, idx = self.values, self.idx
        if idx >= len(values):
            return values[-1]
        else:
            self.idx += 1
            return values[idx]

    def __bool__(self):
        return True

    def __repr__(self):
        values = self.values
        if len(values) == 1 and isinstance(values[0], ATOMIC_IMMUTABLE_TYPES):
            return f"lambda *a: {values[0]}"
        value_repr = repr(list(values))
        return f"(x:={value_repr}, lambda *a: x.pop(0) if len(x) > 1 else x[0])[1]"


class SymbolicTuple(ShellSequence):
    def __init__(self, arg: Union[Sequence, str], typ=tuple):
        if isinstance(arg, str):
            ShellSequence.__init__(self, SymbolicArrayBasedUniformTuple(arg, typ))
        else:
            ShellSequence.__init__(self, arg)


class SymbolicBoundedIntTuple(collections.abc.Sequence):
    def __init__(self, ranges: List[Tuple[int, int]], varname: str):
        assert not is_tracing()
        assert ranges
        self._ranges = ranges
        self._varname = varname
        self._len = SymbolicBoundedInt(varname + "len", int, 0, None)
        self._created_vars: List[SymbolicInt] = []
        self._new_var_queue: List[SymbolicInt] = []

    def __ch_deep_realize__(self, memo):
        # Right now, SymbolicBoundedIntTuple falls short of being a CrossHairValue,
        # but it happens to be handy to have it realize like one would.
        concrete_size = realize(self._len)
        self._create_up_to(concrete_size)
        return tuple(realize(v) for v in self._created_vars[:concrete_size])

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        if isinstance(other_value, CrossHairValue):
            return None
        try:
            otherlen = len(other_value)
        except TypeError:
            return None
        assert isinstance(otherlen, int)
        requirements = [smt.eq(self._len.var, smt.int_val(otherlen))]
        if otherlen == 0:
            return requirements[0]

        for my_value, other_value in zip(
            self._get_smt_component_prefix(otherlen), other_value
        ):
            other_value_smt = SymbolicInt._coerce_to_smt_sort(other_value)
            if other_value_smt is None:
                return None
            requirements.append(smt.eq(my_value.var, other_value_smt))
        return smt.and_(*requirements)

    @assert_tracing(False)
    def _create_up_to(self, size: int) -> None:
        new_var_queue = self._new_var_queue
        num_to_add = size - len(self._created_vars)
        if len(new_var_queue) < num_to_add:
            self._queue_up_to(size)
        self._new_var_queue = new_var_queue[num_to_add:]
        self._created_vars.extend(new_var_queue[:num_to_add])

    def _get_smt_component_prefix(self, num_components: int) -> List[smt.ExprRef]:
        if num_components < len(self._created_vars):
            return self._created_vars[:num_components]
        else:
            self._queue_up_to(num_components)
            num_from_queue = num_components - len(self._created_vars)
            return self._created_vars + self._new_var_queue[:num_from_queue]

    def _queue_up_to(self, size: int) -> None:
        space = context_statespace()
        new_var_queue = self._new_var_queue
        starting_idx = len(self._created_vars) + len(new_var_queue)
        num_to_add = size - starting_idx
        ranges = self._ranges
        for idx in range(num_to_add):
            varname = self._varname + "@" + str(starting_idx + idx)
            if len(ranges) <= 1:
                new_var_queue.append(SymbolicBoundedInt(varname, int, *ranges[0]))
            else:
                smtval = smt.const(varname, smt.int_sort)
                constraints = [
                    smt.and_(
                        smt.le(smt.int_val(minval), smtval),
                        smt.le(smtval, smt.int_val(maxval)),
                    )
                    for minval, maxval in ranges
                ]
                space.add(smt.or_(*constraints))
                global_min = min(start for start, _ in ranges)
                global_max = max(end for _, end in ranges)
                new_var_queue.append(
                    SymbolicBoundedInt(smtval, int, global_min, global_max)
                )
            if idx % 1_000 == 999:
                space.check_timeout()

    def __len__(self):
        return self._len

    def __bool__(self) -> bool:
        with NoTracing():
            return SymbolicBool(smt.gt(self._len.var, _SMT_INT_ZERO)).__bool__()

    def __eq__(self, other):
        if self is other:
            return True
        if not is_iterable(other):
            return False
        otherlen = len(other)
        with NoTracing():
            otherlen = realize(otherlen)
            constraints = [smt.eq(self._len.var, smt.int_val(otherlen))]
            for int1, int2 in zip(
                self._get_smt_component_prefix(otherlen), tracing_iter(other)
            ):
                smtint2 = force_to_smt_sort(int2, SymbolicInt)
                constraints.append(smt.eq(int1.var, smtint2))
            return SymbolicBool(smt.and_(*constraints))

    def __hash__(self):
        return hash(tuple(self))

    def __repr__(self):
        return str(tuple(self))

    def __iter__(self):
        with NoTracing():
            my_len = self._len
            created_vars = self._created_vars
            idx = 0
            while True:
                needed_size = idx + 1
                with ResumedTracing():
                    if not (idx < my_len):
                        return
                self._create_up_to(needed_size)
                with ResumedTracing():
                    yield created_vars[idx]
                idx += 1

    def __add__(self, other: object):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(self, other)
        return NotImplemented

    def __radd__(self, other: object):
        if isinstance(other, collections.abc.Sequence):
            return concatenate_sequences(other, self)
        return NotImplemented

    def __getitem__(self, argument):
        with NoTracing():
            space = context_statespace()
            if isinstance(argument, slice):
                start, stop, step = argument.start, argument.stop, argument.step
                if start is None and stop is None and step is None:
                    return self
                start, stop, step = realize(start), realize(stop), realize(step)
                mylen = self._len
                if (
                    # Can we use a prefix of my created vars?:
                    (stop is not None and stop >= 0)  # a non-negative stop is given
                    and (step is None or step > 0)  # we slice forward
                    and (
                        start is None or 0 <= start
                    )  # start is not negative (handling this would require realizing my length)
                    and space.smt_fork(
                        smt.ge(mylen.var, smt.int_val(stop))
                    )  # stop doesn't exceed mny length
                ):
                    self._create_up_to(stop)
                elif (
                    # Is it ok to return a (lazy) suffix of myself?:
                    stop is None
                    and step is None
                    and (
                        start is None
                        or (
                            0 <= start
                            and space.smt_fork(smt.ge(mylen.var, smt.int_val(start)))
                        )
                    )
                ):
                    return SliceView(self, start, mylen)
                else:
                    # fallback: realize my exact length
                    actual_len = realize(mylen)
                    self._create_up_to(actual_len)
                    if len(self._created_vars) > actual_len:
                        raise CrossHairInternal(
                            f"SymbolicBoundedIntTuple._created_vars exceeded actual length: {len(self._created_vars)} > {actual_len}"
                        )
                return self._created_vars[start:stop:step]
            else:
                argument = realize(argument)
                if argument >= 0 and space.smt_fork(
                    smt.gt(self._len.var, smt.int_val(argument))
                ):
                    self._create_up_to(realize(argument) + 1)
                else:
                    self._create_up_to(realize(self._len))
                try:
                    return self._created_vars[argument]
                except IndexError:
                    raise IndexError("string index out of range")

    def index(
        self,
        value: object,
        start: int = _LIST_INDEX_START_DEFAULT,
        stop: int = _LIST_INDEX_STOP_DEFAULT,
    ) -> int:
        try:
            start, stop = start.__index__(), stop.__index__()
        except AttributeError:
            # Re-create the error that list.index would give on bad start/stop values:
            raise TypeError(
                "slice indices must be integers or have an __index__ method"
            )
        mylen = len(self)
        if start < 0:
            start += mylen
        if stop < 0:
            stop += mylen
        start = 0 if start is _LIST_INDEX_START_DEFAULT else max(start, 0)
        stop = mylen if stop is _LIST_INDEX_STOP_DEFAULT else min(stop, mylen)
        for idx in range(start, stop):
            if self[idx] == value:
                return idx
        raise ValueError


_ASCII_IDENTIFIER_RE = re.compile("[a-zA-Z_][a-zA-Z0-9_]*")

_WS_SPLIT = re.compile(r"\s+")


@assert_tracing(True)
def split_parts_lazy(
    patt: re.Pattern, string: Union[str, bytes], maxsplit: int
) -> List:
    """Like ``re.split(patt, string, maxsplit)`` without capturing groups or
    zero-width delimiter semantics (those use :func:`_ORIGINAL_PATTERN_SPLIT`).

    ``maxsplit`` follows :func:`re.split` / :meth:`re.Pattern.split`, not
    :meth:`str.split`: ``0`` means unlimited splits; any negative value means
    no splits (the whole string is one segment).
    """
    concrete_ms = realize(maxsplit)
    n = realize(len(string))
    if not isinstance(concrete_ms, int):
        raise TypeError
    parts: List = []
    pos = 0
    splits = 0
    unlimited = concrete_ms == 0
    empty_tail: Union[str, bytes] = (
        b"" if isinstance(string, (bytes, bytearray)) else ""
    )
    while True:
        if not unlimited and splits >= concrete_ms:
            parts.append(string[pos:])
            break
        m = patt.search(string, pos)
        if m is None:
            parts.append(string[pos:])
            break
        if realize(m.start()) == realize(m.end()):
            with NoTracing():
                return patt.split(realize(string), concrete_ms)
        parts.append(string[pos : m.start()])
        pos = m.end()
        splits += 1
        if pos == n:
            parts.append(empty_tail)
            break
    return parts


@assert_tracing(True)
def rsplit_parts_lazy(patt: re.Pattern, string: str, maxsplit: int) -> List:
    """Right-split *string* on matches of *patt* (no capturing groups), same
    idea as ``str.rsplit(None, maxsplit)`` with a whitespace-like pattern.
    """
    matches = list(patt.finditer(string))
    num_matches = len(matches)
    if num_matches == 0:
        return [string]
    end = realize(len(string))
    parts: List = []
    for match in reversed(matches):
        if maxsplit <= 0:
            break
        maxsplit -= 1
        parts.append(string[match.end() : end])
        end = match.start()

    parts.append(string[:end])
    parts.reverse()
    return parts


def select_first(
    conditions: Sequence[Union[bool, SymbolicBool]],
    values: Sequence[Union[int, SymbolicInt]],
    default: int,
) -> Union[int, SymbolicInt]:
    """
    Return the value paired with the first true condition, or ``default``.

    Symbolic conditions yield a symbolic result rather than a branch.
    """
    with NoTracing():
        result: Union[int, SymbolicInt] = default
        for condition, value in zip(reversed(conditions), reversed(values)):
            if isinstance(condition, SymbolicBool):
                result = SymbolicInt(
                    smt.ite(
                        condition.var,
                        force_to_smt_sort(value, SymbolicInt),
                        force_to_smt_sort(result, SymbolicInt),
                    )
                )
            elif condition:
                result = value
        return result


class AnySymbolicStr(AbcString, EmulatesTypeAttributes):
    _ch_select_first = staticmethod(select_first)

    def __ch_is_deeply_immutable__(self) -> bool:
        return True

    def __deepcopy__(self, memo):
        return self

    def __ch_pytype__(self):
        return str

    @abstractmethod
    def __ch_realize__(self):
        # AnySymbolicStr is an ABC (via AbcString), so a concrete subclass that
        # forgets to override __ch_realize__ fails to instantiate. Reaching this
        # body means that enforcement was bypassed, which is a CrossHair bug.
        raise CrossHairInternal("abstract AnySymbolicStr.__ch_realize__ reached")

    def __str__(self):
        with NoTracing():
            return self.__ch_realize__()

    def __repr__(self):
        return repr(self.__str__())  # TODO symbolic repr'ing should be possible

    def _cmp_op(self, other, op):
        assert op in (ops.lt, ops.le, ops.gt, ops.ge)
        if not isinstance(other, str):
            raise TypeError
        if self == other:
            return True if op in (ops.le, ops.ge) else False
        for mych, otherch in zip_longest(iter(self), iter(other)):
            if mych == otherch:
                continue
            if mych is None:
                lessthan = True
            elif otherch is None:
                lessthan = False
            else:
                lessthan = ord(mych) < ord(otherch)
            return lessthan if op in (ops.lt, ops.le) else not lessthan
        assert False

    def __lt__(self, other):
        return self._cmp_op(other, ops.lt)

    def __le__(self, other):
        return self._cmp_op(other, ops.le)

    def __gt__(self, other):
        return self._cmp_op(other, ops.gt)

    def __ge__(self, other):
        return self._cmp_op(other, ops.ge)

    def __bool__(self):
        return realize(self.__len__() > 0)

    def capitalize(self):
        if self.__len__() == 0:
            return ""
        return self[0].title() + "".join(
            [self._lower_at(idx) for idx in range(1, len(self))]
        )

    def casefold(self):
        if len(self) != 1:
            return "".join([ch.casefold() for ch in self])
        char = self[0]
        codepoint = ord(char)
        with NoTracing():
            space = context_statespace()
            smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
            if not space.smt_fork(smt_casefold_changes(smt_codepoint)):
                return char
            smt_1st = smt_casefold_1st(smt_codepoint)
            if not space.smt_fork(smt_casefold_has_2nd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st)])
            smt_2nd = smt_casefold_2nd(smt_codepoint)
            if not space.smt_fork(smt_casefold_has_3rd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st), SymbolicInt(smt_2nd)])
            smt_3rd = smt_casefold_3rd(smt_codepoint)
            return LazyIntSymbolicStr(
                [SymbolicInt(smt_1st), SymbolicInt(smt_2nd), SymbolicInt(smt_3rd)]
            )

    def center(self, width, fillchar=" "):
        if not isinstance(width, int):
            raise TypeError
        if (not isinstance(fillchar, str)) or len(fillchar) != 1:
            raise TypeError
        mylen = self.__len__()
        if mylen >= width:
            return self
        remainder = width - mylen
        smaller_half = remainder // 2
        larger_half = remainder - smaller_half
        if width % 2 == 1:
            return (fillchar * larger_half) + self + (fillchar * smaller_half)
        else:
            return (fillchar * smaller_half) + self + (fillchar * larger_half)

    def encode(self, encoding="utf-8", errors="strict"):
        return codecs.encode(self, encoding, errors)

    def expandtabs(self, tabsize=8):
        if not isinstance(tabsize, int):
            raise TypeError
        return self.replace("\t", " " * tabsize)

    def _chars_in_maskfn(self, maskfn: smt.ExprRef, ret_if_empty=False):
        # Holds common logic behind the str.is* methods
        space = context_statespace()
        with ResumedTracing():
            if self.__len__() == 0:
                return ret_if_empty
            for char in self:
                codepoint = ord(char)
                with NoTracing():
                    smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                    if not space.smt_fork(maskfn(smt_codepoint)):
                        return False
        return True

    def isalnum(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_alnum)

    def isalpha(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_alpha)

    def isascii(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_ascii, ret_if_empty=True)

    def isdecimal(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_decimal)

    def isdigit(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_digit)

    def isidentifier(self):
        if _ASCII_IDENTIFIER_RE.fullmatch(self):
            return True
        elif self.isascii():
            return False
        # The full unicode rules are complex! Resort to realization.
        # (see https://docs.python.org/3.3/reference/lexical_analysis.html#identifiers)
        with NoTracing():
            return realize(self).isidentifier()

    def islower(self):
        with NoTracing():
            space = context_statespace()
        if self.__len__() == 0:
            return False
        found_one = False
        for char in self:
            codepoint = ord(char)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                # (istitle covers title and upper)
                if space.smt_fork(smt_is_title(smt_codepoint)):
                    return False
                if space.smt_fork(smt_is_lower(smt_codepoint)):
                    found_one = True
        return found_one

    def isnumeric(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_numeric)

    def isprintable(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_printable, ret_if_empty=True)

    def isspace(self):
        with NoTracing():
            return self._chars_in_maskfn(smt_is_space)

    def istitle(self):
        with NoTracing():
            space = context_statespace()
        expect_upper = True
        found_char = False
        for char in self:
            codepoint = ord(char)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                if space.smt_fork(smt_is_title(smt_codepoint)):
                    if not expect_upper:
                        return False
                    expect_upper = False
                    found_char = True
                elif space.smt_fork(smt_is_lower(smt_codepoint)):
                    if expect_upper:
                        return False
                else:  # (uncased)
                    expect_upper = True
        return found_char

    def isupper(self):
        with NoTracing():
            space = context_statespace()
        if self.__len__() == 0:
            return False
        found_one = False
        for char in self:
            codepoint = ord(char)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                if space.smt_fork(smt_is_upper(smt_codepoint)):
                    found_one = True
                elif space.smt_fork(
                    smt.or_(smt_is_lower(smt_codepoint), smt_is_title(smt_codepoint))
                ):
                    return False
        return found_one

    def join(self, itr):
        return _join(self, itr, self_type=str, item_type=str)

    def ljust(self, width, fillchar=" "):
        if not isinstance(fillchar, str):
            raise TypeError
        if not isinstance(width, int):
            raise TypeError
        if len(fillchar) != 1:
            raise TypeError
        return self + fillchar * max(0, width - len(self))

    def lower(self):
        return "".join([self._lower_at(idx) for idx in range(len(self))])

    def _lower_at(self, idx: int):
        """Lowercase the character at `idx`, as a part of lowercasing this string."""
        char = self[idx]
        codepoint = ord(char)
        with NoTracing():
            space = context_statespace()
            smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
            if not space.smt_fork(smt_lower_changes(smt_codepoint)):
                return char
            if space.smt_fork(smt.eq(smt_codepoint, smt.int_val(0x3A3))):
                with ResumedTracing():
                    lower_sigma = 0x3C3 - self._is_final_sigma_at(idx)
                return LazyIntSymbolicStr([lower_sigma])
            smt_1st = smt_lower_1st(smt_codepoint)
            if not space.smt_fork(smt_lower_has_2nd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st)])
            smt_2nd = smt_lower_2nd(smt_codepoint)
            return LazyIntSymbolicStr([SymbolicInt(smt_1st), SymbolicInt(smt_2nd)])

    def _is_final_sigma_at(self, idx: int) -> bool:
        """
        Whether the capital sigma at `idx` is at the end of a word.

        The result is symbolic rather than a branch.
        """
        cased_before = False
        for before in range(idx):
            ignorable = self._char_at_matches(before, smt_is_case_ignorable)
            cased = self._char_at_matches(before, smt_is_cased)
            cased_before = (ignorable & cased_before) | (smt_not(ignorable) & cased)
        cased_after = False
        all_ignorable_so_far = True
        for after in range(idx + 1, len(self)):
            ignorable = self._char_at_matches(after, smt_is_case_ignorable)
            cased = self._char_at_matches(after, smt_is_cased)
            cased_after = cased_after | (
                all_ignorable_so_far & smt_not(ignorable) & cased
            )
            all_ignorable_so_far = all_ignorable_so_far & ignorable
        return cased_before & smt_not(cased_after)

    def _char_at_matches(self, idx: int, maskfn: SmtFn) -> bool:
        codepoint = ord(self[idx])
        with NoTracing():
            smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
            return SymbolicBool(maskfn(smt_codepoint))  # type: ignore

    def lstrip(self, chars=None):
        if chars is None:

            def filter(ch):
                return ch.isspace()

        elif isinstance(chars, str):

            def filter(ch):
                return ch in chars

        else:
            raise TypeError
        for idx, ch in enumerate(self):
            if not filter(ch):
                return self[idx:]
        return ""

    def splitlines(self, keepends=False):
        if version_info < (3, 12):
            if not isinstance(keepends, int):
                raise TypeError
        mylen = self.__len__()
        if mylen == 0:
            return []
        for idx, ch in enumerate(self):
            codepoint = ord(ch)
            with NoTracing():
                space = context_statespace()
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                if not space.smt_fork(smt_is_newline(smt_codepoint)):
                    continue
            if codepoint == ord("\r"):
                if idx + 1 < mylen and self[idx + 1] == "\n":
                    token = self[: idx + 2] if keepends else self[:idx]
                    return [token] + self[idx + 2 :].splitlines(keepends)
            token = self[: idx + 1] if keepends else self[:idx]
            return [token] + self[idx + 1 :].splitlines(keepends)
        return [self]

    def rjust(self, width, fillchar=" "):
        if not isinstance(fillchar, str):
            raise TypeError
        if not isinstance(width, int):
            raise TypeError
        if len(fillchar) != 1:
            raise TypeError
        mylen = self.__len__()
        if mylen >= width:
            return self
        return fillchar * (width - mylen) + self

    def _split_whitespace_default(self, maxsplit: int) -> List:
        if not isinstance(maxsplit, Integral):
            raise TypeError

        # Convert str.split's maxsplit into re.split's maxsplit:
        #  maxsplit value | str.split | re.split
        # ----------------+-----------+----------
        #           <= -2 | unlimited | no splits
        #              -1 | unlimited | no splits
        #               0 | no splits | unlimited
        if maxsplit < 0:
            maxsplit = 0
        elif maxsplit == 0:
            left = self.lstrip()
            return [] if len(left) == 0 else [left]
        stripped = self.strip()
        if len(stripped) == 0:
            return []
        return split_parts_lazy(_WS_SPLIT, stripped, maxsplit)

    def _rsplit_whitespace_default(self, maxsplit: int) -> List:
        if not isinstance(maxsplit, Integral):
            raise TypeError
        if maxsplit == 0:
            right = self.rstrip()
            return [] if len(right) == 0 else [right]
        stripped = self.strip()
        if len(stripped) == 0:
            return []
        if maxsplit < 0:
            return rsplit_parts_lazy(_WS_SPLIT, stripped, sys.maxsize)
        return rsplit_parts_lazy(_WS_SPLIT, stripped, maxsplit)

    def rsplit(self, sep: Optional[str] = None, maxsplit: int = -1):
        if not isinstance(sep, (str, NoneType)):
            raise TypeError
        if not isinstance(maxsplit, Integral):
            raise TypeError
        maxsplit = realize(maxsplit)
        if sep is None:
            return self._rsplit_whitespace_default(maxsplit)
        if len(sep) == 0:
            raise ValueError("empty separator")
        if maxsplit == 0:
            return [self]
        last_occurence = self.rfind(sep)
        if last_occurence == -1:
            return [self]
        new_maxsplit = -1 if maxsplit < 0 else maxsplit - 1
        ret = self[:last_occurence].rsplit(sep, new_maxsplit)
        index_after = len(sep) + last_occurence
        ret.append(self[index_after:])
        return ret

    def rstrip(self, chars=None):
        if chars is None:

            def filter(ch):
                return ch.isspace()

        elif isinstance(chars, str):

            def filter(ch):
                return ch in chars

        else:
            raise TypeError
        end = self.__len__()
        while end > 0 and filter(self[end - 1]):
            end -= 1
        return self[:end]

    def split(self, sep: Optional[str] = None, maxsplit: int = -1):
        if sep is None:
            return self._split_whitespace_default(maxsplit)
        if not isinstance(sep, str):
            raise TypeError
        if not isinstance(maxsplit, Integral):
            raise TypeError
        if len(sep) == 0:
            raise ValueError("empty separator")
        if maxsplit == 0:
            return [self]
        first_occurance = self.find(sep)
        if first_occurance == -1:
            return [self]
        ret = [self[: cast(int, first_occurance)]]
        new_maxsplit = -1 if maxsplit < 0 else maxsplit - 1
        ret.extend(
            self[first_occurance + len(sep) :].split(sep=sep, maxsplit=new_maxsplit)
        )
        return ret

    def strip(self, chars=None):
        return self.lstrip(chars).rstrip(chars)

    def swapcase(self):
        with NoTracing():
            space = context_statespace()
        ret = ""
        for idx, char in enumerate(self):
            codepoint = ord(char)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                is_lower = space.smt_fork(smt_is_lower(smt_codepoint))
                is_upper = not is_lower and space.smt_fork(smt_is_upper(smt_codepoint))
            if is_lower:
                ret += char.upper()
            elif is_upper:
                ret += self._lower_at(idx)
            else:
                ret += char
        return ret

    def _title_one_char(self, smt_codepoint: smt.ExprRef):
        space = context_statespace()
        smt_1st = smt_title_1st(smt_codepoint)
        if not space.smt_fork(smt_title_has_2nd(smt_codepoint)):
            return LazyIntSymbolicStr([SymbolicInt(smt_1st)])
        smt_2nd = smt_title_2nd(smt_codepoint)
        if not space.smt_fork(smt_title_has_3rd(smt_codepoint)):
            return LazyIntSymbolicStr([SymbolicInt(smt_1st), SymbolicInt(smt_2nd)])
        smt_3rd = smt_title_3rd(smt_codepoint)
        return LazyIntSymbolicStr(
            [SymbolicInt(smt_1st), SymbolicInt(smt_2nd), SymbolicInt(smt_3rd)]
        )

    def title(self):
        with NoTracing():
            space = context_statespace()
            do_upper = True
            ret = ""
        for idx, ch in enumerate(self):
            codepoint = ord(ch)
            with NoTracing():
                smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
                if not space.smt_fork(smt_is_cased(smt_codepoint)):
                    ret += ch
                    do_upper = True
                    continue
                if not do_upper:
                    with ResumedTracing():
                        ret += self._lower_at(idx)
                    continue
                # Title case this one
                if space.smt_fork(smt_title_changes(smt_codepoint)):
                    ret += self._title_one_char(smt_codepoint)
                else:
                    # Already title cased
                    ret += ch
                do_upper = False
        return ret

    def translate(self, table: Mapping[int, Union[int, str, None]]) -> str:
        retparts: List[str] = []
        for ch in self:
            try:
                target = table[ord(ch)]
            except (KeyError, IndexError):
                retparts.append(ch)
                continue
            if isinstance(target, int):
                retparts.append(chr(target))
            elif isinstance(target, str):
                retparts.append(target)
            elif target is not None:
                raise TypeError
        return "".join(retparts)

    def upper(self):
        if len(self) != 1:
            return "".join([ch.upper() for ch in self])
        char = self[0]
        codepoint = ord(char)
        with NoTracing():
            space = context_statespace()
            smt_codepoint = SymbolicInt._coerce_to_smt_sort(codepoint)
            if not space.smt_fork(smt_upper_changes(smt_codepoint)):
                return char
            smt_1st = smt_upper_1st(smt_codepoint)
            if not space.smt_fork(smt_upper_has_2nd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st)])
            smt_2nd = smt_upper_2nd(smt_codepoint)
            if not space.smt_fork(smt_upper_has_3rd(smt_codepoint)):
                return LazyIntSymbolicStr([SymbolicInt(smt_1st), SymbolicInt(smt_2nd)])
            smt_3rd = smt_upper_3rd(smt_codepoint)
            return LazyIntSymbolicStr(
                [SymbolicInt(smt_1st), SymbolicInt(smt_2nd), SymbolicInt(smt_3rd)]
            )

    def zfill(self, width):
        if not isinstance(width, int):
            raise TypeError
        fill_length = max(0, width - len(self))
        if self.startswith("+") or self.startswith("-"):
            return self[0] + "0" * fill_length + self[1:]
        else:
            return "0" * fill_length + self


class LazyIntSymbolicStr(AnySymbolicStr, CrossHairValue):
    """
    A symbolic string that lazily generates SymbolicInt-based characters as needed.

    It is backed by a concrete list of (SymbolicInt) codepoints.
    """

    def __init__(
        self, smtvar: Union[str, Sequence[Union[int, SymbolicInt]]], typ: Type = str
    ):
        assert typ == str
        if isinstance(smtvar, str):
            self._codepoints: Sequence[int] = SymbolicBoundedIntTuple(
                [(0, maxunicode)], smtvar
            )
        elif isinstance(
            smtvar,
            (
                SymbolicBoundedIntTuple,
                SliceView,
                SequenceConcatenation,
                list,  # TODO: are we sharing mutable state here?
                tuple,
            ),
        ):
            self._codepoints = smtvar
        elif isinstance(smtvar, SymbolicList):
            self._codepoints = smtvar.inner  # use the (immutable) contents
        else:
            raise CrossHairInternal(
                f"Unexpected LazyIntSymbolicStr initializer of type {type(smtvar)}"
            )

    def __ch_realize__(self) -> object:
        codepoints = deep_realize(self._codepoints)
        return "".join(map(chr, codepoints))

    @classmethod
    def _ch_create_from_literal(cls, val: object) -> Optional[CrossHairValue]:
        if isinstance(val, str):
            return LazyIntSymbolicStr(list(map(ord, val)))
        return None

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`"""
        if isinstance(other_value, str):
            return smt_for_python_eq(self._codepoints, list(map(ord, other_value)))
        return None

    def __hash__(self):
        return hash(self.__str__())

    def __len__(self):
        return self._codepoints.__len__()

    def __contains__(self, other):
        if len(other) == 0:
            return True
        _, match, _ = self.partition(other)
        return match != ""

    def __eq__(self, other):
        with NoTracing():
            mypoints = self._codepoints
            if isinstance(other, LazyIntSymbolicStr):
                otherpoints = other._codepoints
            elif isinstance(other, str):
                otherpoints = [ord(ch) for ch in other]
            else:
                return NotImplemented
            if isinstance(mypoints, (list, tuple)) and isinstance(
                otherpoints, (list, tuple)
            ):
                if len(mypoints) != len(otherpoints):
                    return False
                with ResumedTracing():
                    return all(map(ops.eq, mypoints, otherpoints))
            with ResumedTracing():
                return mypoints == otherpoints

    def __getitem__(self, i):
        with NoTracing():
            if not isinstance(i, (Integral, slice)):
                raise TypeError(type(i))
            # This could/should? be symbolic by naming all the possibilities.
            # Note the slice case still must realize the return length.
            # Especially because we no longer explore realization trees except
            # as a last resort.
            i = deep_realize(i)
            with ResumedTracing():
                newcontents = self._codepoints[i]
            if not isinstance(i, slice):
                newcontents = [newcontents]
            return LazyIntSymbolicStr(newcontents)

    # # TODO: let's try overriding __iter__ too for performance:
    # def __iter__(self):
    #     for ch in self._codepoints:
    #         with NoTracing():
    #             ret = LazyIntSymbolicStr([ch])
    #         yield ret

    @classmethod
    def _force_into_codepoints(cls, other):
        assert not is_tracing()
        other = typeable_value(other)
        if isinstance(other, LazyIntSymbolicStr):
            return other._codepoints
        elif isinstance(other, str):
            return list(map(ord, other))
        elif isinstance(other, AnySymbolicStr):
            with ResumedTracing():
                return list(map(ord, other))
        else:
            raise TypeError

    def __add__(self, other):
        with NoTracing():
            newpoints = LazyIntSymbolicStr._force_into_codepoints(other)
            return LazyIntSymbolicStr(self._codepoints + newpoints)

    def __radd__(self, other):
        with NoTracing():
            newpoints = LazyIntSymbolicStr._force_into_codepoints(other)
            return LazyIntSymbolicStr(newpoints + self._codepoints)

    def __mul__(self, other):
        if isinstance(other, Integral):
            ret = ""
            while other > 0:
                ret += self
                other -= 1
            return ret
        return NotImplemented

    __rmul__ = __mul__

    # Hooks for the shared symbolic algorithms in AbcString (find/partition/...):
    @property
    def _ch_codepoints(self):
        return self._codepoints

    def _ch_make(self, codepoints):
        with NoTracing():
            return LazyIntSymbolicStr(codepoints)

    def _ch_operand_points(self, operand):
        if not isinstance(operand, str):
            raise TypeError
        return [ord(ch) for ch in operand]


def buffer_to_byte_seq(obj: object) -> Optional[Sequence[int]]:
    if isinstance(obj, (bytes, bytearray)):
        return list(obj)
    elif isinstance(obj, (array, memoryview)):
        if isinstance(obj, memoryview):
            if obj.ndim > 1 or obj.format != "B":
                return None
        else:
            if obj.typecode != "B":
                return None
        return list(obj)
    elif isinstance(obj, SymbolicBytes):
        return obj.inner
    elif isinstance(obj, SymbolicByteArray):
        return obj.inner
    elif isinstance(obj, SymbolicMemoryView):
        return obj._sliced
    elif isinstance(obj, Sequence):
        return obj
    return None


@assert_tracing(False)
def _comparable_byte_seq(byte_seq: Sequence[int]) -> Sequence[int]:
    """
    `byte_seq` as a sequence whose `==` compares contents with any other result
    of this function, whatever their container types.
    """
    if isinstance(byte_seq, ShellSequence):
        byte_seq = byte_seq.inner
    if isinstance(byte_seq, (list, CrossHairValue, SymbolicBoundedIntTuple)):
        return byte_seq
    return list(byte_seq)


_ALL_BYTES_TYPES = (bytes, bytearray, memoryview, array)
_ORD_OF_ZERO = ord("0")
_ORD_OF_ZERO_PLUS_TEN = ord("0") + 10
_ORD_OF_LOWERCASE_A_MINUS_TEN = ord("a") - 10
_ORD_OF_LOWERCASE_A = ord("a")
_ORD_OF_LOWERCASE_F = ord("f")
_ORD_OF_UPPERCASE_A_MINUS_TEN = ord("A") - 10
_ORD_OF_UPPERCASE_A = ord("A")
_ORD_OF_UPPERCASE_F = ord("F")


def make_hex_digit(value: int) -> int:
    num = value % 16
    if num < 10:
        return _ORD_OF_ZERO + num
    else:
        return _ORD_OF_LOWERCASE_A_MINUS_TEN + num


def parse_hex_digit(char_ordinal: int) -> Optional[int]:
    if all([_ORD_OF_ZERO <= char_ordinal, char_ordinal < _ORD_OF_ZERO_PLUS_TEN]):
        return char_ordinal - _ORD_OF_ZERO
    if all([_ORD_OF_LOWERCASE_A <= char_ordinal, char_ordinal <= _ORD_OF_LOWERCASE_F]):
        return char_ordinal - _ORD_OF_LOWERCASE_A_MINUS_TEN
    if all([_ORD_OF_UPPERCASE_A <= char_ordinal, char_ordinal <= _ORD_OF_UPPERCASE_F]):
        return char_ordinal - _ORD_OF_UPPERCASE_A_MINUS_TEN
    return None


def is_ascii_space_ord(char_ord: int):
    return any(
        [
            # source: see PY_CTF_SPACE in Python/pyctype.c
            all(
                [
                    char_ord >= 0x09,  # (\t \n \v \f \r)
                    char_ord <= 0x0D,
                ]
            ),
            char_ord == 0x20,  # (space)
        ]
    )


class BytesLike(Buffer, AbcString, CrossHairValue):
    _ch_select_first = staticmethod(select_first)

    def __eq__(self, other) -> bool:
        if not isinstance(other, _ALL_BYTES_TYPES):
            return False
        with NoTracing():
            my_points = buffer_to_byte_seq(self)
            other_points = buffer_to_byte_seq(other)
            if other_points is not None:
                my_points = _comparable_byte_seq(my_points)
                other_points = _comparable_byte_seq(other_points)
        if other_points is None:
            if len(self) != len(other):
                return False
            return all(map(ops.eq, self, other))
        return my_points == other_points

    def _ch_operand_points(self, operand):
        # Hook for AbcString's shared algorithms: a bytes needle/separator must
        # be a bytes-like buffer (not a plain int sequence), and its elements
        # are already its byte values.
        with NoTracing():
            byte_seq = buffer_to_byte_seq(operand)
            if byte_seq is None or byte_seq is operand:
                raise TypeError
            return byte_seq

    def _ch_search_operand_points(self, operand):
        # find/index/rindex/count also accept a single int byte value.
        if isinstance(operand, Integral):
            if any((operand < 0, operand > 255)):
                raise ValueError("byte must be in range(0, 256)")
            return [operand]
        return self._ch_operand_points(operand)

    # ---- ASCII case / whitespace transforms ------------------------------
    # Unlike str (whose case mapping needs the full Unicode tables),
    # bytes/bytearray only case-map ASCII: A-Z (0x41-0x5A) <-> a-z (0x61-0x7A).  So these stay symbolic with plain byte arithmetic,
    # overriding AbcString's realizing ``self.data.<op>()`` versions and
    # building the result through the _ch_make hook (bytes -> bytes,
    # bytearray -> bytearray).
    def _ch_swap_ascii_case(self, byte, do_lower, do_upper):
        # Branch-free per byte (see AGENTS.md: avoid forking the state space).
        # An if/elif on the symbolic byte would fork on *every* character, so
        # instead fold the case shift into one SMT expression: ``&`` (not the
        # short-circuiting ``and``) keeps it a single symbolic bool, and
        # ``0x20 * <bool>`` turns it into the 0/+-0x20 delta with no branch.
        # (``do_lower``/``do_upper`` are concrete per-op flags, so branching on
        # them is a normal Python choice, not a state-space fork.)
        delta = 0
        if do_lower:
            delta = delta + 0x20 * ((0x41 <= byte) & (byte <= 0x5A))
        if do_upper:
            delta = delta - 0x20 * ((0x61 <= byte) & (byte <= 0x7A))
        return byte + delta

    def lower(self):
        return self._ch_make(
            [self._ch_swap_ascii_case(b, True, False) for b in self._ch_codepoints]
        )

    def upper(self):
        return self._ch_make(
            [self._ch_swap_ascii_case(b, False, True) for b in self._ch_codepoints]
        )

    def swapcase(self):
        return self._ch_make(
            [self._ch_swap_ascii_case(b, True, True) for b in self._ch_codepoints]
        )

    def _ch_strip_targets(self, chars):
        # None means "ASCII whitespace"; otherwise chars must be a bytes-like
        # object (a plain int is rejected, matching CPython bytes.strip).
        return None if chars is None else self._ch_operand_points(chars)

    def _ch_is_stripped(self, byte, targets):
        if targets is None:
            return is_ascii_space_ord(byte)
        return any(byte == t for t in targets)

    def lstrip(self, chars=None):
        targets = self._ch_strip_targets(chars)
        for idx, byte in enumerate(self._ch_codepoints):
            if not self._ch_is_stripped(byte, targets):
                return self[idx:]
        return self[:0]

    def rstrip(self, chars=None):
        targets = self._ch_strip_targets(chars)
        if len(self) == 0:
            return self[:0]
        if self._ch_is_stripped(self[-1], targets):
            return self[:-1].rstrip(chars)
        return self._ch_make(self._ch_codepoints)

    def strip(self, chars=None):
        return self.lstrip(chars).rstrip(chars)

    def translate(self, table, delete=b""):
        # bytes/bytearray.translate drops every byte in ``delete`` then maps the
        # rest through a 256-byte table (None leaves them unchanged).  Realizes
        # like AbcString.translate (str): the table step is a 256-way index that
        # gains nothing from staying symbolic.  Overrides AbcString.translate,
        # whose table-only signature can't accept the (str-less) ``delete`` arg.
        with NoTracing():
            return realize(self).translate(realize(table), realize(delete))

    if version_info >= (3, 12):

        def __buffer__(self, flags: int):
            with NoTracing():
                return memoryview(realize(self))

    def _cmp_op(self, other, op) -> bool:
        # Surprisingly, none of (bytes, memoryview, array) are ordered-comparable with
        # the other types.
        # Even more surprisingly, bytearray is comparable with all types.
        other_type = type(other)
        if other_type == type(self) or other_type == bytearray:
            return op(tuple(self), tuple(other))
        else:
            raise TypeError

    def __lt__(self, other):
        return self._cmp_op(other, ops.lt)

    def __le__(self, other):
        return self._cmp_op(other, ops.le)

    def __gt__(self, other):
        return self._cmp_op(other, ops.gt)

    def __ge__(self, other):
        return self._cmp_op(other, ops.ge)

    def __bytes__(self) -> bytes:
        with NoTracing():
            return bytes(tracing_iter(self))

    def __radd__(self, left):
        with NoTracing():
            if isinstance(left, bytes):
                left = SymbolicBytes(left)
            elif isinstance(left, bytearray):
                left = SymbolicByteArray(left)
            else:
                return NotImplemented
            with ResumedTracing():
                return left.__add__(self)

    def __repr__(self):
        return repr(realize(self))

    def hex(self, sep=_MISSING, bytes_per_sep=1):
        if not isinstance(bytes_per_sep, Integral):
            raise TypeError
        if sep is _MISSING:
            return LazyIntSymbolicStr(
                [
                    make_hex_digit(byt // 16 if ishigh else byt)
                    for byt in self
                    for ishigh in (True, False)
                ]
            )
        if not isinstance(sep, str):
            raise TypeError
        if len(sep) != 1:
            raise ValueError("sep must be length 1.")
        if not sep.isascii():
            raise ValueError("sep must be ASCII")
        if bytes_per_sep >= 0:
            if bytes_per_sep == 0:
                sep = ""
                start_index = 0
                bytes_per_sep = 1
            else:
                start_index = len(self) % bytes_per_sep
        else:
            bytes_per_sep = -bytes_per_sep
            start_index = 0
        chars = []
        for idx, byt in enumerate(self, start=start_index):
            if idx != start_index and idx % bytes_per_sep == 0:
                chars.append(sep)
            low = make_hex_digit(byt)
            high = make_hex_digit(byt // 16)
            chars.append(chr(high))
            chars.append(chr(low))
        # TODO: optimize by creating a LazyIntSymbolicStr directly
        return "".join(chars)


def _bytes_data_prop(s):
    with NoTracing():
        return bytes(tracing_iter(s.inner))


def _bytearray_data_prop(s):
    with NoTracing():
        return bytearray(tracing_iter(s.inner))


class SymbolicBytes(BytesLike):
    def __init__(self, inner):
        with NoTracing():
            inner = buffer_to_byte_seq(inner)
        self.inner = inner

    def __deepcopy__(self, memo):
        return self

    def _smt_for_python_eq(self, other_value: Any) -> Optional[smt.ExprRef]:
        """See :func:`~crosshair.core.smt_for_python_eq`.

        A bytes value is an int-tuple, so comparing it with a concrete value
        reduces to the inner tuple's element constraints (like SymbolicList)."""
        if type(other_value) not in (bytes, bytearray):
            return None
        return smt_for_python_eq(self.inner, other_value)

    # TODO: find all uses of str() in AbcString and check SymbolicBytes behavior for
    # those cases.

    data = property(_bytes_data_prop)

    @property
    def _ch_codepoints(self):
        return self.inner

    def _ch_make(self, codepoints):
        with NoTracing():
            return SymbolicBytes(codepoints)

    def __ch_realize__(self):
        return bytes(tracing_iter(self.inner))

    def __ch_pytype__(self):
        return bytes

    def __hash__(self):
        return deep_realize(self).__hash__()

    def __repr__(self):
        # TODO: implement this preserving symbolics. These are the cases:
        # [9]: "\t"
        # [10]: "\n"
        # [13]: "\r"
        # [32-91]: chr(i)
        # [92]: "\\"
        # [93-126]: chr(i)
        # [else]: ["\x00"-"\xff"]
        with NoTracing():
            return repr(self.__ch_realize__())

    def __len__(self):
        return self.inner.__len__()

    def __getitem__(self, i: Union[int, slice]):
        if isinstance(i, slice):
            retseq = self.inner.__getitem__(i)
            with NoTracing():
                return SymbolicBytes(retseq)
        else:
            return self.inner.__getitem__(i)

    def __iter__(self):
        return self.inner.__iter__()

    def __copy__(self):
        with NoTracing():
            return SymbolicBytes(self.inner)

    def __add__(self, other):
        with NoTracing():
            byte_seq = buffer_to_byte_seq(other)
            if byte_seq is other:
                # plain numeric sequences can't be added to byte-like objects
                raise TypeError
            if byte_seq is None:
                return self.__ch_realize__().__add__(realize(other))
        retseq = self.inner + byte_seq
        with NoTracing():
            return SymbolicBytes(self.inner + byte_seq)

    def decode(self, encoding="utf-8", errors="strict"):
        return codecs.decode(self, encoding, errors=errors)

    maketrans = bytes.maketrans  # type: ignore[assignment]

    @classmethod
    def fromhex(cls, hexstr):
        accumulated = []
        high = None
        if not isinstance(hexstr, str):
            if is_bytes_like(hexstr) and version_info >= (3, 14):
                hexstr = LazyIntSymbolicStr(tuple(hexstr))
            else:
                raise TypeError
        for idx, ch in enumerate(hexstr):
            if not ch.isascii():
                raise ValueError(
                    f"non-hexadecimal number found in fromhex() arg at position {idx}"
                )
            chnum = ord(ch)
            if high is None and is_ascii_space_ord(chnum):
                continue
            hexdigit = parse_hex_digit(chnum)
            if hexdigit is None:
                raise ValueError(
                    f"non-hexadecimal number found in fromhex() arg at position {idx}"
                )
            if high is None:
                high = hexdigit * 16
            else:
                accumulated.append(high + hexdigit)
                high = None
        if high is not None:
            raise ValueError(
                f"non-hexadecimal number found in fromhex() arg at position {len(hexstr)}"
            )
        return SymbolicBytes(accumulated)


def _out_of_byte_range(value) -> bool:
    # any() folds the two bounds into one symbolic expression, so a symbolic
    # value forks once here rather than once per `or` operand.
    return any((value < 0, value > 255))


def _as_byte_value(value):
    """Validate a value being stored into a bytearray, matching CPython: it must
    be an integer in range(0, 256).  Keeps the (possibly symbolic) integer so a
    symbolic value forks into its in-range and ValueError paths."""
    if not isinstance(value, Integral):
        raise TypeError("an integer is required")
    if _out_of_byte_range(value):
        raise ValueError("byte must be in range(0, 256)")
    return value


def _validated_byte_values(seq):
    """Values destined for a bytearray's storage.  A bytes-like source yields its
    byte sequence as-is (its elements are already constrained to 0..255, and a
    symbolic length stays symbolic); any other iterable is validated
    element-by-element."""
    with NoTracing():
        byte_seq = buffer_to_byte_seq(seq)
        if byte_seq is not None and byte_seq is not seq:
            return byte_seq
    values = list(seq)
    if any(not isinstance(x, Integral) for x in values):
        raise TypeError("an integer is required")
    # Nesting any() over the per-element checks collapses the whole sequence's
    # range test into a single path fork instead of one per element.
    if any(_out_of_byte_range(x) for x in values):
        raise ValueError("byte must be in range(0, 256)")
    return values


def make_byte_string(creator: SymbolicFactory):
    return SymbolicBytes(SymbolicBoundedIntTuple([(0, 255)], creator.varname))


class SymbolicByteArray(BytesLike, ShellMutableSequence):  # type: ignore
    def __init__(self, byte_seq):
        assert not is_tracing()
        byte_seq = buffer_to_byte_seq(byte_seq)
        if byte_seq is None:
            raise TypeError
        super().__init__(byte_seq)

    __hash__ = None  # type: ignore
    data = property(_bytearray_data_prop)

    @property
    def _ch_codepoints(self):
        return self.inner

    def _ch_make(self, codepoints):
        with NoTracing():
            return SymbolicByteArray(codepoints)

    def __ch_realize__(self):
        return bytearray(tracing_iter(self.inner))

    def __ch_pytype__(self):
        return bytearray

    def __len__(self):
        return self.inner.__len__()

    def __getitem__(self, key):
        byte_seq_return = self.inner.__getitem__(key)
        if isinstance(key, slice):
            with NoTracing():
                return SymbolicByteArray(byte_seq_return)
        else:
            return byte_seq_return

    def _cmp_op(self, other, op) -> bool:
        if isinstance(other, _ALL_BYTES_TYPES):
            return op(tuple(self), tuple(other))
        else:
            raise TypeError

    def __add__(self, other):
        with NoTracing():
            byte_seq = buffer_to_byte_seq(other)
            if byte_seq is other:
                # plain numeric sequences can't be added to byte-like objects
                raise TypeError
            if byte_seq is None:
                raise TypeError
            with ResumedTracing():
                byte_seq = self.inner + byte_seq
            return SymbolicByteArray(byte_seq)

    def _spawn(self, items: Sequence) -> ShellMutableSequence:
        return SymbolicByteArray(items)

    def __mul__(self, count):
        return self._ch_make(self.data * count)

    def __rmul__(self, count):
        return self._ch_make(self.data * count)

    def append(self, item):
        ShellMutableSequence.append(self, _as_byte_value(item))

    def extend(self, other):
        ShellMutableSequence.extend(self, _validated_byte_values(other))

    def insert(self, index, item):
        ShellMutableSequence.insert(self, index, _as_byte_value(item))

    def __setitem__(self, key, value):
        if isinstance(key, slice):
            if is_iterable(value):  # else let super() raise the iterable TypeError
                value = _validated_byte_values(value)
        else:
            value = _as_byte_value(value)
        ShellMutableSequence.__setitem__(self, key, value)

    def decode(self, encoding="utf-8", errors="strict"):
        return codecs.decode(self, encoding, errors=errors)

    def take_bytes(self, n=None, /):
        size = len(self.inner)
        if n is None:
            n = size
        else:
            try:
                n = ops.index(n)
            except TypeError:
                raise TypeError("n must be an integer or None")
            if n < 0:
                n += size
            if n < 0 or n > size:
                raise IndexError(f"can't take {n} bytes outside size {size}")
        taken = self.inner[:n]
        del self[:n]
        with NoTracing():
            return SymbolicBytes(taken)

    maketrans = bytearray.maketrans  # type: ignore[assignment]

    @classmethod
    def fromhex(cls, hexstr):
        return SymbolicByteArray(bytes.fromhex(hexstr))


class SymbolicMemoryView(BytesLike):
    format = "B"  # type: ignore
    itemsize = 1
    ndim = 1
    strides = (1,)
    suboffsets = ()
    c_contiguous = True
    f_contiguous = True
    contiguous = True

    def __init__(self, obj):
        assert not is_tracing()
        if not isinstance(obj, (_ALL_BYTES_TYPES, BytesLike)):
            raise TypeError
        with ResumedTracing():
            objlen = len(obj)
            self.readonly = isinstance(obj, bytes)
        self.obj = obj
        self.nbytes = objlen
        self.shape = (objlen,)
        self._sliced = SliceView(obj, 0, objlen)

    def __ch_realize__(self):
        sliced = self._sliced
        obj, start, stop = self.obj, sliced.start, sliced.stop
        self.obj = obj
        ret = memoryview(realize(obj))[realize(start) : realize(stop)]
        return ret.toreadonly() if self.readonly else ret

    def __ch_deep_realize__(self, memo):
        sliced = self._sliced
        obj, start, stop = self.obj, sliced.start, sliced.stop
        self.obj = obj
        ret = memoryview(deep_realize(obj, memo))[realize(start) : realize(stop)]
        return ret.toreadonly() if self.readonly else ret

    def __ch_pytype__(self):
        return memoryview

    def _cmp_op(self, other, op) -> bool:
        # memoryview is the only bytes-like type that isn't ordered-comparable with
        # instances of its own type. But it is comparable with bytearrays!
        if isinstance(other, bytearray):
            return op(tuple(self), tuple(other))
        else:
            raise TypeError

    def __hash__(self):
        return hash(self.tobytes())

    def __setitem__(self, key, value):
        if self.readonly:
            raise TypeError
        obj, sliced = self.obj, self._sliced
        suffixlen = len(obj) - sliced.stop
        if isinstance(key, slice):
            key = compose_slices(sliced.start, suffixlen, key)
            if len(value) != len(obj[key]):
                raise ValueError
            obj[key] = value
        elif key < 0:
            obj[key - suffixlen] = value
        else:
            obj[key + sliced.start] = value

    def __getitem__(self, key):
        if isinstance(key, slice):
            newslice = self._sliced[key]
            with NoTracing():
                if isinstance(newslice, SliceView):
                    ret = SymbolicMemoryView(self.obj)
                    ret._sliced = newslice
                    ret.readonly = self.readonly
                    return ret
            # Give up when there's a step in the slice:
            return realize(self).__getitem__(key)
        else:
            return self._sliced[key]

    def __add__(self, other):
        # Bytes and bytearrays can add a memoryview, but memoryview can't add anything.
        # Yeah, it's asymetric. Shrug!
        raise TypeError

    def __len__(self) -> int:
        return self._sliced.__len__()

    def __iter__(self):
        return self._sliced.__iter__()

    def tobytes(self):
        with NoTracing():
            return SymbolicBytes(self._sliced)

    def tolist(self):
        return list(self._sliced)

    def toreadonly(self):
        with NoTracing():
            cpy = copy.copy(self)
            cpy.readonly = True
            return cpy

    def release(self):
        # This is going to be difficult to implement faithfully.
        # The mechanism by which objects track "exports" all happens at the C level.
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.release()

    def cast(self, *a):
        return realize(self).cast(*map(realize, a))


def make_memoryview(creator: SymbolicFactory) -> SymbolicMemoryView:
    if creator.space.smt_fork(desc=f"{creator.varname}_readonly"):
        return SymbolicMemoryView(creator(bytes))
    return SymbolicMemoryView(creator(bytearray))


_PYTYPE_TO_WRAPPER_TYPE = {
    # These are mappings for AtomicSymbolic values - values that we directly represent
    # as single z3 values.
    bool: ((SymbolicBool, 1.0),),
    int: ((SymbolicInt, 1.0),),
    float: ((RealBasedSymbolicFloat, 0.98), (PreciseIeeeSymbolicFloat, 0.02)),
    type: ((SymbolicType, 1.0),),
}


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


def make_callable(creator: SymbolicFactory, *type_args) -> SymbolicCallable:
    return_type = type_args[1] if type_args else object
    values = SymbolicList(creator.get_suffixed_varname(""), List[return_type])  # type: ignore
    return SymbolicCallable(values)


def make_dictionary(creator: SymbolicFactory, key_type=Any, value_type=Any):
    space, varname = creator.space, creator.varname
    if pytype_uses_heap(key_type):
        kv = proxy_for_type(
            List[Tuple[key_type, value_type]],  # type: ignore
            varname + "items",
            allow_subtypes=False,
        )
        orig_kv = kv[:]

        def ensure_keys_are_unique() -> bool:
            return len(set(deep_realize(k) for k, _ in orig_kv)) == len(orig_kv)

        space.defer_assumption("dict keys are unique", ensure_keys_are_unique)
        return SimpleDict(kv)
    return ShellMutableMap(SymbolicDict(varname, creator.pytype))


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


def make_tuple(creator: SymbolicFactory, *type_args):
    if not type_args and getattr(creator.pytype, "__args__", None) != ():
        type_args = (object, ...)  # type: ignore
    if len(type_args) == 2 and type_args[1] == ...:
        return SymbolicTuple(creator.varname, creator.pytype)
    elif type_args in ((), ((),)):
        # In python, the type for the empty tuple is written like Tuple[()]
        return ()
    else:
        return tuple(
            proxy_for_type(t, creator.varname + "_at_" + str(idx), allow_subtypes=True)
            for (idx, t) in enumerate(type_args)
        )


def make_range(creator: SymbolicFactory) -> SymbolicRange:
    step = SymbolicInt(creator.varname + "_step")
    creator.space.add(smt.distinct(step.var, _SMT_INT_ZERO))
    return SymbolicRange(creator(int, "_start"), creator(int, "_stop"), step)


def make_set(creator: SymbolicFactory, *type_args) -> ShellMutableSet:
    if type_args:
        return ShellMutableSet(creator(FrozenSet.__getitem__(*type_args)))  # type: ignore
    else:
        return ShellMutableSet(creator(FrozenSet))


def make_raiser(exc, *a) -> Callable:
    def do_raise(*ra, **rkw) -> NoReturn:
        raise exc(*a)

    return do_raise


#
# Function Patches
#


def fork_on_useful_attr_names(obj: object, name: AnySymbolicStr) -> None:
    # This function appears to do nothing at all! However, it exists to
    # force a symbolic string into useful candidate states.
    obj = realize(obj)
    for key in reversed(dir(obj)):
        # We use reverse() above to handle __dunder__ methods last.
        with ResumedTracing():
            # Double negative to make the comparison more likely to succeed:
            if not smt_not(name == key):
                return


_ascii = with_realized_args(ascii)


def _all(items: Iterable) -> Union[SymbolicBool, bool]:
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
                smt_prefix.append(item.var)
            elif not item:
                return False
        if not smt_prefix:
            return True
        return SymbolicBool(smt.and_(*smt_prefix))


def _any(items: Iterable) -> Union[SymbolicBool, bool]:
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
                smt_prefix.append(item.var)
            elif item:
                return True
        if not smt_prefix:
            return False
        return SymbolicBool(smt.or_(*smt_prefix))


_bin = with_realized_args(bin)


def _bytearray(*a):
    if len(a) <= 1:
        with NoTracing():
            if len(a) == 0:
                return SymbolicByteArray([])
            (source,) = a
            byte_seq = buffer_to_byte_seq(source)
            if byte_seq is not None:
                # We make all bytearrays symbolic when possible.
                # (concrete bytearrays are impossible to mutate symbolically)
                return SymbolicByteArray(byte_seq)
    return bytearray(*map(realize, a))


def _bytes(*a):
    with NoTracing():
        if len(a) != 1:
            return bytes(*a)  # type: ignore
        (source,) = a
        if isinstance(source, SymbolicByteArray):
            return SymbolicBytes(source.inner)
        elif isinstance(source, SymbolicBytes):
            return SymbolicBytes(source.inner)
        if is_iterable(source):
            source = list(tracing_iter(source))
            if any(isinstance(i, SymbolicIntable) for i in source):
                return SymbolicBytes(source)
        return bytes(source)


_callable = with_realized_args(callable)


def _chr(i: int) -> Union[str, LazyIntSymbolicStr]:
    if i < 0 or i > 0x10FFFF:
        raise ValueError
    with NoTracing():
        if isinstance(i, SymbolicInt):
            return LazyIntSymbolicStr([i])
    return chr(realize(i))


def _dict(arg=_MISSING, **kwargs) -> ShellMutableMap:
    if isinstance(arg, Mapping):
        newdict = ShellMutableMap(SimpleDict(list(arg.items())))
    elif arg is _MISSING:
        newdict = ShellMutableMap(SimpleDict([]))
    elif is_iterable(arg):
        keys: List = []
        key_compares: List = []
        all_items: List = []
        for pair in arg:  # NOTE: `arg` can be an iterator; scan only once
            if len(pair) != 2:
                raise ValueError
            key, val = pair
            if not is_hashable(key):
                raise ValueError
            all_items.append(pair)
            key_compares.extend(key == k for k in keys)
            keys.append(key)
        if not any(key_compares):
            simpledict = SimpleDict(all_items)
        else:  # we have one or more key conflicts:
            simpledict = SimpleDict([])
            for key, val in all_items:
                simpledict[key] = val
        newdict = ShellMutableMap(simpledict)
    else:
        raise TypeError
    newdict.update(kwargs)
    return newdict


def _eval(expr: str, _globals=None, _locals=None) -> object:
    # This is fragile: consider detecting _crosshair_wrapper(s):
    calling_frame = sys._getframe(1)
    _globals = calling_frame.f_globals if _globals is None else realize(_globals)
    _locals = calling_frame.f_locals if _locals is None else realize(_locals)
    return eval(realize(expr), _globals, _locals)


def _compile(*args, **kwargs):
    # compile() rejects a symbolic source outright; realize before compiling.
    with NoTracing():
        return compile(*deep_realize(args), **deep_realize(kwargs))


def _format(obj: object, format_spec: str = "") -> Union[str, AnySymbolicStr]:
    with NoTracing():
        if isinstance(format_spec, AnySymbolicStr):
            format_spec = realize(format_spec)
        if format_spec in ("", "s") and isinstance(obj, AnySymbolicStr):
            return obj
        obj = deep_realize(obj)
        uses_str = format_spec == "" and (
            lookup_dunder(type(obj), "__format__") is object.__dict__["__format__"]
        )
    if uses_str:
        return str(obj)
    result = invoke_dunder(obj, "__format__", format_spec)
    if result is not _MISSING:
        return result
    return format(obj, format_spec)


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
    return invoke_dunder(obj, "__hash__")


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
                        return int(realize(val))
                    else:
                        ret = (ret * base) + ch_num
                return ret
        elif isinstance(val, CrossHairValue):
            val = deep_realize(val)
            base = deep_realize(base)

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
            ret = _float(int(match.group("intpart")))
            decimal_digits = match.group("fraction")
            if decimal_digits:
                denominator = realize(len(decimal_digits))
                ret += _float(int(decimal_digits)) / (10**denominator)
            if match.group("posneg") == "-":
                ret = -ret
            return ret
    elif is_symbolic_int:
        return val.__float__()
    return float(realize(val))


def _frozenset(itr=()) -> Union[set, LinearSet]:
    if isinstance(itr, set):
        return LinearSet(itr)
    else:
        return LinearSet.check_unique_and_create(itr)


# Trick the system into believing that symbolic values are
# native types.
def _issubclass(subclass, superclass):
    with NoTracing():
        if not isinstance(subclass, (type, SymbolicType)):
            raise TypeError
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
    return _issubclass(type(obj), types)


# CPython's len() forces the return value to be a native integer.
# Avoid that requirement by making it only call __len__().
def _len(ls):
    if hasattr(ls, "__len__"):
        return ls.__len__()
    else:
        raise TypeError(f"object of type '{name_of_type(type(ls))}' has no len()")


def _map(fn, *iters, **kw):
    # Wrap the `map` callback in a pure Python lambda.
    # This de-optimization ensures that the callback can be intercepted.
    return map(lambda *a: fn(*a), *iters, **kw)


def _memoryview(source):
    with NoTracing():
        if isinstance(source, CrossHairValue):
            return SymbolicMemoryView(source)
    return memoryview(source)


def _ord(c: str) -> int:
    if len(c) != 1:
        raise TypeError
    with NoTracing():
        if isinstance(c, LazyIntSymbolicStr):
            return c._codepoints[0]
    return ord(realize(c))


def _pow(base, exp, mod=None):
    # TODO: we should be able to loosen this up a little.
    # TODO: move this into the __pow__ definitions. (different smt vars will have different needs)
    return pow(realize(base), realize(exp), realize(mod))


def _print(*a: object, **kw: Any) -> None:
    print(*deep_realize(a), **deep_realize(kw))


def _range(*a):
    return SymbolicRange(*a)


def _repr(obj: object) -> str:
    """
    post[]: True
    """
    # Skip the built-in repr if possible, because it requires the output
    # to be a native string:
    return invoke_dunder(obj, "__repr__")


def _set(itr=_MISSING) -> Union[set, ShellMutableSet]:
    with NoTracing():
        return ShellMutableSet() if itr is _MISSING else ShellMutableSet(itr)


def _setattr(obj: object, name: str, value: object) -> None:
    # TODO: we could do symbolic stuff like getattr does here!
    with NoTracing():
        if isinstance(obj, SymbolicValue):
            obj = realize(obj)
        if type(name) is AnySymbolicStr:
            name = realize(name)
        return setattr(obj, name, value)


# TODO: is this important? Feels like the builtin might do the same?
def _sorted(ls, key=None, reverse=False):
    if not is_iterable(ls):
        raise TypeError("object is not iterable")
    ret = list(ls.__iter__())
    ret.sort(key=key, reverse=realize(reverse))
    return ret


# TODO: consider what to do here
# def sum(i: Iterable[_T]) -> Union[_T, int]:
#    '''
#    post[]: _ == 0 or len(i) > 0
#    '''
#    return sum(i)


def _type(*a) -> type:
    with NoTracing():
        if len(a) == 1:
            return python_type(a[0])
    return type(*map(deep_realize, a))


#
# Patches on builtin classes
#


def _int_from_bytes(
    b: bytes, byteorder: Union[str, _Missing] = _MISSING, *, signed=False
) -> int:
    if byteorder is _MISSING:
        # byteorder defaults to "big" as of 3.11
        if version_info >= (3, 11):
            byteorder = "big"
        else:
            raise TypeError
    if not isinstance(byteorder, str):
        raise TypeError
    if byteorder == "big":
        little = False
    elif byteorder == "little":
        little = True
    else:
        raise ValueError
    b = _validated_byte_values(b)
    byteitr: Iterable[int] = reversed(b) if little else b
    val = 0
    n = realize(len(b))
    for byt in byteitr:
        val = (val * 256) + byt
    if signed and n:
        modulus = 256**n
        if val >= modulus // 2:
            val -= modulus
    return val


def _dict_repr(self):  # de-optimize
    if not isinstance(self, dict):
        raise TypeError
    contents = ", ".join([repr(k) + ": " + repr(v) for k, v in self.items()])
    return "{" + contents + "}"


def _list_index(
    self, value, start=_LIST_INDEX_START_DEFAULT, stop=_LIST_INDEX_STOP_DEFAULT
):
    with NoTracing():
        if not isinstance(self, list):
            raise TypeError
        if (
            start is not _LIST_INDEX_START_DEFAULT
            or stop is not _LIST_INDEX_STOP_DEFAULT
        ):
            self = self[start:stop]
        for idx, self_value in enumerate(self):
            with ResumedTracing():
                isequal = value == self_value
            if isequal:
                return idx
        raise ValueError


def _list_repr(self):
    # de-optimize
    if not isinstance(self, list):
        raise TypeError
    contents = ", ".join([repr(x) for x in self])
    return "[" + contents + "]"


def _dict_get(self: dict, key, default=None):
    # Special handling for when concrete dict might be indexed by a symbolic key:
    with NoTracing():
        # We might check for CrossHairValue, but we also want to cover cases where the
        # key is, for instance, a tuple with symbolic contents. Err on the side of
        # assuming the key is symbolic.
        if not isinstance(key, (int, float, str)):
            if not isinstance(self, dict):
                raise TypeError
            symbolic_self = SimpleDict(list(self.items()))
            with ResumedTracing():
                return symbolic_self.get(key, default)
    return dict.get(self, key, default)


def _join(self: _T, itr: Sequence, self_type: Type[_T], item_type: Type) -> _T:
    # An slow implementation of join for str/bytes, but describable in terms of
    # concatenation, which we can do symbolically.
    # Realizes the length of the argument but not the contents.
    if not isinstance(self, self_type):
        raise TypeError
    result = self_type()
    for idx, item in enumerate(itr):
        if not isinstance(item, item_type):
            raise TypeError
        if idx > 0:
            result = result + self  # type: ignore
        result = result + item
    return result


def _frozenset_repr(self):
    if not isinstance(self, frozenset):
        raise TypeError
    if not self:
        return "frozenset()"
    contents = ", ".join(map(repr, self))
    return "frozenset({" + contents + "})"


def _set_repr(self):
    if not isinstance(self, set):
        raise TypeError
    if not self:
        return "set()"
    contents = ", ".join(map(repr, self))
    return "{" + contents + "}"


def _isdisjoint_without_hashing(self_type: Type[AbstractSet]) -> Callable:
    native_isdisjoint = self_type.isdisjoint

    def isdisjoint(self, other):
        with NoTracing():
            self_pytype = python_type(self)
            if not issubclass(self_pytype, self_type):
                raise TypeError(
                    f"descriptor 'isdisjoint' for '{self_type.__name__}' objects "
                    f"doesn't apply to a '{name_of_type(self_pytype)}' object"
                )
            both_native = type(self) is self_type and type(other) in (set, frozenset)
        if both_native:
            return native_isdisjoint(self, other)
        for item in other:
            if item in self:
                return False
        return True

    functools.update_wrapper(isdisjoint, native_isdisjoint)
    return isdisjoint


def _str(*a) -> Union[str, AnySymbolicStr]:
    with NoTracing():
        if len(a) == 1:
            (self,) = a
            if isinstance(self, AnySymbolicStr):
                return self
            with ResumedTracing():
                result = invoke_dunder(self, "__str__")
                if not isinstance(result, str):
                    raise TypeError(
                        "__str__ returned non-string "
                        f"(type {name_of_type(type(result))})"
                    )
                return result
    return str(*a)


def _object_str(self: object) -> str:
    return invoke_dunder(self, "__repr__")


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


def _sys_intern(string: str) -> str:
    with NoTracing():
        if isinstance(string, AnySymbolicStr):
            # TODO: Revisit once IS_OP is intercepted for symbolic strings; this
            # result is not identical to other interned strings of equal value.
            return string
    return sys.intern(string)


def _str_join(self, itr) -> str:
    return _join(self, itr, self_type=str, item_type=str)


def _make_percent_format(typ: type) -> Callable:
    """Make a ``typ.__mod__`` patch that realizes the formatting arguments."""

    def percent_format(self, other):
        # Almost nobody uses percent formatting anymore, so it's
        # probably OK to realize here.
        # TODO: However, collections.namedtuple still uses percent formatting to
        # do reprs, so we should consider handling the special case when there
        # are only "%r" substitutions.
        if not isinstance(self, typ):
            raise TypeError(
                f"descriptor '__mod__' requires a '{typ.__name__}' object but "
                f"received a '{name_of_type(type(self))}'"
            )
        return self.__mod__(deep_realize(other))

    return percent_format


def _bytes_join(self, itr) -> bytes:
    return _join(self, itr, self_type=bytes, item_type=Buffer)


def _bytearray_join(self, itr) -> bytes:
    return _join(self, itr, self_type=bytearray, item_type=Buffer)


def _str_format(self, /, *a, **kw) -> Union[AnySymbolicStr, str]:
    # positional-only: str.format takes a "self" keyword field ("{self}".format(self=x))
    template = realize(self)
    return string.Formatter().format(template, *a, **kw)


def _str_format_map(self, map) -> Union[AnySymbolicStr, str]:
    template = realize(self)
    return string.Formatter().vformat(template, (), map)


def _str_startswith(self, substr, start=None, end=None) -> bool:
    with NoTracing():
        if isinstance(self, LazyIntSymbolicStr):
            with ResumedTracing():
                return self.startswith(substr, start, end)
        elif not isinstance(self, str):
            raise TypeError
        # Handle native values with native implementation:
        if type(substr) is str:
            return self.startswith(substr, start, end)
        if type(substr) is tuple:
            if all(type(s) is str for s in substr):
                return self.startswith(substr, start, end)
        symbolic_self = LazyIntSymbolicStr([ord(c) for c in self])
    return symbolic_self.startswith(substr, start, end)


def _str_contains(
    self: str, other: Union[str, AnySymbolicStr]
) -> Union[bool, SymbolicBool]:
    with NoTracing():
        if not isinstance(self, str):
            raise TypeError
        if not isinstance(other, AnySymbolicStr):
            return self.__contains__(other)
        len_to_find = realize(other.__len__())
        my_codepoints = [ord(c) for c in self]
        num_options = len(self) + 1 - len_to_find
        with ResumedTracing():
            other_codepoints: List = [ord(c) for c in other]
        other_codepoints = list(map(SymbolicInt._coerce_to_smt_sort, other_codepoints))
        codepoint_options = [
            my_codepoints[i : i + len_to_find] for i in range(num_options)
        ]
        conjunctions = (
            smt.and_(
                *(
                    smt.eq(cp1, smt.int_val(cp2))
                    for (cp1, cp2) in zip(other_codepoints, cps)
                )
            )
            for cps in codepoint_options
        )
        return SymbolicBool(smt.or_(*conjunctions))


def _tuple_repr(self):
    if not isinstance(self, tuple):
        raise TypeError
    if len(self) == 1:
        return "(" + repr(self[0]) + ",)"
    contents = ", ".join(map(repr, self))
    return "(" + contents + ")"


#
# Registrations
#


def make_registrations():

    register_type(typing.Literal, make_literal_choice)
    if typing_extensions.Literal is not typing.Literal:
        register_type(typing_extensions.Literal, make_literal_choice)
    register_type(Union, make_union_choice)

    # Types modeled in the SMT solver:

    register_type(NoneType, lambda *a: None)
    register_type(bool, make_concrete_or_symbolic(SymbolicBool))
    # register_type(int, make_concrete_or_symbolic(SymbolicInt))
    register_type(int, make_concrete_or_symbolic(SymbolicBoundedInt))
    register_type(float, make_concrete_or_symbolic(make_float))
    register_type(str, make_concrete_or_symbolic(LazyIntSymbolicStr))
    register_type(list, make_concrete_or_symbolic(SymbolicList))
    register_type(dict, make_dictionary)
    register_type(range, make_range)
    register_type(tuple, make_tuple)
    register_type(set, make_set)
    register_type(frozenset, make_concrete_or_symbolic(SymbolicFrozenSet))
    register_type(type, make_concrete_or_symbolic(SymbolicType))
    register_type(collections.abc.Callable, make_callable)

    # Most types are not directly modeled in the solver, rather they are built
    # on top of the modeled types. Such types are enumerated here:

    register_type(object, lambda p: SymbolicObject(p.varname, object))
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

    register_type(NamedTuple, lambda p, *t: p(Tuple.__getitem__(tuple(t))))

    # re.Pattern and re.Match are registered in relib.py.

    # Text: (elsewhere - identical to str)
    register_type(bytes, make_byte_string)
    register_type(bytearray, lambda p: SymbolicByteArray(p(bytes)))
    register_type(memoryview, make_memoryview)
    # AnyStr,  (it's a type var)

    register_type(typing.BinaryIO, lambda p: io.BytesIO(p(bytes)))
    # TODO: handle Any/AnyStr with a custom class that accepts str/bytes interchangably?:
    register_type(
        typing.IO, lambda p, t=Any: p(BinaryIO) if t == "bytes" else p(TextIO)
    )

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
    register_patch(chr, _chr)
    register_patch(eval, _eval)
    register_patch(compile, _compile)
    register_patch(filter, _filter)
    register_patch(format, _format)
    register_patch(getattr, _getattr)
    register_patch(hasattr, _hasattr)
    register_patch(hash, _hash)
    register_patch(hex, with_realized_args(hex))
    register_patch(isinstance, _isinstance)
    register_patch(issubclass, _issubclass)
    register_patch(len, _len)
    register_patch(ord, _ord)
    register_patch(map, _map)
    register_patch(pow, _pow)
    register_patch(print, _print)
    register_patch(repr, _repr)
    register_patch(setattr, _setattr)
    register_patch(sorted, _sorted)
    register_patch(type, _type)

    # Patches on constructors
    register_patch(bytearray, _bytearray)
    register_patch(bytes, _bytes)
    register_patch(dict, _dict)
    register_patch(float, _float)
    register_patch(frozenset, _frozenset)
    register_patch(int, _int)
    register_patch(memoryview, _memoryview)
    register_patch(range, _range)
    register_patch(set, _set)

    # Patches on str
    # Note that we even patch methods with no arguments like str.isspace() - this
    # handles (unlikely) situations like str.isspace(<symbolic string>).
    names_to_str_patch = [
        "capitalize",
        "casefold",
        "center",
        "count",
        "endswith",
        "expandtabs",
        "find",
        # TODO patch str.format str.format_map?
        "index",
        "isalnum",
        "isalpha",
        "isascii",
        "isdecimal",
        "isdigit",
        "isidentifier",
        "islower",
        "isnumeric",
        "isprintable",
        "isspace",
        "istitle",
        "isupper",
        # TODO patch str.join?
        "ljust",
        "lower",
        "lstrip",
        "partition",
        "replace",
        "rfind",
        "rindex",
        "rjust",
        "rpartition",
        "rstrip",
        "splitlines",
        # TODO: patch startswith?
        "strip",
        "swapcase",
        "title",
        "translate",
        "upper",
        "zfill",
        "removeprefix",
        "removesuffix",
    ]
    for name in names_to_str_patch:
        assert hasattr(str, name), f"'{name}' not on str"
        orig_impl = getattr(str, name)
        register_patch(orig_impl, with_symbolic_self(LazyIntSymbolicStr, orig_impl))
        if hasattr(bytes, name):
            bytes_orig_impl = getattr(bytes, name)
            register_patch(bytes_orig_impl, with_realized_args(bytes_orig_impl))

    register_patch(str, _str)
    register_patch(object.__dict__["__str__"], _object_str)
    register_patch(sys.intern, _sys_intern)
    register_patch(str.encode, with_realized_args(str.encode))
    register_patch(str.format, _str_format)
    register_patch(str.format_map, _str_format_map)
    register_patch(str.startswith, _str_startswith)
    register_patch(str.__contains__, _str_contains)
    register_patch(str.join, _str_join)
    register_patch(str.maketrans, with_realized_args(str.maketrans, deep=True))
    register_patch(str.__repr__, with_symbolic_self(LazyIntSymbolicStr, str.__repr__))
    register_patch(str.__mod__, _make_percent_format(str))
    register_patch(bytes.__mod__, _make_percent_format(bytes))
    register_patch(bytearray.__mod__, _make_percent_format(bytearray))

    # Patches on bytes
    register_patch(bytes.join, _bytes_join)
    register_patch(bytes.fromhex, SymbolicBytes.fromhex)
    register_patch(bytes.maketrans, with_realized_args(bytes.maketrans, deep=True))

    # Patches on bytearrays
    register_patch(bytearray.join, _bytearray_join)
    register_patch(bytearray.fromhex, SymbolicByteArray.fromhex)
    register_patch(
        bytearray.maketrans, with_realized_args(bytearray.maketrans, deep=True)
    )

    # Patches on list
    register_patch(list.__len__, with_checked_self(list, "__len__"))
    register_patch(list.__repr__, _list_repr)
    register_patch(list.copy, with_checked_self(list, "copy"))
    register_patch(list.index, _list_index)
    register_patch(list.pop, with_checked_self(list, "pop"))

    # Patches on dict
    register_patch(dict.__len__, with_checked_self(dict, "__len__"))
    register_patch(dict.__repr__, _dict_repr)
    register_patch(dict.copy, with_checked_self(dict, "copy"))
    register_patch(dict.items, with_checked_self(dict, "items"))
    register_patch(dict.keys, with_checked_self(dict, "keys"))
    # TODO: dict.update (concrete w/ symbolic argument), __getitem__, & more?
    register_patch(dict.get, _dict_get)
    register_patch(dict.values, with_checked_self(dict, "values"))

    # Patches on range
    register_patch(
        range.__contains__, with_symbolic_self(SymbolicRange, range.__contains__)
    )
    register_patch(
        range.__getitem__, with_symbolic_self(SymbolicRange, range.__getitem__)
    )
    register_patch(range.count, with_symbolic_self(SymbolicRange, range.count))
    register_patch(range.index, with_symbolic_self(SymbolicRange, range.index))

    # Patches on set/frozenset
    register_patch(set.__repr__, _set_repr)
    register_patch(frozenset.__repr__, _frozenset_repr)
    register_patch(set.copy, with_checked_self(set, "copy"))
    register_patch(frozenset.copy, with_checked_self(frozenset, "copy"))
    register_patch(set.pop, with_checked_self(set, "pop"))
    for set_like_type in (set, frozenset, type({}.keys()), type({}.items())):
        register_patch(
            set_like_type.isdisjoint, _isdisjoint_without_hashing(set_like_type)
        )

    # Patches on int
    register_patch(int.__repr__, with_checked_self(int, "__repr__"))
    register_patch(int.as_integer_ratio, with_checked_self(int, "as_integer_ratio"))
    if version_info >= (3, 10):
        register_patch(int.bit_count, with_checked_self(int, "bit_count"))
    register_patch(int.bit_length, with_checked_self(int, "bit_length"))
    register_patch(int.conjugate, with_checked_self(int, "conjugate"))
    register_patch(int.from_bytes, _int_from_bytes)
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

    # Patches on tuples
    register_patch(tuple.__repr__, _tuple_repr)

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
