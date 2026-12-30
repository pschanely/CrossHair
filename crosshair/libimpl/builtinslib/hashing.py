import sys
from typing import Callable, Dict, List, Tuple

from crosshair import smt
from crosshair.core import deep_realize, hashes_like_tuple, realize
from crosshair.libimpl.builtinslib import (
    SymbolicBool,
    SymbolicFloat,
    SymbolicInt,
    invoke_dunder,
)
from crosshair.libimpl.builtinslib.byteslike import SymbolicBytes
from crosshair.libimpl.builtinslib.strings import AnySymbolicStr
from crosshair.statespace import context_statespace
from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import ATOMIC_IMMUTABLE_TYPES

_HASH_MIN = -(2 ** (sys.hash_info.width - 1))
_HASH_MAX = 2 ** (sys.hash_info.width - 1) - 1
_HASH_MODULUS = sys.hash_info.modulus
_UHASH_MASK = 2**sys.hash_info.width - 1

_XXPRIME_1 = 11400714785074694791
_XXPRIME_2 = 14029467366897019727
_XXPRIME_5 = 2870177450012600261

_DEFERRABLE_LEAF_TYPES = (AnySymbolicStr, SymbolicBytes, SymbolicFloat)


class DeferredHashes:
    def __init__(self, solver):
        self.by_id: Dict[int, Tuple[object, SymbolicInt]] = {}


def _int_hash_expr(value: smt.ExprRef) -> smt.ExprRef:
    modulus = smt.int_val(_HASH_MODULUS)
    reduced = smt.ite(
        smt.ge(value, smt.int_val(0)),
        smt.mod(value, modulus),
        smt.neg(smt.mod(smt.neg(value), modulus)),
    )
    return smt.ite(smt.eq(reduced, smt.int_val(-1)), smt.int_val(-2), reduced)


def _hash_result_expr(value: smt.ExprRef) -> smt.ExprRef:
    """The hash that ``hash()`` produces when ``__hash__`` returns ``value``."""
    in_range = smt.and_(
        smt.le(smt.int_val(_HASH_MIN), value), smt.le(value, smt.int_val(_HASH_MAX))
    )
    return smt.ite(
        in_range,
        smt.ite(smt.eq(value, smt.int_val(-1)), smt.int_val(-2), value),
        _int_hash_expr(value),
    )


def tuple_hash_of_item_hashes(item_hashes: List[int]) -> int:
    """Compute ``hash(t)`` for a tuple ``t`` whose items hash to ``item_hashes``."""
    acc = _XXPRIME_5
    for item_hash in item_hashes:
        acc = (acc + (item_hash & _UHASH_MASK) * _XXPRIME_2) & _UHASH_MASK
        acc = ((acc << 31) | (acc >> 33)) & _UHASH_MASK
        acc = (acc * _XXPRIME_1) & _UHASH_MASK
    acc = (acc + (len(item_hashes) ^ (_XXPRIME_5 ^ 3527539))) & _UHASH_MASK
    if acc == _UHASH_MASK:
        return 1546275796
    return acc - (_UHASH_MASK + 1) if acc > _HASH_MAX else acc


def _deferred_hash(obj: object, compute_real_hash: Callable[[], int]) -> SymbolicInt:
    space = context_statespace()
    deferred = space.extra(DeferredHashes)
    entry = deferred.by_id.get(id(obj))
    if entry is not None:
        return entry[1]
    result = SymbolicInt("hash" + space.uniq())
    space.add(smt.le(smt.int_val(_HASH_MIN), result.var))
    space.add(smt.le(result.var, smt.int_val(_HASH_MAX)))
    space.add(smt.not_(smt.eq(result.var, smt.int_val(-1))))
    deferred.by_id[id(obj)] = (obj, result)

    def check() -> bool:
        return result == compute_real_hash()

    space.defer_assumption("hash matches realized value", check)
    return result


def probing_hash(obj: object) -> int:
    """
    Compute ``hash(obj)`` without realizing symbolics.

    Symbolic strings, bytes, and floats (and tuples containing them) get fresh
    symbolic hashes, which are checked against the realized values when the path
    ends.
    """
    with NoTracing():
        obj_type = type(obj)
        if obj_type in ATOMIC_IMMUTABLE_TYPES:
            return hash(obj)
        if isinstance(obj, SymbolicBool):
            return SymbolicInt(smt.ite(obj.var, smt.int_val(1), smt.int_val(0)))  # type: ignore
        if isinstance(obj, SymbolicInt) and obj.python_type is int:
            return SymbolicInt(_int_hash_expr(obj.var))  # type: ignore
        if isinstance(obj, _DEFERRABLE_LEAF_TYPES):
            return _deferred_hash(obj, lambda: hash(deep_realize(obj)))  # type: ignore
        if hashes_like_tuple(obj):
            with ResumedTracing():
                item_hashes = [hash(item) for item in tuple.__iter__(obj)]  # type: ignore
            if all(type(h) is int for h in item_hashes):
                return tuple_hash_of_item_hashes(item_hashes)  # type: ignore
            return _deferred_hash(  # type: ignore
                obj,
                lambda: tuple_hash_of_item_hashes([realize(h) for h in item_hashes]),
            )
    result = invoke_dunder(obj, "__hash__")
    with NoTracing():
        if isinstance(result, SymbolicInt):
            return SymbolicInt(_hash_result_expr(result.var))  # type: ignore
        if not isinstance(result, int):
            raise TypeError("__hash__ method should return an integer")
        if result == -1 or not (_HASH_MIN <= result <= _HASH_MAX):
            return hash(result)
        return int(result)
