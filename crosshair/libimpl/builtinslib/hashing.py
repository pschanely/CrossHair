import sys
from typing import Callable, Dict, List, Tuple

from crosshair import smt
from crosshair.core import deep_realize, hashes_like_tuple, realize, register_patch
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
from crosshair.util import ATOMIC_IMMUTABLE_TYPES, IgnoreAttempt, is_hashable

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
        self.unsettled: List[Tuple[SymbolicInt, Callable[[], int]]] = []
        self.patched_dunder_depth = 0
        self.listening = False

    def settle_before_use(self, expr: smt.ExprRef, is_realization: bool) -> None:
        if not self.unsettled:
            return
        if not smt.mentions_any(expr, [h.var for h, _ in self.unsettled]):
            return
        if not is_realization:
            space = context_statespace()
            if not (space.is_possible(expr) and space.is_possible(smt.not_(expr))):
                return
        self.settle_all()

    def settle_all(self) -> bool:
        with NoTracing():
            space = context_statespace()
            unsettled, self.unsettled = self.unsettled, []
            for symbolic_hash, compute_real_hash in unsettled:
                with ResumedTracing():
                    real_hash = compute_real_hash()
                settled = smt.eq(symbolic_hash.var, smt.int_val(real_hash))
                if not space.is_possible(settled):
                    raise IgnoreAttempt("deferred hash is inconsistent")
                space.add(settled)
        return True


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


def _caller_may_receive_symbolic_hash() -> bool:
    # A `__hash__` method may be invoked by native code (for example, a real
    # dict), which requires a real int back.
    caller = sys._getframe(2)
    if caller.f_code.co_name != "__hash__":
        return True
    return context_statespace().extra(DeferredHashes).patched_dunder_depth > 0


def _deferred_hash(obj: object, compute_real_hash: Callable[[], int]) -> SymbolicInt:
    space = context_statespace()
    deferred = space.extra(DeferredHashes)
    entry = deferred.by_id.get(id(obj))
    if entry is not None:
        return entry[1]
    if not deferred.listening:
        deferred.listening = True
        space.branch_listeners.append(deferred.settle_before_use)
        space.defer_assumption("deferred hashes are consistent", deferred.settle_all)
    result = SymbolicInt("hash" + space.uniq())
    space.add(smt.le(smt.int_val(_HASH_MIN), result.var))
    space.add(smt.le(result.var, smt.int_val(_HASH_MAX)))
    space.add(smt.not_(smt.eq(result.var, smt.int_val(-1))))
    deferred.by_id[id(obj)] = (obj, result)
    deferred.unsettled.append((result, compute_real_hash))
    return result


def _hash(obj: object) -> int:
    with NoTracing():
        if not is_hashable(obj):
            return hash(obj)  # error in the native way
        obj_type = type(obj)
        if obj_type in ATOMIC_IMMUTABLE_TYPES:
            return hash(obj)
        if isinstance(obj, SymbolicBool):
            return SymbolicInt(smt.ite(obj.var, smt.int_val(1), smt.int_val(0)))  # type: ignore
        if isinstance(obj, SymbolicInt) and obj.python_type is int:
            return SymbolicInt(_int_hash_expr(obj.var))  # type: ignore
        if isinstance(obj, _DEFERRABLE_LEAF_TYPES):
            if _caller_may_receive_symbolic_hash():
                return _deferred_hash(obj, lambda: hash(deep_realize(obj)))  # type: ignore
        elif hashes_like_tuple(obj) and _caller_may_receive_symbolic_hash():
            with ResumedTracing():
                item_hashes = [_hash(item) for item in tuple.__iter__(obj)]  # type: ignore
            if all(type(h) is int for h in item_hashes):
                return tuple_hash_of_item_hashes(item_hashes)  # type: ignore
            return _deferred_hash(  # type: ignore
                obj,
                lambda: tuple_hash_of_item_hashes([realize(h) for h in item_hashes]),
            )
        deferred = context_statespace().extra(DeferredHashes)
        deferred.patched_dunder_depth += 1
    try:
        result = invoke_dunder(obj, "__hash__")
    finally:
        deferred.patched_dunder_depth -= 1
    with NoTracing():
        if isinstance(result, SymbolicInt):
            return SymbolicInt(_hash_result_expr(result.var))  # type: ignore
        if not isinstance(result, int):
            raise TypeError("__hash__ method should return an integer")
        if result == -1 or not (_HASH_MIN <= result <= _HASH_MAX):
            return hash(result)
        return int(result)


def make_registrations() -> None:
    register_patch(hash, _hash)
