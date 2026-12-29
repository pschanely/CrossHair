import collections.abc
import copy
import operator as ops
from abc import ABCMeta
from typing import List, Optional, Type, Union

from crosshair import smt
from crosshair.copyext import CopyMode, deepcopyext, memoize_copy
from crosshair.core import (
    SymbolicFactory,
    iter_types,
    proxy_for_type,
    realize,
    register_type,
    with_uniform_probabilities,
)
from crosshair.libimpl.builtinslib import (
    AtomicSymbolicValue,
    SymbolicBool,
    SymbolicValue,
    make_concrete_or_symbolic,
    origin_of,
    register_atomic_representations,
)
from crosshair.libimpl.builtinslib.sequences import SymbolicList
from crosshair.objectproxy import ObjectProxy
from crosshair.statespace import context_statespace
from crosshair.tracers import NoTracing, ResumedTracing, Untracable, is_tracing
from crosshair.type_repo import PYTYPE_SORT, SymbolicTypeRepository
from crosshair.util import (
    ATOMIC_IMMUTABLE_TYPES,
    CrossHairInternal,
    CrosshairUnsupported,
    CrossHairValue,
    IgnoreAttempt,
    assert_tracing,
    ch_stack,
    debug,
)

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

    @property  # type: ignore
    def __annotations__(self):  # type: ignore
        return self._realized().__annotations__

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


def make_callable(creator: SymbolicFactory, *type_args) -> SymbolicCallable:
    return_type = type_args[1] if type_args else object
    values = SymbolicList(creator.get_suffixed_varname(""), List[return_type])  # type: ignore
    return SymbolicCallable(values)


def make_registrations() -> None:
    register_atomic_representations(type, ((SymbolicType, 1.0),))
    register_type(type, make_concrete_or_symbolic(SymbolicType))
    register_type(collections.abc.Callable, make_callable)  # type: ignore
    register_type(object, lambda p: SymbolicObject(p.varname, object))
