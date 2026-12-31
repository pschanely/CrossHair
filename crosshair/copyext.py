import sys

if sys.version_info >= (3, 14):
    from copy import _atomic_types
else:
    from copy import _deepcopy_atomic  # type: ignore
from copy import (  # type: ignore
    Error,
    _deepcopy_dict,
    _deepcopy_dispatch,
    _deepcopy_list,
    _deepcopy_tuple,
    _keep_alive,
    _reconstruct,
)
from copyreg import dispatch_table  # type: ignore
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import (
    CrossHairInternal,
    IdKeyedDict,
    NotDeterministic,
    assert_tracing,
    ch_stack,
    debug,
    name_of_type,
    wrapped_mapping,
)

_MISSING = object


class CopyMode(int, Enum):
    REGULAR = 0
    BEST_EFFORT = 1  # Shares objects that cannot be copied; see copy_failures()
    REALIZE = 2


class CopyFailure(NamedTuple):
    typ: type
    exc: Exception

    def __str__(self) -> str:
        return f"{name_of_type(type(self.exc))}: {self.exc}"


class LazyCopySource:
    """
    An object whose copies create parts of themselves later.

    Failures to copy those parts accumulate in `copy_failures`.
    """

    copy_failures: List[CopyFailure]


class _CopyLog:
    def __init__(self) -> None:
        self.failures: List[CopyFailure] = []
        self.lazy_sources: List[LazyCopySource] = []


_COPY_LOG_KEY = id(_CopyLog)


def _copy_log(memo: Dict) -> _CopyLog:
    log = memo.get(_COPY_LOG_KEY)
    if log is None:
        log = memo[_COPY_LOG_KEY] = _CopyLog()
    return log


def memoize_copy(obj: object, cpy: object, memo: Dict) -> None:
    """Record `cpy` as the copy of `obj` (for use in `__deepcopy__` implementations)."""
    memo[id(obj)] = cpy
    _keep_alive(obj, memo)


def note_lazy_copy_source(source: LazyCopySource, memo: Dict) -> None:
    """Make the failures of `source` count as failures of copies made with `memo`."""
    _copy_log(memo).lazy_sources.append(source)


def copy_failures(memo: Dict) -> List[CopyFailure]:
    """
    Get the failures of the best-effort copies made with `memo`.

    Includes failures that lazy parts of those copies have recorded so far.
    """
    log: Optional[_CopyLog] = memo.get(_COPY_LOG_KEY)
    if log is None:
        return []
    result = list(log.failures)
    for source in log.lazy_sources:
        result.extend(source.copy_failures)
    return result


# We need to be able to realize some types that are not deep-copyable.
# Such realization overrides are defined here.
# TODO: This capability should probably be something that plugins can extend
_DEEP_REALIZATION_OVERRIDES = IdKeyedDict()
_DEEP_REALIZATION_OVERRIDES[MappingProxyType] = lambda p, m: MappingProxyType(
    deepcopyext(wrapped_mapping(p), CopyMode.REALIZE, m)
)
_DEEP_REALIZATION_OVERRIDES[type({}.items())] = lambda p, m: deepcopyext(
    p.mapping, CopyMode.REALIZE, m
).items()
_DEEP_REALIZATION_OVERRIDES[type({}.keys())] = lambda p, m: deepcopyext(
    p.mapping, CopyMode.REALIZE, m
).keys()
_DEEP_REALIZATION_OVERRIDES[type({}.values())] = lambda p, m: deepcopyext(
    p.mapping, CopyMode.REALIZE, m
).values()


def register_deep_realization(typ: type, realizer: Callable[[Any, Dict], Any]) -> None:
    """Make deep realization of exact ``typ`` instances return ``realizer(obj, memo)``."""
    _DEEP_REALIZATION_OVERRIDES[typ] = realizer


@assert_tracing(False)
def deepcopyext(obj: object, mode: CopyMode, memo: Dict) -> Any:
    objid = id(obj)
    cpy = memo.get(objid, _MISSING)
    if cpy is not _MISSING:
        if objid not in map(id, memo.get(id(memo), ())):
            # we are trying to return some value that was not kept alive;
            # it may have been garbage collected and replaced.
            raise CrossHairInternal("Possibly transient value found in memo")
        return cpy
    _keep_alive(obj, memo)
    cpy = _deepcopy_unmemoized(obj, mode, memo)
    memo[objid] = cpy
    return cpy


def _deepcopy_unmemoized(obj: object, mode: CopyMode, memo: Dict) -> Any:
    deepconstruct_obj = obj
    if mode == CopyMode.REALIZE:
        cls = type(obj)
        if hasattr(cls, "__ch_deep_realize__"):
            return obj.__ch_deep_realize__(memo)  # type: ignore
        elif hasattr(cls, "__ch_realize__"):
            # Do shallow realization here, and then fall through to
            # _deepconstruct below.
            deepconstruct_obj = obj.__ch_realize__()  # type: ignore
            # this transient object may be inserted into memo below
            _keep_alive(deepconstruct_obj, memo)
        else:
            realization_override = _DEEP_REALIZATION_OVERRIDES.get(cls)
            if realization_override:
                return realization_override(obj, memo)
    try:
        return _deepconstruct(deepconstruct_obj, mode, memo)
    except Exception as exc:
        if (
            mode == CopyMode.REGULAR
            or isinstance(exc, NotDeterministic)
            or (mode == CopyMode.REALIZE and not isinstance(exc, TypeError))
        ):
            raise
        debug(
            "Cannot copy object of type",
            type(obj),
            "ignoring",
            type(exc),
            ":",
            str(exc),
            "at",
            ch_stack(currently_handling=exc),
        )
        if mode == CopyMode.BEST_EFFORT:
            _copy_log(memo).failures.append(CopyFailure(type(obj), exc))
        return deepconstruct_obj


if sys.version_info >= (3, 14):

    def lookup_dispatch(cls: type) -> Callable:
        if cls in _atomic_types:
            return lambda obj, memo: obj
        return _deepcopy_dispatch.get(cls)

else:

    def lookup_dispatch(cls: type) -> Callable:
        return _deepcopy_dispatch.get(cls)


_OBJECT_GETSTATE = getattr(object, "__getstate__", None)


def _reduces_without_user_code(cls: type) -> bool:
    return (
        getattr(cls, "__reduce__") is object.__reduce__
        and getattr(cls, "__reduce_ex__") is object.__reduce_ex__
        and getattr(cls, "__getstate__", None) is _OBJECT_GETSTATE
        and not hasattr(cls, "__getnewargs_ex__")
        and not hasattr(cls, "__getnewargs__")
    )


def _deepconstruct(obj: object, mode: CopyMode, memo: Dict):
    cls = type(obj)

    def subdeepcopy(obj: object, memo: Dict):
        return deepcopyext(obj, mode, memo)

    creator = lookup_dispatch(cls)
    if creator is not None:
        if creator in (_deepcopy_dict, _deepcopy_list, _deepcopy_tuple):
            return creator(obj, memo, deepcopy=subdeepcopy)
        else:
            # TODO: We loose subdeepcopy in this case - won't
            # that make e.g. deep_realize be too shallow?
            return creator(obj, memo)
    if isinstance(obj, type):
        return obj
    if mode != CopyMode.REALIZE and hasattr(obj, "__deepcopy__"):
        with ResumedTracing():
            return obj.__deepcopy__(memo)  # type: ignore
    if cls in dispatch_table:
        to_call = dispatch_table[cls]
        call_args: Tuple = (obj,)
    elif hasattr(cls, "__reduce_ex__"):
        to_call = getattr(cls, "__reduce_ex__")
        call_args = (obj, 4)
    elif hasattr(cls, "__reduce__"):
        to_call = getattr(cls, "__reduce__")
        call_args = (obj,)
    else:
        raise Error("un(deep)copyable object of type %s" % cls)
    if _reduces_without_user_code(cls):
        reduct = to_call(*call_args)
    else:
        with ResumedTracing():
            reduct = to_call(*call_args)
    if isinstance(reduct, str):
        return obj
    if mode == CopyMode.REALIZE:
        return _reconstruct(obj, memo, *reduct, deepcopy=subdeepcopy)

    def untraced_subdeepcopy(obj: object, memo: Dict):
        with NoTracing():
            return subdeepcopy(obj, memo)

    with ResumedTracing():
        return _reconstruct(obj, memo, *reduct, deepcopy=untraced_subdeepcopy)
