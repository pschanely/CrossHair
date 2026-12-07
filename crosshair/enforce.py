import contextlib
import copy
import functools
import os
from dataclasses import replace
from types import FrameType
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Set, Tuple

from crosshair.condition_parser import (
    ConditionParser,
    Conditions,
    NoEnforce,
    fn_globals,
    get_current_parser,
)
from crosshair.fnutil import FunctionInfo
from crosshair.statespace import prefer_true
from crosshair.tracers import COMPOSITE_TRACER, NoTracing, ResumedTracing, TracingModule
from crosshair.util import AttributeHolder

# [Pre|Post]conditionFailed exceptions extend BaseException just to reduce the
# possibility that end-user code accidentally handles them.


class PreconditionFailed(BaseException):
    pass


class PostconditionFailed(BaseException):
    pass


def WithEnforcement(fn: Callable) -> Callable:
    """
    Ensure conditions are enforced on the given callable.

    Enforcement is normally disabled when calling from some internal files, for
    performance reasons. Use WithEnforcement to ensure it is enabled anywhere.
    """

    # This local function has a special name that we look for while tracing
    # (see the wants_codeobj method below):
    def _crosshair_with_enforcement(*a, **kw):
        return fn(*a, **kw)

    return _crosshair_with_enforcement


def manual_constructor(typ: type):
    def manually_construct(*a, **kw):
        obj = WithEnforcement(typ.__new__)(typ, *a, **kw)  # object.__new__(typ)
        with NoTracing():
            # Python does not invoke __init__ if __new__ returns an object of another type
            # https://docs.python.org/3/reference/datamodel.html#object.__new__
            if isinstance(obj, typ):
                with ResumedTracing():
                    WithEnforcement(obj.__init__)(*a, **kw)  # type: ignore
        return obj

    return manually_construct


_MISSING = object()


def EnforcementWrapper(
    fn: Callable,
    conditions: Conditions,
    enforced: "EnforcedConditions",
    first_arg: object,
) -> Callable:
    signature = conditions.sig

    def _crosshair_wrapper(*a, **kw):
        with NoTracing():
            fns_enforcing = enforced.fns_enforcing
            if fns_enforcing is None or fn in fns_enforcing:
                with ResumedTracing():
                    return fn(*a, **kw)
            with enforced.currently_enforcing(fn):
                # debug("Calling enforcement wrapper ", fn.__name__, signature)
                bound_args = signature.bind(*a, **kw)
                bound_args.apply_defaults()
                old = {}
                mutable_args = conditions.mutable_args
                mutable_args_remaining = (
                    set(mutable_args) if mutable_args is not None else set()
                )
                for argname, argval in bound_args.arguments.items():
                    try:
                        # TODO: reduce the type realizations when argval is a SymbolicObject
                        old[argname] = copy.copy(argval)
                    except TypeError as exc:  # for uncopyables
                        pass
                    if argname in mutable_args_remaining:
                        mutable_args_remaining.remove(argname)
                if mutable_args_remaining:
                    raise PostconditionFailed(
                        'Unrecognized mutable argument(s) in postcondition: "{}"'.format(
                            ",".join(mutable_args_remaining)
                        )
                    )
                for precondition in conditions.pre:
                    # debug(' precondition eval ', precondition.expr_source)
                    # TODO: is fn_globals required here?
                    with ResumedTracing():
                        if not precondition.evaluate(bound_args.arguments):
                            raise PreconditionFailed(
                                f'Precondition "{precondition.expr_source}" was not satisfied '
                                f'before calling "{fn.__name__}"'
                            )
            with enforced.currently_executing(conditions.fn):
                with ResumedTracing():
                    ret = fn(*a, **kw)
            with enforced.currently_enforcing(fn):
                if fn.__name__ in ("__init__", "__new__"):
                    old["self"] = a[0]
                lcls = {
                    **bound_args.arguments,
                    "__return__": ret,
                    "_": ret,
                    "__old__": AttributeHolder(old),
                }
                args = {**fn_globals(fn), **lcls}
                for postcondition in conditions.post:
                    # debug('Checking postcondition ', postcondition.expr_source, ' on ', fn)
                    if not postcondition.evaluate:
                        continue
                    with ResumedTracing():
                        postcondition_ok = postcondition.evaluate(args)
                    if not prefer_true(postcondition_ok):
                        raise PostconditionFailed(
                            "Postcondition failed at {}:{}".format(
                                postcondition.filename, postcondition.line
                            )
                        )
            # debug("Completed enforcement wrapper ", fn)
            return ret

    functools.update_wrapper(_crosshair_wrapper, fn)
    return _crosshair_wrapper


_MISSING = object()


_FILE_SUFFIXES_WITHOUT_ENFORCEMENT: Tuple[str, ...] = (
    "/ast.py",
    "/crosshair/libimpl/builtinslib.py",
    "/crosshair/core.py",
    "/crosshair/condition_parser.py",
    "/crosshair/enforce.py",
    "/crosshair/util.py",
    "/crosshair/fnutil.py",
    "/crosshair/statespace.py",
    "/crosshair/tracers.py",
    "/z3.py",
    "/z3core.py",
    "/z3printer.py",
    "/z3types.py",
    "/copy.py",
    "/inspect.py",
    "/re.py",
    "/copyreg.py",
    "/sre_parse.py",
    "/sre_compile.py",
    "/traceback.py",
    "/contextlib.py",
    "/linecache.py",
    "/collections/__init__.py",
    "/enum.py",
    "/typing.py",
)

if os.name == "nt":
    # Hacky platform-independence for performance reasons.
    # (not sure whether there are landmines here?)
    _FILE_SUFFIXES_WITHOUT_ENFORCEMENT = tuple(
        p.replace("/", "\\") for p in _FILE_SUFFIXES_WITHOUT_ENFORCEMENT
    )


class EnforcedConditions(TracingModule):
    def __init__(
        self,
        condition_parser: Optional[ConditionParser] = None,
        interceptor=lambda x: x,
    ):
        super().__init__()
        self.condition_parser = (
            get_current_parser() if condition_parser is None else condition_parser
        )
        self.interceptor = interceptor
        self.fns_enforcing: Optional[Set[Callable]] = None
        self.running_wrapped_functions: List[Set[int]] = []
        self.codeobj_cache: Dict[object, bool] = {}

    @contextlib.contextmanager
    def currently_enforcing(self, fn: Callable):
        if self.fns_enforcing is None:
            yield None
        else:
            self.fns_enforcing.add(fn)
            try:
                yield None
            finally:
                self.fns_enforcing.remove(fn)

    @contextlib.contextmanager
    def currently_executing(self, fn: Callable) -> Iterator[None]:
        """Track functions whose copied contracts are checked on the outer call."""
        wrapped_functions: Set[int] = set()
        current_fn = getattr(fn, "__func__", fn)
        seen_functions = {id(current_fn)}
        while True:
            wrapped_fn = getattr(current_fn, "__dict__", {}).get("__wrapped__")
            if wrapped_fn is None:
                break
            current_fn = getattr(wrapped_fn, "__func__", wrapped_fn)
            function_id = id(current_fn)
            if function_id in seen_functions:
                break
            seen_functions.add(function_id)
            wrapped_functions.add(function_id)

        if not wrapped_functions:
            yield None
            return

        self.running_wrapped_functions.append(wrapped_functions)
        try:
            yield None
        finally:
            self.running_wrapped_functions.pop()

    def is_wrapped_function(self, fn: Callable) -> bool:
        """Whether fn is an implementation behind an executing wrapper."""
        fn = getattr(fn, "__func__", fn)
        function_id = id(fn)
        return any(
            function_id in wrapped_functions
            for wrapped_functions in self.running_wrapped_functions
        )

    # TODO: replace this with PushedModule(EnforcedConditions)?
    @contextlib.contextmanager
    def enabled_enforcement(self):
        prev = self.fns_enforcing
        assert prev is None
        self.fns_enforcing = set()
        COMPOSITE_TRACER.push_module(self)

        try:
            yield None
        finally:
            self.fns_enforcing = prev
            COMPOSITE_TRACER.pop_config(self)

    def wants_codeobj(self, codeobj) -> bool:
        name = codeobj.co_name
        if name == "_crosshair_with_enforcement":
            return True
        fname = codeobj.co_filename
        if fname.endswith(_FILE_SUFFIXES_WITHOUT_ENFORCEMENT):
            return False
        if name == "_crosshair_wrapper":
            return False
        return True

    def cached_wants_codeobj(self, codeobj) -> bool:
        cache = self.codeobj_cache
        cachedval = cache.get(codeobj)
        if cachedval is None:
            cachedval = self.wants_codeobj(codeobj)
            cache[codeobj] = cachedval
        return cachedval

    def trace_call(
        self,
        frame: FrameType,
        fn: Callable,
        binding_target: object,
    ) -> Optional[Callable]:
        caller_code = frame.f_code
        if not self.cached_wants_codeobj(caller_code):
            return None
        try:
            target_name = object.__getattribute__(fn, "__name__")
        except AttributeError:
            target_name = ""
        if target_name.endswith((">", "_crosshair_wrapper")):
            return None
        if isinstance(fn, NoEnforce):
            return fn.fn
        wrapped_function = self.is_wrapped_function(fn)
        if isinstance(fn, type) and fn not in (super, type):
            return manual_constructor(fn)

        parser = self.condition_parser
        conditions = None
        if binding_target is None:
            conditions = parser.get_fn_conditions(FunctionInfo(None, "", fn))  # type: ignore
        else:
            # Method call.
            # We normally expect to look up contracts on `type(binding_target)`, but
            # if it's a `@classmethod`, we'll find it directly on `binding_target`.
            # TODO: test contracts on metaclass methods
            if isinstance(binding_target, type):
                instance_methods = parser.get_class_conditions(binding_target).methods
                conditions = instance_methods.get(target_name)
            if conditions is None or not conditions.has_any():
                type_methods = parser.get_class_conditions(type(binding_target)).methods
                conditions = type_methods.get(target_name)

        if conditions is not None and not conditions.has_any():
            conditions = None
        if conditions is None:
            return None
        if wrapped_function:
            # The outer wrapper's copied postcondition is checked on its result.
            conditions = replace(conditions, post=[])
            if not conditions.has_any():
                return None
        # debug("Enforcing conditions on", fn, " type(binding)=", type(binding_target))
        fn = self.interceptor(fn)  # conditions.fn)  # type: ignore
        wrapper = EnforcementWrapper(fn, conditions, self, binding_target)  # type: ignore
        return wrapper
