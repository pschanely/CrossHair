import builtins
import collections
import collections.abc
import contextlib
import functools
import gc
import importlib.util
import math
import os
import pathlib
import re
import sys
import threading
import traceback
import types
from array import array
from dataclasses import dataclass
from enum import Enum
from inspect import (
    BoundArguments,
    Parameter,
    getattr_static,
    getmodulename,
    getsourcefile,
    getsourcelines,
    isdatadescriptor,
    isfunction,
)
from time import monotonic
from types import BuiltinFunctionType, FunctionType, MethodDescriptorType, TracebackType
from typing import (
    Any,
    Callable,
    Dict,
    Generator,
    Generic,
    Iterable,
    Iterator,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
    Set,
    TextIO,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
)

import typing_inspect  # type: ignore

from crosshair.auditwall import opened_auditwall
from crosshair.tracers import COMPOSITE_TRACER, NoTracing, ResumedTracing, is_tracing

_DEBUG_STREAM: Optional[TextIO] = None


# NOTE: many of these is_* functions should use a TypeGuard (or even TypeIs in 3.13)

if sys.version_info >= (3, 12):
    from collections.abc import Buffer

    def is_bytes_like(obj: object) -> bool:
        return isinstance(obj, Buffer)

else:
    from collections.abc import ByteString

    def is_bytes_like(obj: object) -> bool:
        return isinstance(obj, (ByteString, array))


def is_iterable(o: object) -> bool:
    try:
        iter(o)  # type: ignore
        return True
    except TypeError:
        return False


def is_hashable(o: object) -> bool:
    return getattr(type(o), "__hash__", None) is not None


def is_pure_python(obj: object) -> bool:
    if isinstance(obj, type):
        return True if "__dict__" in dir(obj) else hasattr(obj, "__slots__")
    elif callable(obj):
        return isfunction(obj)  # isfunction selects "user-defined" functions only
    else:
        return True


def memo(f):
    """Decorate a function taking a single argument with a memoization decorator."""
    saved = {}

    @functools.wraps(f)
    def memo_wrapper(a):
        if a not in saved:
            saved[a] = f(a)
        return saved[a]

    return memo_wrapper


# Valid smtlib identifier chars:  ~ ! @ $ % ^ & * _ - + = < > . ? /
# See the section on "symbols" here:
# https://smtlib.cs.uiowa.edu/papers/smt-lib-reference-v2.6-r2017-07-18.pdf
_SMTLIB_TRANSLATION = str.maketrans("[],", "<>.", " ")


def smtlib_typename(typ: Type) -> str:
    return name_of_type(typ).translate(_SMTLIB_TRANSLATION)


def wrapped_mapping(proxy: types.MappingProxyType) -> Any:
    """Get the mapping object that a mappingproxy is a view of."""
    with NoTracing():
        referents = gc.get_referents(proxy)
    if len(referents) != 1:
        raise CrossHairInternal(
            f"Expected 1 referent of a mappingproxy, found {len(referents)}"
        )
    return referents[0]


def name_of_type(typ: Type) -> str:
    return typ.__name__ if hasattr(typ, "__name__") else str(typ).split(".")[-1]


def fully_qualified_name(typ: type) -> str:
    """Name a type as CPython's ``%T`` error message format does."""
    module = typ.__module__
    if not isinstance(module, str) or module in ("builtins", "__main__"):
        return typ.__qualname__
    return f"{module}.{typ.__qualname__}"


def samefile(f1: Optional[str], f2: Optional[str]) -> bool:
    try:
        return f1 is not None and f2 is not None and os.path.samefile(f1, f2)
    except FileNotFoundError:
        return False


def true_type(obj: object) -> Type:
    with NoTracing():
        return type(obj)


CROSSHAIR_EXTRA_ASSERTS = os.environ.get("CROSSHAIR_EXTRA_ASSERTS", "0") == "1"

# Optional deterministic z3 work budget (per solver.check()), in z3 "rlimit"
# units. Unlike the wall-clock solver `timeout`, rlimit bounds an abstract,
# machine-independent count of solver work, so a given query stops at the SAME
# point on any OS/CPU. 0 = disabled (default; preserves current behavior). Most
# useful in CI to keep a pathologically slow query (which z3 can let overrun its
# soft wall-clock timeout, e.g. on Windows) from wedging the run. See the Windows
# CI notes for calibration.
try:
    CROSSHAIR_SMT_RLIMIT = int(os.environ.get("CROSSHAIR_SMT_RLIMIT", "0"))
except ValueError:
    CROSSHAIR_SMT_RLIMIT = 0

# Realizing an integer wider than this (e.g. from a large power) would risk
# exhausting memory; realization gives up with CrosshairUnsupported instead.
MAX_REALIZED_INT_BITS = 1 << 20

if CROSSHAIR_EXTRA_ASSERTS:

    def assert_tracing(should_be_tracing):
        def decorator(fn):
            fn_name = fn.__qualname__

            @functools.wraps(fn)
            def check_tracing(*a, **kw):
                if is_tracing() != should_be_tracing:
                    with NoTracing():
                        if should_be_tracing:
                            raise CrossHairInternal(
                                f"should be tracing when calling {fn_name}, but isn't"
                            )
                        else:
                            raise CrossHairInternal(
                                f"should not be tracing when calling {fn_name}, but is"
                            )
                return fn(*a, **kw)

            return check_tracing

        return decorator

else:

    def assert_tracing(should_be_tracing):
        def decorator(fn):
            return fn

        return decorator


class IdKeyedDict(collections.abc.MutableMapping):
    def __init__(self) -> None:
        # Confusingly, we hold both the key object and value object in
        # our inner dict. Holding the key object ensures that we don't
        # GC the key object, which could lead to reusing the same id()
        # for a different object.
        self.inner: Dict[int, Tuple[object, object]] = {}

    def __getitem__(self, k):
        return self.inner.__getitem__(id(k))[1]

    def __setitem__(self, k, v):
        return self.inner.__setitem__(id(k), (k, v))

    def __delitem__(self, k):
        return self.inner.__delitem__(id(k))

    def __iter__(self):
        raise NotImplementedError
        # No use cases for this yet, but we could do something like this:
        # return (actual_key_object for actual_key_object, _ in self.inner.values())

    def __len__(self):
        return len(self.inner)


_SOURCE_CACHE: MutableMapping[object, Tuple[str, int, Tuple[str, ...]]] = IdKeyedDict()


def sourcelines(thing: object) -> Tuple[str, int, Tuple[str, ...]]:
    # If it's a bound method, pull the function out:
    while hasattr(thing, "__func__"):
        thing = thing.__func__  # type: ignore
    # Unwrap decorators as necessary:
    while hasattr(thing, "__wrapped__"):
        thing = thing.__wrapped__  # type: ignore
    filename, start_line, lines = "<unknown file>", 0, ()
    ret = _SOURCE_CACHE.get(thing, None)
    if ret is None:
        try:
            filename = getsourcefile(thing)  # type: ignore
            lines, start_line = getsourcelines(thing)  # type: ignore
        except (OSError, TypeError):
            pass
        ret = (filename, start_line, tuple(lines))
        _SOURCE_CACHE[thing] = ret
    return ret


def frame_summary_for_fn(
    fn: Callable, frames: traceback.StackSummary
) -> Tuple[Optional[str], int]:
    fn_name = fn.__name__
    try:
        fn_file = getsourcefile(fn)  # Can return None OR raise TypeError
    except TypeError:
        fn_file = None
    if fn_file is None:
        return (None, 0)
    for frame in reversed(frames):
        if frame.name == fn_name and samefile(frame.filename, fn_file):
            return (frame.filename, frame.lineno or 1)
    return sourcelines(fn)[:2]


def set_debug(new_debug: bool, output: TextIO = sys.stderr):
    global _DEBUG_STREAM
    if new_debug:
        _DEBUG_STREAM = output
    else:
        _DEBUG_STREAM = None


def in_debug() -> bool:
    return bool(_DEBUG_STREAM)


def debug(*a):
    """
    Print debugging information in CrossHair's nested log output.

    Arguments are serialized with ``str()`` and printed when running in CrossHair's
    verbose mode.

    Avoid passing symbolic values, as taking the string of a
    symbolic will change the path exploration that CrossHair normally takes, leading to
    different outcomes in verbose and non-verbose mode.
    """
    if not _DEBUG_STREAM:
        return
    with NoTracing():
        stack = traceback.extract_stack()
        frame = stack[-2]
        indent = len(stack) - 3
        print(
            "{:06.3f}|{}|{}() {}".format(
                monotonic(), " " * indent, frame.name, " ".join(map(str, a))
            ),
            file=_DEBUG_STREAM,
        )


def warn(*a):
    """
    Display a warning to the user.

    It currently does not do more than printing `WARNING:`, followed by the arguments
    serialized with `str` to the `stderr` stream.
    """
    debug("WARNING:", *a)


TracebackLike = Union[None, TracebackType, Sequence[traceback.FrameSummary]]


def ch_stack(
    tb: TracebackLike = None,
    last_n_frames: int = sys.maxsize,
    currently_handling: Optional[BaseException] = None,
    stop_at_file_str: str = os.path.sep + "_pytest" + os.path.sep,
) -> str:
    with NoTracing():
        if currently_handling:
            if tb is not None:
                raise CrossHairInternal
            lower_frames = traceback.extract_tb(currently_handling.__traceback__)
            higher_frames = traceback.extract_stack()[:-2]
            frames: Sequence[traceback.FrameSummary] = higher_frames + lower_frames
        elif tb is None:
            frames = traceback.extract_stack()[:-1]
        elif isinstance(tb, TracebackType):
            frames = traceback.extract_tb(tb)
        else:
            frames = tb
        output: List[str] = []
        cut_at = 0
        for i, frame in enumerate(frames[-last_n_frames:]):
            filename = frame.filename
            if stop_at_file_str in filename:
                cut_at = i + 1
            filename = os.path.split(filename)[1]
            output.append(f"({frame.name} {filename}:{frame.lineno})")
        return " ".join(output[cut_at:])


class ErrorDuringImport(Exception):
    pass


@contextlib.contextmanager
def add_to_pypath(*paths: Union[str, pathlib.Path]) -> Generator:
    old_path = sys.path[:]
    for path in paths:
        sys.path.insert(0, str(path))
    try:
        yield
    finally:
        sys.path[:] = old_path


class _TypingAccessDetector:
    accessed = False

    def __bool__(self):
        self.accessed = True
        return False


def import_module(module_name):
    # Some packages like to write tmp files on import,
    # e.g. https://github.com/pschanely/CrossHair/issues/172
    with opened_auditwall():
        return importlib.import_module(module_name)


def load_file(filename: str) -> types.ModuleType:
    """
    Load a module from a file.

    :raises ErrorDuringImport: if the file cannot be imported
    """
    try:
        root_path, module_name = extract_module_from_file(filename)
        with add_to_pypath(root_path):
            return import_module(module_name)
    except Exception as e:
        raise ErrorDuringImport from e


@contextlib.contextmanager
def imported_alternative(name: str, suppress: Tuple[str, ...] = ()):
    """Load an alternative version of a module with some modules suppressed."""
    modules = sys.modules
    orig_module = importlib.import_module(name)  # Ensure the regular version is loaded
    # Save the original suppressed modules so we can restore the *same* module
    # objects afterwards. If we instead deleted them and let the final reload
    # re-import them, C extension modules would be re-initialized with brand-new
    # function objects, invalidating any patches registered against the originals
    # (see https://github.com/pschanely/CrossHair/issues/298).
    _MISSING = object()
    saved = {k: modules.get(k, _MISSING) for k in suppress}
    modules.update({k: None for k in suppress})  # type: ignore
    alternative = importlib.reload(orig_module)
    try:
        yield
    finally:
        for k, orig in saved.items():
            if orig is _MISSING:
                del modules[k]
            else:
                modules[k] = orig  # type: ignore
        importlib.reload(alternative)


def format_boundargs_as_dictionary(bound_args: BoundArguments) -> str:
    body = ", ".join(f'"{k}": {repr(v)}' for k, v in bound_args.arguments.items())
    return "{" + body + "}"


def format_boundargs(bound_args: BoundArguments) -> str:
    arg_strings: List[str] = []
    for name, param in bound_args.signature.parameters.items():
        param_kind = param.kind
        if param_kind == Parameter.VAR_POSITIONAL:
            vals = bound_args.arguments.get(name, ())
            arg_strings.extend(map(repr, vals))
        elif param_kind == Parameter.VAR_KEYWORD:
            vals = bound_args.arguments.get(name, {})
            arg_strings.extend(f"{k}={repr(v)}" for k, v in vals.items())
        else:
            vals = bound_args.arguments.get(name, param.default)
            if param_kind == Parameter.POSITIONAL_ONLY:
                use_keyword = False
            elif param_kind == Parameter.KEYWORD_ONLY:
                use_keyword = True
            else:
                use_keyword = param.default is not Parameter.empty
            if use_keyword:
                arg_strings.append(f"{name}={repr(vals)}")
            else:
                arg_strings.append(repr(vals))
    return ", ".join(arg_strings)


UNABLE_TO_REPR_TEXT = "<unable to repr>"


def eval_friendly_repr(obj: object) -> str:
    assert not is_tracing()
    with ResumedTracing(), EvalFriendlyReprContext() as ctx:
        try:
            # TODO: probably only the repr should have tracing enabled
            return ctx.cleanup(repr(obj))
        except Exception as e:
            if isinstance(e, (IgnoreAttempt, UnexploredPath)):
                raise
            debug("Repr failed, ", type(e), ":", str(e))
            debug("Repr failed at:", ch_stack(currently_handling=e))
            return UNABLE_TO_REPR_TEXT


@dataclass(frozen=True)
class ReferencedIdentifier:
    modulename: str
    qualname: str

    def __str__(self):
        if self.modulename in ("builtins", ""):
            return self.qualname
        else:
            return f"{self.modulename}.{self.qualname}"


def callable_identifier(cls: Callable) -> ReferencedIdentifier:
    return ReferencedIdentifier(cls.__module__, cls.__qualname__)


def identifiers_in_repr(typ: type, value_repr: str) -> Set[ReferencedIdentifier]:
    """
    Find the names that must be imported to evaluate an instance's repr.

    A module is identified with an empty modulename.
    """
    modulename, qualname = typ.__module__, typ.__qualname__
    if value_repr.startswith(f"{qualname}("):
        return {ReferencedIdentifier(modulename, qualname)}
    if value_repr.startswith(f"{modulename}."):
        return {ReferencedIdentifier("", modulename)}
    return set()


def method_identifier(fn: Callable) -> ReferencedIdentifier:
    if getattr(fn, "__objclass__", None):
        clsref = callable_identifier(fn.__objclass__)  # type: ignore
        return ReferencedIdentifier(
            clsref.modulename, f"{clsref.qualname}.{fn.__name__}"
        )
    return callable_identifier(fn)


# Objects of these types are known to always be *deeply* immutable:
ATOMIC_IMMUTABLE_TYPES = (
    type(None),
    bool,
    int,
    str,
    float,
    complex,
    types.FunctionType,
    types.BuiltinFunctionType,
    types.LambdaType,
    types.MethodType,
    types.BuiltinMethodType,
)


class EvalFriendlyReprContext:
    """
    Monkey-patch repr() to make some cases more ammenible to eval().

    In particular:
    * object instances repr as "object()" rather than "<object object at ...>"
    * non-finite floats like inf repr as 'float("inf")' rather than just 'inf'
    * complex numbers repr like "complex(1.0, 2.0)" rather than "(1+2j)"
    * functions repr as their fully qualified names
    * enums repr like "Color.RED" instead of "<Color.RED: 0>"
    * uses the walrus (:=) operator to faithfully represent aliased values

    Use the cleanup method to strip unnecessary assignments from the output.

    >>> with EvalFriendlyReprContext() as ctx:
    ...   ctx.cleanup(repr(object()))
    'object()'
    >>> with EvalFriendlyReprContext() as ctx:
    ...   ctx.cleanup(repr(float("nan")))
    'float("nan")'

    The same context can be re-used to perform aliasing across multiple calls to repr:

    >>> lst = []
    >>> ctx = EvalFriendlyReprContext()
    >>> with ctx:
    ...   part1 = repr(lst)
    >>> with ctx:
    ...   part2 = repr(lst)
    >>> ctx.cleanup(part1 + " and also " + part2)
    '(v1:=[]) and also v1'
    """

    def __init__(self, instance_overrides: Optional[IdKeyedDict] = None):
        self.instance_overrides = (
            IdKeyedDict() if instance_overrides is None else instance_overrides
        )
        self.repr_references: Set[ReferencedIdentifier] = set()

    def __enter__(self) -> "EvalFriendlyReprContext":
        if not is_tracing():
            raise CrossHairInternal
        OVERRIDES: Dict[type, Callable[[Any], Union[str, ReferencedIdentifier]]] = {
            object: lambda o: "object()",
            list: lambda o: (
                f"[{', '.join(map(repr, o))}]"
            ),  # (de-optimize C-level repr)
            memoryview: lambda o: f"memoryview({repr(o.obj)})",
            complex: lambda o: f"complex({repr(o.real)}, {repr(o.imag)})",
            FunctionType: callable_identifier,
            BuiltinFunctionType: callable_identifier,
            MethodDescriptorType: method_identifier,
        }
        instance_overrides = self.instance_overrides

        @functools.wraps(builtins.repr)
        def _eval_friendly_repr(obj) -> str:
            oid = id(obj)
            typ = type(obj)
            if obj in instance_overrides:
                repr_fn: Callable[[Any], Union[str, ReferencedIdentifier]] = (
                    instance_overrides[obj]
                )
            elif typ == float:
                if math.isfinite(obj):
                    repr_fn = repr
                else:
                    repr_fn = lambda o: f'float("{o}")'
            elif typ in OVERRIDES:
                repr_fn = OVERRIDES[typ]
            elif isinstance(obj, Enum) and obj in typ:
                repr_fn = lambda _: ReferencedIdentifier(
                    typ.__module__, f"{typ.__qualname__}.{obj.name}"
                )
            elif isinstance(obj, type):
                repr_fn = callable_identifier
            else:
                repr_fn = repr
            try:
                str_or_ref = repr_fn(obj)
            except ValueError:
                if typ != int:
                    raise
                # Beyond the integer string conversion limit:
                str_or_ref = hex(obj)
            if isinstance(str_or_ref, ReferencedIdentifier):
                self.repr_references.add(str_or_ref)
                return str_or_ref.qualname.rsplit("<locals>.", 1)[-1]
            value_str = str_or_ref
            if isinstance(obj, (ATOMIC_IMMUTABLE_TYPES, Enum)):
                return value_str
            self.repr_references |= identifiers_in_repr(typ, value_str)
            name = f"_ch_efr_{oid}_"
            instance_overrides[obj] = lambda _: name
            if value_str == name:
                return value_str
            return f"{name}:={value_str}_ch_efc_{oid}_"

        self.patches = {repr: _eval_friendly_repr}
        COMPOSITE_TRACER.patching_module.add(self.patches)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        COMPOSITE_TRACER.patching_module.pop(self.patches)

    def cleanup(self, output: str) -> str:
        # "_ch_efr_" tokens name a value; "_ch_efc_" tokens end an assigned value.
        tokens = list(re.finditer(r"_ch_ef([rc])_(\d+)_(:=)?", output))
        counts = collections.Counter(t[2] for t in tokens if t[1] == "r")
        repeated = [oid for oid, count in counts.items() if count > 1]
        aliases = {oid: f"v{num}" for num, oid in enumerate(repeated, 1)}

        unclosed: Dict[str, List[int]] = collections.defaultdict(list)
        paired: Set[int] = set()
        for token in tokens:
            kind, oid, walrus = token.groups()
            if kind == "r" and walrus:
                unclosed[oid].append(token.start())
            elif kind == "c" and unclosed[oid]:
                paired.update((unclosed[oid].pop(), token.start()))

        pieces = []
        copied_to = 0
        for token in tokens:
            kind, oid, walrus = token.groups()
            replacement = ""
            if oid in aliases:
                if kind == "r":
                    paren = "(" if token.start() in paired else ""
                    replacement = paren + aliases[oid]
                elif token.start() in paired:
                    replacement = ")"
            # A ":=" after a closing token is not part of the token:
            if kind == "c" or oid in aliases:
                replacement += walrus or ""
            pieces += [output[copied_to : token.start()], replacement]
            copied_to = token.end()
        return "".join(pieces) + output[copied_to:]


def extract_module_from_file(filename: str) -> Tuple[str, str]:
    module_name = getmodulename(filename)
    dirs = []
    if module_name and module_name != "__init__":
        dirs.append(module_name)
    path = os.path.split(os.path.realpath(filename))[0]
    while os.path.exists(os.path.join(path, "__init__.py")):
        path, cur = os.path.split(path)
        dirs.append(cur)
    dirs.reverse()
    module = ".".join(dirs)
    return path, module


def renamed_function(fn: FunctionType, new_name: str):
    """Produced a completely renamed function"""
    return FunctionType(
        fn.__code__.replace(co_name=new_name, co_filename=new_name + ".py"),
        fn.__globals__,
        new_name,
        fn.__defaults__,
        fn.__closure__,
    )


_T = TypeVar("_T")


class ResizeCheckingIterator(Iterator[_T]):
    """
    Iterate over ``items``, raising ``RuntimeError(message)`` if ``resized()``.

    ``resized()`` is called each time the next item is requested, up to and
    including the request that finds ``items`` exhausted. Once raised, the error
    is raised for every later request.
    """

    def __init__(self, items: Iterator[_T], resized: Callable[[], bool], message: str):
        self._items: Optional[Iterator[_T]] = items
        self._resized = resized
        self._message = message
        self._failed = False

    def __iter__(self) -> "ResizeCheckingIterator[_T]":
        return self

    def __next__(self) -> _T:
        if self._items is None:
            raise StopIteration
        if self._failed or self._resized():
            self._failed = True
            raise RuntimeError(self._message)
        try:
            return next(self._items)
        except StopIteration:
            self._items = None
            raise

    def close(self) -> None:
        """Stop iterating, closing ``items`` if it has a ``close()`` method."""
        items, self._items = self._items, None
        close = getattr(items, "close", None)
        if close is not None:
            close()


class DynamicScopeVar(Generic[_T]):
    """
    Manage a hidden value that can get passed through the callstack.

    This has similar downsides to threadlocals/globals; it should be
    used sparingly.

    >>> _VAR = DynamicScopeVar(int)
    >>> with _VAR.open(42):
    ...   _VAR.get()
    42
    """

    def __init__(self, typ: Type[_T], name_for_debugging: str = ""):
        self._local = threading.local()
        self._name = name_for_debugging

    @contextlib.contextmanager
    def open(self, value: _T, reentrant: bool = True):
        _local = self._local
        old_value = getattr(_local, "value", None)
        if not reentrant:
            assert old_value is None, f"Already in a {self._name} context"
        _local.value = value
        try:
            yield value
        finally:
            assert getattr(_local, "value", None) is value
            _local.value = old_value

    def get(self, default: Optional[_T] = None) -> _T:
        ret = getattr(self._local, "value", None)
        if ret is not None:
            return ret
        if default is not None:
            return default
        assert False, f"Not in a {self._name} context"

    def get_if_in_scope(self) -> Optional[_T]:
        return getattr(self._local, "value", None)


class AttributeHolder:
    def __init__(self, attrs: Mapping[str, object]):
        for k, v in attrs.items():
            self.__dict__[k] = v


def python_type(o: object) -> Type:
    if is_tracing():
        raise CrossHairInternal("should not be tracing while getting pytype")
    if hasattr(type(o), "__ch_pytype__"):
        obj_type = o.__ch_pytype__()  # type: ignore
        if hasattr(obj_type, "__origin__"):
            obj_type = obj_type.__origin__
        return obj_type
    else:
        return type(o)


class _EmulatedTypeDoc:
    """
    A ``__doc__`` descriptor that reports the emulated type's docstring.

    Class-level access reports the class's own docstring.
    """

    def __init__(self, class_doc: Optional[str]):
        self.class_doc = class_doc

    def __get__(self, obj: object, objtype: Optional[type] = None) -> Optional[str]:
        if obj is None:
            return self.class_doc
        with NoTracing():
            return python_type(obj).__doc__


class _EmulatedTypeClass:
    """
    A ``__class__`` descriptor that reports the emulated type while tracing.

    Without tracing, it reports the actual class.
    """

    def __get__(self, obj: object, objtype: Optional[type] = None) -> type:
        if not is_tracing():
            return type(obj)
        with NoTracing():
            return python_type(obj)

    def __set__(self, obj: object, value: type) -> None:
        object.__dict__["__class__"].__set__(obj, value)


class _EmulatedTypeAnnotations(dict):
    """
    An ``__annotations__`` descriptor that mirrors instances of the emulated type.

    Class-level access, including a direct read of the class ``__dict__``, sees an
    empty dictionary.
    """

    def __get__(self, obj: object, objtype: Optional[type] = None) -> object:
        if obj is None:
            return {}
        with NoTracing():
            pytype = python_type(obj)
        for base in pytype.__mro__:
            ann = base.__dict__.get("__annotations__")
            if ann is not None and not isinstance(ann, types.GetSetDescriptorType):
                return ann
        raise AttributeError(
            f"{pytype.__name__!r} object has no attribute '__annotations__'"
        )


class EmulatesTypeAttributes:
    """
    Base class that makes instances report their emulated type's attributes.

    Covers ``__doc__``, ``__class__``, ``__annotations__``, and (while tracing) ``dir()``.
    Subclasses can define ``__doc__`` or ``__annotations__`` as a descriptor to override this.
    """

    __class__ = _EmulatedTypeClass()  # type: ignore
    __annotations__ = _EmulatedTypeAnnotations()  # type: ignore

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        class_doc = cls.__dict__.get("__doc__")
        if class_doc is None or isinstance(class_doc, str):
            cls.__doc__ = _EmulatedTypeDoc(class_doc)  # type: ignore
        has_own_annotations = (
            bool(cls.__dict__.get("__annotations__"))
            or cls.__dict__.get("__annotate_func__") is not None
            or "__annotate__" in cls.__dict__
        )
        if not has_own_annotations and not isinstance(
            getattr_static(cls, "__annotations__", None), property
        ):
            cls.__annotations__ = _EmulatedTypeAnnotations()  # type: ignore

    def __dir__(self) -> Iterable[str]:
        if not is_tracing():
            return object.__dir__(self)
        with NoTracing():
            return dir(python_type(self))


class CrossHairValue(EmulatesTypeAttributes):
    """Base class for values that are pretending to be other values."""

    pass


class ControlFlowException(BaseException):
    # CrossHair sometimes uses exceptions to abort a path mid-execution.
    # We extend such exceptions from BaseException instead of Exception,
    # because expect that user code will usually only handle Exception.
    pass


class CrossHairInternal(ControlFlowException):
    def __init__(self, *a):
        ControlFlowException.__init__(self, *a)
        if in_debug():
            debug("CrossHairInternal:", str(self))
            debug("CrossHairInternal stack trace:")
            for entry in traceback.format_stack()[:-1]:
                for line in entry.splitlines():
                    debug("", line)


class UnexploredPath(ControlFlowException):
    pass


class UnknownSatisfiability(UnexploredPath):
    def __init__(self, *a):
        UnexploredPath.__init__(self, *a)
        debug("UnknownSatisfiability", str(self))


class NotDeterministic(Exception):
    pass


class PathTimeout(UnexploredPath):
    pass


class CrosshairUnsupported(UnexploredPath):
    def __init__(self, *a):
        debug("CrosshairUnsupported: ", str(self))
        debug(" Stack trace:\n" + "".join(traceback.format_stack()))


class IgnoreAttempt(ControlFlowException):
    def __init__(self, *a):
        if in_debug():
            debug(f"IgnoreAttempt", *a)
            debug("IgnoreAttempt stack:", ch_stack())


if sys.version_info < (3, 14):
    # Specialize some definitions for the Python versions where
    # typing.Union != types.UnionType:

    def origin_of(typ: Type) -> Type:
        if hasattr(typ, "__origin__"):
            return typ.__origin__
        elif isinstance(typ, types.UnionType):
            return cast(Type, Union)
        else:
            return typ

    def type_args_of(typ: Type) -> Tuple[Type, ...]:
        if getattr(typ, "__args__", None):
            if isinstance(typ, types.UnionType):
                return typ.__args__
            return typing_inspect.get_args(typ, evaluate=True)
        else:
            return ()

else:

    def type_args_of(typ: Type) -> Tuple[Type, ...]:
        if getattr(typ, "__args__", None):
            return typing_inspect.get_args(typ, evaluate=True)
        else:
            return ()

    def origin_of(typ: Type) -> Type:
        origin = getattr(typ, "__origin__", None)
        # 3.14 unifies typing.Union and types.Union, so that's good!
        # But a of 3.14.0a6, types.Union.__origin__ yields a data descriptor, so we need to check that.
        return typ if origin is None or isdatadescriptor(origin) else origin


def type_arg_of(typ: Type, index: int) -> Type:
    args = type_args_of(typ)
    return args[index] if index < len(args) else object


def mem_usage_kb():
    try:
        import resource
    except ImportError:
        return 0  # do not bother monitoring memory on windows
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return usage / 1024  # (bytes on osx)
    else:
        return usage  # (kb)
