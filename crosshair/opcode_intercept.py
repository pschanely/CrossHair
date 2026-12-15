import dis
import sys
import weakref
from collections import defaultdict
from collections.abc import MutableMapping, Set
from types import CodeType, FrameType
from typing import Any, Callable, Iterable, List, Mapping, Tuple, Union, cast

from crosshair import smt
from crosshair.core import (
    ATOMIC_IMMUTABLE_TYPES,
    register_opcode_patch,
    with_uniform_probabilities,
)
from crosshair.libimpl.builtinslib import (
    AnySymbolicStr,
    AtomicSymbolicValue,
    LazyIntSymbolicStr,
    ModelingDirector,
    SymbolicBool,
    SymbolicInt,
    SymbolicList,
    SymbolicRange,
    _repr,
    python_types_using_atomic_symbolics,
)
from crosshair.simplestructs import LinearSet, ShellMutableSet, SimpleDict, SliceView
from crosshair.statespace import NONE_OF_THE_ABOVE, context_statespace
from crosshair.tracers import (
    COMPOSITE_TRACER,
    NoTracing,
    ResumedTracing,
    TracingModule,
    frame_stack_read,
    frame_stack_write,
    supported_opcodes,
)
from crosshair.util import (
    CROSSHAIR_EXTRA_ASSERTS,
    CrossHairInternal,
    CrossHairValue,
    assert_tracing,
    debug,
)

BINARY_SUBSCR = dis.opmap.get("BINARY_SUBSCR", 256)
BINARY_SLICE = dis.opmap.get("BINARY_SLICE", 256)
BUILD_STRING = dis.opmap["BUILD_STRING"]
CONTAINS_OP = dis.opmap["CONTAINS_OP"]
FORMAT_VALUE = dis.opmap.get("FORMAT_VALUE", 256)
CONVERT_VALUE = dis.opmap.get("CONVERT_VALUE", 256)
FORMAT_SIMPLE = dis.opmap.get("FORMAT_SIMPLE", 256)
FORMAT_WITH_SPEC = dis.opmap.get("FORMAT_WITH_SPEC", 256)
MAP_ADD = dis.opmap["MAP_ADD"]
SET_ADD = dis.opmap["SET_ADD"]
UNARY_NOT = dis.opmap["UNARY_NOT"]
TO_BOOL = dis.opmap.get("TO_BOOL", 256)
IS_OP = dis.opmap["IS_OP"]
BINARY_MODULO = dis.opmap.get("BINARY_MODULO", 256)
BINARY_OP = dis.opmap.get("BINARY_OP", 256)
LOAD_COMMON_CONSTANT = dis.opmap.get("LOAD_COMMON_CONSTANT", 256)

_FORMAT_OPCODES = {
    opcode
    for opcode in (FORMAT_VALUE, CONVERT_VALUE, FORMAT_SIMPLE, FORMAT_WITH_SPEC)
    if opcode < 256
}
_NATIVE_SUPPORTED_OPCODES = supported_opcodes()
if _NATIVE_SUPPORTED_OPCODES is not None:
    _FORMAT_OPCODES.intersection_update(_NATIVE_SUPPORTED_OPCODES)


def frame_op_arg(frame):
    return frame.f_code.co_code[frame.f_lasti + 1]  # TODO: account for EXTENDED_ARG?


_DEEPLY_CONCRETE_KEY_TYPES = (
    int,
    float,
    str,
    # Suble but important; when subscripting a Weak[Key|Value]Dictionary,
    # we need to avoid creating a SimpleDict out of the backing dictionary.
    # (because it can drop keys during iteration and fail)
    weakref.ref,
)


@assert_tracing(False)
def reachable_sequence_pairs(
    key: AtomicSymbolicValue, container: Union[list, tuple]
) -> List[Tuple[int, Any]]:
    """The (index, value) pairs a symbolic key can reach in a concrete sequence.

    A sequence element is reachable by both its non-negative and its negative
    index, so a symbolic key may match either; the sign half the key provably
    cannot reach is omitted. Non-negative indices come first.
    """
    space = context_statespace()
    length = len(container)
    with ResumedTracing():
        neg_reachable = space.is_possible(key < 0)
        nonneg_reachable = (not neg_reachable) or space.is_possible(key >= 0)
    pairs: List[Tuple[int, Any]] = []
    if nonneg_reachable:
        pairs += [(i, v) for i, v in enumerate(container)]
    if neg_reachable:
        pairs += [(i - length, v) for i, v in enumerate(container)]
    return pairs


class MultiSubscriptableContainer:
    """Used for indexing a symbolic (non-slice) key into a concrete container"""

    def __init__(self, container: Union[list, tuple, dict]):
        self.container = container

    def __getitem__(self, key: AtomicSymbolicValue) -> object:
        with NoTracing():
            space = context_statespace()
            container = self.container
            is_mapping = isinstance(container, Mapping)
            if isinstance(container, Mapping):
                kv_pairs: Iterable[Tuple[Any, Any]] = container.items()
            else:
                kv_pairs = reachable_sequence_pairs(key, container)

            values_by_type = defaultdict(list)
            values_by_id = {}
            keys_by_value_id = defaultdict(list)
            symbolic_for_pytype = space.extra(ModelingDirector).choose
            for cur_key, cur_value in kv_pairs:
                if (
                    isinstance(cur_value, AtomicSymbolicValue)
                    or type(cur_value) in python_types_using_atomic_symbolics()
                ):
                    pytype = (
                        cur_value._pytype()
                        if isinstance(cur_value, AtomicSymbolicValue)
                        else type(cur_value)
                    )
                    # Some types like real-based float and symbolic types don't cover all values:
                    if (
                        symbolic_for_pytype(pytype)._smt_promote_literal(cur_value)
                        is not None
                    ):
                        values_by_type[pytype].append((cur_key, cur_value))
                        continue
                # No symbolics cover this value, but we might still find repeated values:
                values_by_id[id(cur_value)] = cur_value
                keys_by_value_id[id(cur_value)].append(cur_key)

            # Each option is a (key-match guard, result) pair; the key is in bounds
            # iff one guard holds.  A symbolic key that matches no entry is out of
            # range (e.g. a negative index past -len, or a missing dict key), so we
            # fork that possibility and raise -- returning a value there would let an
            # out-of-range index read an element instead of raising.
            options: List[Tuple[smt.ExprRef, object]] = []
            for value_type, cur_pairs in values_by_type.items():
                ch_type = symbolic_for_pytype(value_type)
                conds_and_values = []
                with ResumedTracing():
                    for cur_key, cur_val in cur_pairs:
                        keys_equal = key == cur_key
                        with NoTracing():
                            if isinstance(keys_equal, SymbolicBool):
                                conds_and_values.append(
                                    (
                                        keys_equal.var,
                                        ch_type._smt_promote_literal(cur_val),
                                    )
                                )
                            elif keys_equal is False:
                                pass
                            else:
                                # (because the key must be symbolic, we don't ever expect raw True)
                                raise CrossHairInternal(
                                    f"key comparison type: {type(keys_equal)} {keys_equal}"
                                )
                if conds_and_values:
                    type_guard = smt.or_(*[cond for cond, _ in conds_and_values])
                    # Select the matching element with an ITE chain (linear for the
                    # solver, unlike a flat disjunction) and wrap it directly, so
                    # nothing lingers on the path's assertion stack.  The chain's
                    # final else is reached only when type_guard holds and every
                    # earlier arm is false -- i.e. the last key matches -- so its
                    # value is the correct default.
                    smt_result = conds_and_values[-1][1]
                    for cond, smt_val in reversed(conds_and_values[:-1]):
                        smt_result = smt.ite(cond, smt_val, smt_result)
                    options.append((type_guard, ch_type(smt_result, value_type)))

            for value_id, value in values_by_id.items():
                keys_for_value = keys_by_value_id[value_id]
                with ResumedTracing():
                    is_match = any([key == k for k in keys_for_value])
                if isinstance(is_match, SymbolicBool):
                    options.append((is_match.var, value))
                elif is_match:
                    return value

            raise_type = KeyError if is_mapping else IndexError
            if not options:
                raise raise_type
            # A symbolic key that matches no entry is out of range; smt_fanout
            # gives that case its own weighted branch and returns the sentinel.
            result = space.smt_fanout(
                options, desc="multi_subscript", none_of_the_above_weight=1.0
            )
            if result is NONE_OF_THE_ABOVE:
                raise raise_type
            return result


class LoadCommonConstantInterceptor(TracingModule):
    """
    As of 3.14, the bytecode generation process generates optimizations
    for builtins.any/all when invoked on a generator expression.
    It essentially "inlines" the logic as bytecode.
    We need to avoid this.
    Before entering the optimized code path, it will check that the any/all
    function is identity-equal to the original builtin, which is loaded using
    the LOAD_COMMON_CONSTANT opcode.

    This interceptor replaces that function with a proxy that functions
    identically but is not identity-equal (so that we avoid the optimized
    path),
    """

    opcodes_wanted = frozenset([LOAD_COMMON_CONSTANT])

    def trace_op(self, frame, codeobj, codenum):
        CONSTANT_BUILTIN_ALL = 3
        CONSTANT_BUILTIN_ANY = 4
        index = frame_op_arg(frame)

        def post_op():
            expected_fn = all if index == CONSTANT_BUILTIN_ALL else any
            if CROSSHAIR_EXTRA_ASSERTS:
                if frame_stack_read(frame, -1) is not expected_fn:
                    raise CrossHairInternal
            frame_stack_write(frame, -1, lambda *a: expected_fn(*a))

        if index == CONSTANT_BUILTIN_ALL or index == CONSTANT_BUILTIN_ANY:
            COMPOSITE_TRACER.set_postop_callback(post_op, frame)


class SymbolicSubscriptInterceptor(TracingModule):
    opcodes_wanted = frozenset([BINARY_SUBSCR, BINARY_OP])

    def trace_op(self, frame, codeobj, codenum):
        if codenum == BINARY_OP:
            oparg = frame_op_arg(frame)
            if oparg != 26:  # subscript operator, NB_SUBSCR
                return

        key = frame_stack_read(frame, -1)
        if isinstance(key, _DEEPLY_CONCRETE_KEY_TYPES):
            return
        # If we got this far, the index is likely symbolic (or perhaps a slice object)
        container = frame_stack_read(frame, -2)
        container_type = type(container)
        if isinstance(key, AtomicSymbolicValue) and type(container) in (
            tuple,
            list,
            dict,
        ):
            wrapped_container = MultiSubscriptableContainer(container)
            frame_stack_write(frame, -2, wrapped_container)
        elif isinstance(key, AtomicSymbolicValue) and container_type is range:
            frame_stack_write(
                frame, -2, SymbolicRange._ch_create_from_literal(container)
            )
        elif container_type is dict:
            # SimpleDict won't hash the keys it's given!
            wrapped_dict = SimpleDict(list(container.items()))
            frame_stack_write(frame, -2, wrapped_dict)
        elif isinstance(key, slice) and container_type is list:
            step = key.step
            if isinstance(step, CrossHairValue) or step not in (None, 1):
                return
            start, stop = key.start, key.stop
            if isinstance(start, SymbolicInt) or isinstance(stop, SymbolicInt):
                view_wrapper = SliceView(container, 0, len(container))
                frame_stack_write(frame, -2, SymbolicList(view_wrapper))


class SymbolicSliceInterceptor(TracingModule):
    opcodes_wanted = frozenset([BINARY_SLICE])

    def trace_op(
        self, frame, codeobj, codenum, _concrete_index_types=(int, float, str)
    ):
        # Note that because this is called from inside a Python trace handler, tracing
        # is automatically disabled, so there's no need for a `with NoTracing():` guard.
        start = frame_stack_read(frame, -1)
        stop = frame_stack_read(frame, -2)
        if isinstance(start, _concrete_index_types) and isinstance(
            stop, _concrete_index_types
        ):
            return
        # If we got this far, the index is likely symbolic (or perhaps a slice object)
        container = frame_stack_read(frame, -3)
        container_type = type(container)
        if container_type is list:
            if isinstance(start, SymbolicInt) or isinstance(stop, SymbolicInt):
                view_wrapper = SliceView(container, 0, len(container))
                frame_stack_write(frame, -3, SymbolicList(view_wrapper))


class DeoptimizedContainer:
    def __init__(self, container):
        self.container = container

    def __contains__(self, other):
        return self.container.__contains__(other)


class SideEffectStashingHashable:
    def __init__(self, fn: Callable):
        self.fn = fn

    def __hash__(self):
        self.result = self.fn()
        return 0


class DeoptimizedPercentFormatting:
    def __init__(self, value):
        self.value = value

    def __mod__(self, other):
        return self.value.__mod__(other)


class FormatStashingValue:
    def __init__(self, value, conversion=0):
        self.value = value
        self.conversion = conversion
        self.stashed = None

    def _native_result(self, result):
        if _is_lazy_symbolic_str(result):
            self.stashed = result
            return ""
        if not isinstance(result, str):
            if self.conversion_name == "format":
                raise TypeError(
                    f"__format__ must return a str, not {type(result).__name__}"
                )
            raise TypeError(
                f"__{self.conversion_name}__ returned non-string (type {type(result).__name__})"
            )
        return result

    @staticmethod
    def _special_method_descriptor(value, method_name):
        with NoTracing():
            value_type = type(value)
            mro = type.__getattribute__(value_type, "__mro__")
            return next(
                namespace[method_name]
                for cls in mro
                if method_name in (namespace := type.__getattribute__(cls, "__dict__"))
            )

    @staticmethod
    def _call_special_method(value, method_name, *args):
        with NoTracing():
            descriptor = FormatStashingValue._special_method_descriptor(
                value, method_name
            )
            descriptor_get = getattr(type(descriptor), "__get__", None)
            method = (
                descriptor_get(descriptor, value, type(value))
                if descriptor_get is not None
                else descriptor
            )
        return method(*args)

    def __str__(self):
        self.conversion_name = "str"
        if _is_lazy_symbolic_str(self.value):
            self.stashed = self.value
            return ""
        with ResumedTracing():
            formatted = self._call_special_method(self.value, "__str__")
        return self._native_result(formatted)

    def __format__(self, fmt: str):
        if _is_lazy_symbolic_str(self.value) and fmt in ("", "s"):
            self.stashed = self.value
            return ""
        self.conversion_name = "format"
        if _is_lazy_symbolic_str(self.value):
            return format(self.value.__ch_realize__(), fmt)
        with NoTracing():
            format_descriptor = self._special_method_descriptor(
                self.value, "__format__"
            )
            use_str = format_descriptor is vars(object)["__format__"] and fmt == ""
        with ResumedTracing():
            formatted = (
                self._call_special_method(self.value, "__str__")
                if use_str
                else self._call_special_method(self.value, "__format__", fmt)
            )
        return self._native_result(formatted)

    def __repr__(self) -> str:
        self.conversion_name = "repr"
        with NoTracing():
            repr_patch = COMPOSITE_TRACER.patching_module.overrides.get(repr, repr)
        with ResumedTracing():
            if repr_patch is repr or repr_patch is _repr:
                formatted = self._call_special_method(self.value, "__repr__")
            else:
                formatted = repr(self.value)
        if self.conversion == 0x03 and _is_lazy_symbolic_str(formatted):
            return cast(str, cast(LazyIntSymbolicStr, formatted).__ch_realize__())
        return self._native_result(formatted)


def _is_lazy_symbolic_str(value: object) -> bool:
    with NoTracing():
        mro = type.__getattribute__(type(value), "__mro__")
        return LazyIntSymbolicStr in mro


class BoolStashingValue:
    def __init__(self, value, negate):
        self.value = value
        self.negate = negate

    def __bool__(self):
        stashed_bool = self.value.__bool__()
        with NoTracing():
            if self.negate:
                if isinstance(stashed_bool, SymbolicBool):
                    self.stashed_bool = SymbolicBool(smt.not_(stashed_bool.var))
                else:
                    self.stashed_bool = not stashed_bool
            else:
                self.stashed_bool = stashed_bool
        return True


class ContainmentInterceptor(TracingModule):
    opcodes_wanted = frozenset([CONTAINS_OP])

    def trace_op(self, frame, codeobj, codenum):
        item = frame_stack_read(frame, -2)
        if not isinstance(item, CrossHairValue):
            return
        container = frame_stack_read(frame, -1)
        containertype = type(container)
        new_container = None
        if containertype is str:
            new_container = DeoptimizedContainer(container)
        elif containertype is set:
            new_container = ShellMutableSet(LinearSet(container))
        elif containertype is dict:
            new_container = SimpleDict(list(container.items()))
        elif containertype is range:
            new_container = SymbolicRange._ch_create_from_literal(container)

        if new_container is not None:
            frame_stack_write(frame, -1, new_container)


class BuildStringInterceptor(TracingModule):
    """
    Adds symbolic handling for the BUILD_STRING opcode (used by f-strings).

    BUILD_STRING concatenates strings from the stack is a fast, but unforgiving way:
    it requires all the substrings to be real Python strings.
    We work around this by replacing the substrings with empty strings, computing the
    concatenation ourselves, and swaping our result in after the opcode completes.
    """

    opcodes_wanted = frozenset([BUILD_STRING])

    def trace_op(self, frame, codeobj, codenum):
        count = frame_op_arg(frame)
        real_result = ""
        for offset in range(-(count), 0):
            substr = frame_stack_read(frame, offset)
            if not isinstance(substr, (str, AnySymbolicStr)):
                raise CrossHairInternal
            # Because we know these are all symbolic or concrete strings, it's ok to
            # not have tracing on when we do the concatenation here:
            real_result += substr
            frame_stack_write(frame, offset, "")

        def post_op():
            frame_stack_write(frame, -1, real_result)

        COMPOSITE_TRACER.set_postop_callback(post_op, frame)


class FormatValueInterceptor(TracingModule):
    """Avoid checks and realization during f-string formatting opcodes."""

    opcodes_wanted = frozenset(_FORMAT_OPCODES)

    def trace_op(self, frame, codeobj, codenum):
        if codenum == FORMAT_SIMPLE:
            flags = 0
        elif codenum == FORMAT_WITH_SPEC:
            flags = 0x04
        else:
            flags = frame_op_arg(frame)
        value_idx = -2 if flags & 0x04 else -1
        orig_obj = frame_stack_read(frame, value_idx)
        format_spec = frame_stack_read(frame, -1) if flags & 0x04 else ""
        if _is_lazy_symbolic_str(format_spec):
            format_spec = format_spec.__ch_realize__()
            frame_stack_write(frame, -1, format_spec)
        if orig_obj is None:
            return
        if codenum in (FORMAT_SIMPLE, FORMAT_WITH_SPEC) and type(orig_obj) is str:
            if codenum == FORMAT_SIMPLE and _is_lazy_symbolic_str(orig_obj):
                frame_stack_write(frame, value_idx, "")

                def restore_symbolic_string():
                    frame_stack_write(frame, -1, orig_obj)

                COMPOSITE_TRACER.set_postop_callback(restore_symbolic_string, frame)
            return
        conversion = flags & 0x03 if codenum in (FORMAT_VALUE, CONVERT_VALUE) else 0
        wrapper = FormatStashingValue(orig_obj, conversion)
        frame_stack_write(frame, value_idx, wrapper)

        def post_op():
            if wrapper.stashed is not None:
                formatted = wrapper.stashed
                if conversion and flags & 0x04 and format_spec not in ("", "s"):
                    formatted = format(formatted.__ch_realize__(), format_spec)
                frame_stack_write(frame, -1, formatted)

        COMPOSITE_TRACER.set_postop_callback(post_op, frame)


class MapAddInterceptor(TracingModule):
    """De-optimize MAP_ADD over symbolics (used in dict comprehensions)."""

    opcodes_wanted = frozenset([MAP_ADD])

    def trace_op(self, frame: FrameType, codeobj: CodeType, codenum: int) -> None:
        dict_offset = -(frame_op_arg(frame) + 2)
        dict_obj = frame_stack_read(frame, dict_offset)
        if not isinstance(dict_obj, (dict, MutableMapping)):
            raise CrossHairInternal
        key = frame_stack_read(frame, -2)
        value = frame_stack_read(frame, -1)
        if isinstance(dict_obj, dict):
            if type(key) in ATOMIC_IMMUTABLE_TYPES:
                # Dict and key is (deeply) concrete; continue as normal.
                return
            else:
                dict_obj = SimpleDict(list(dict_obj.items()))

        # Have the interpreter do a fake assinment.
        # While the fake assignment happens, we'll perform the real assignment secretly
        # when Python hashes the fake key.
        def do_real_assignment():
            dict_obj[key] = value

        frame_stack_write(frame, dict_offset, {})
        frame_stack_write(frame, -1, 1)
        frame_stack_write(frame, -2, SideEffectStashingHashable(do_real_assignment))

        # Afterwards, overwrite the interpreter's resulting dict with ours:
        def post_op():
            old_dict_obj = frame_stack_read(frame, dict_offset + 2)
            if CROSSHAIR_EXTRA_ASSERTS and not isinstance(
                old_dict_obj, (dict, MutableMapping)
            ):
                raise CrossHairInternal("interpreter stack corruption detected")
            frame_stack_write(frame, dict_offset + 2, dict_obj)

        COMPOSITE_TRACER.set_postop_callback(post_op, frame)


class ToBoolInterceptor(TracingModule):
    """Retain symbolic booleans across the TO_BOOL operator."""

    opcodes_wanted = frozenset([TO_BOOL])

    def trace_op(self, frame: FrameType, codeobj: CodeType, codenum: int) -> None:
        input_bool = frame_stack_read(frame, -1)
        if not isinstance(input_bool, CrossHairValue):
            return
        if isinstance(input_bool, SymbolicBool):
            # TODO: right now, we define __bool__ methods to perform realization.
            # At some point, if that isn't the case, and we can remove this specialized
            # branch for `SybolicBool`.
            frame_stack_write(frame, -1, True)

            def post_op():
                frame_stack_write(frame, -1, input_bool)

        else:
            stashing_value = BoolStashingValue(input_bool, negate=False)
            frame_stack_write(frame, -1, stashing_value)

            def post_op():
                frame_stack_write(frame, -1, stashing_value.stashed_bool)

        COMPOSITE_TRACER.set_postop_callback(post_op, frame)


class NotInterceptor(TracingModule):
    """Retain symbolic booleans across the `not` operator."""

    opcodes_wanted = frozenset([UNARY_NOT])

    def trace_op(self, frame: FrameType, codeobj: CodeType, codenum: int) -> None:
        input_bool = frame_stack_read(frame, -1)
        if not isinstance(input_bool, CrossHairValue):
            return

        if isinstance(input_bool, SymbolicBool):
            # TODO: right now, we define __bool__ methods to perform realization.
            # At some point, if that isn't the case, and we can remove this specialized
            # branch for `SybolicBool`.
            frame_stack_write(frame, -1, True)

            def post_op():
                frame_stack_write(frame, -1, SymbolicBool(smt.not_(input_bool.var)))

        else:
            stashing_value = BoolStashingValue(input_bool, negate=True)
            frame_stack_write(frame, -1, stashing_value)

            def post_op():
                frame_stack_write(frame, -1, stashing_value.stashed_bool)

        COMPOSITE_TRACER.set_postop_callback(post_op, frame)


class SetAddInterceptor(TracingModule):
    """De-optimize SET_ADD over symbolics (used in set comprehensions)."""

    opcodes_wanted = frozenset([SET_ADD])

    def trace_op(self, frame: FrameType, codeobj: CodeType, codenum: int) -> None:
        set_offset = -(frame_op_arg(frame) + 1)
        set_obj = frame_stack_read(frame, set_offset)
        if not isinstance(set_obj, Set):
            raise CrossHairInternal(type(set_obj))
        item = frame_stack_read(frame, -1)
        if isinstance(set_obj, set):
            if isinstance(item, CrossHairValue):
                set_obj = ShellMutableSet(set_obj)
            else:
                # Set and value are concrete; continue as normal.
                return
        # Have the interpreter do a fake addition, namely `set().add(1)`
        dummy_set: Set = set()
        frame_stack_write(frame, set_offset, dummy_set)
        frame_stack_write(frame, -1, 1)

        # And do our own addition separately:
        set_obj.add(item)

        # Later, overwrite the interpreter's result with ours:
        def post_op():
            if CROSSHAIR_EXTRA_ASSERTS:
                to_replace = frame_stack_read(frame, set_offset + 1)
                if to_replace is not dummy_set:
                    raise CrossHairInternal(
                        f"Found an instance of {type(to_replace)} where dummy set should be."
                    )
            frame_stack_write(frame, set_offset + 1, set_obj)

        COMPOSITE_TRACER.set_postop_callback(post_op, frame)


class IdentityInterceptor(TracingModule):
    """Detect an "is" comparison to symbolics booleans"""

    opcodes_wanted = frozenset([IS_OP])
    # TODO: Adding support for an OptionalSymbolic would now be possible.
    # TODO: it would be amazing to add symbolic enums and support comparison here

    def trace_op(self, frame: FrameType, codeobj: CodeType, codenum: int) -> None:
        arg1 = frame_stack_read(frame, -1)
        arg2 = frame_stack_read(frame, -2)
        if isinstance(arg1, SymbolicBool) and isinstance(arg2, (bool, SymbolicBool)):
            frame_stack_write(frame, -1, arg1.__ch_realize__())
        if isinstance(arg2, SymbolicBool) and isinstance(arg1, (bool, SymbolicBool)):
            frame_stack_write(frame, -2, arg2.__ch_realize__())


class ModuloInterceptor(TracingModule):
    opcodes_wanted = frozenset([BINARY_MODULO, BINARY_OP])
    assert BINARY_MODULO != BINARY_OP

    def trace_op(self, frame, codeobj, codenum):
        left = frame_stack_read(frame, -2)
        from crosshair.util import debug

        if isinstance(left, (str, bytes, bytearray)):
            if codenum == BINARY_OP:
                oparg = frame_op_arg(frame)
                if oparg != 6:  # modulo operator, NB_REMAINDER
                    return
            frame_stack_write(frame, -2, DeoptimizedPercentFormatting(left))


def make_registrations():
    register_opcode_patch(SymbolicSubscriptInterceptor())
    if sys.version_info >= (3, 12):
        register_opcode_patch(SymbolicSliceInterceptor())
    if sys.version_info >= (3, 14):
        register_opcode_patch(LoadCommonConstantInterceptor())
    register_opcode_patch(ContainmentInterceptor())
    register_opcode_patch(BuildStringInterceptor())
    register_opcode_patch(FormatValueInterceptor())
    register_opcode_patch(MapAddInterceptor())
    # register_opcode_patch(ToBoolInterceptor())
    register_opcode_patch(NotInterceptor())
    register_opcode_patch(SetAddInterceptor())
    register_opcode_patch(IdentityInterceptor())
    register_opcode_patch(ModuloInterceptor())
