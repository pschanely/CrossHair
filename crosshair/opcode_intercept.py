import dis
import sys
import weakref
from collections import defaultdict, deque
from collections.abc import MutableMapping, Sequence, Set
from types import CodeType, FrameType
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
    Union,
)

from crosshair import smt
from crosshair.core import (
    ATOMIC_IMMUTABLE_TYPES,
    realize,
    register_opcode_patch,
    with_uniform_probabilities,
)
from crosshair.libimpl.builtinslib import (
    AtomicSymbolicValue,
    ModelingDirector,
    SymbolicBool,
    SymbolicInt,
    python_types_using_atomic_symbolics,
)
from crosshair.libimpl.builtinslib.byteslike import BytesLike
from crosshair.libimpl.builtinslib.mappings import SimpleDict, dict_items, dict_keys
from crosshair.libimpl.builtinslib.objects import SymbolicObject
from crosshair.libimpl.builtinslib.sequences import (
    SliceView,
    SymbolicList,
    SymbolicRange,
)
from crosshair.libimpl.builtinslib.sets import LinearSet, SetBase, ShellMutableSet
from crosshair.libimpl.builtinslib.strings import AnySymbolicStr
from crosshair.statespace import NONE_OF_THE_ABOVE, context_statespace
from crosshair.tracers import (
    COMPOSITE_TRACER,
    NoTracing,
    ResumedTracing,
    TracingModule,
    frame_stack_read,
    frame_stack_write,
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
MATCH_CLASS = dis.opmap["MATCH_CLASS"]
BINARY_MODULO = dis.opmap.get("BINARY_MODULO", 256)
BINARY_OP = dis.opmap.get("BINARY_OP", 256)
LOAD_COMMON_CONSTANT = dis.opmap.get("LOAD_COMMON_CONSTANT", 256)
_SET_OPERATOR_OPCODES = frozenset(
    dis.opmap[name]
    for name in (
        "BINARY_AND",
        "BINARY_OR",
        "BINARY_SUBTRACT",
        "BINARY_XOR",
        "INPLACE_AND",
        "INPLACE_OR",
        "INPLACE_SUBTRACT",
        "INPLACE_XOR",
    )
    if name in dis.opmap
)
# NB_AND, NB_OR, NB_SUBTRACT, NB_XOR, and their in-place variants:
_SET_OPERATOR_BINARY_OP_ARGS = frozenset([1, 7, 10, 12, 14, 20, 23, 25])
# NB_INPLACE_ADD, NB_INPLACE_AND, NB_INPLACE_OR, NB_INPLACE_SUBTRACT, NB_INPLACE_XOR:
_INPLACE_METHOD_FOR_BINARY_OP_ARG = {
    13: "__iadd__",
    14: "__iand__",
    20: "__ior__",
    23: "__isub__",
    25: "__ixor__",
}
_INPLACE_METHOD_FOR_OPCODE = {
    dis.opmap[name]: method
    for name, method in (
        ("INPLACE_ADD", "__iadd__"),
        ("INPLACE_AND", "__iand__"),
        ("INPLACE_OR", "__ior__"),
        ("INPLACE_SUBTRACT", "__isub__"),
        ("INPLACE_XOR", "__ixor__"),
    )
    if name in dis.opmap
}
_CONTAINER_OPERATOR_BINARY_OP_ARGS = _SET_OPERATOR_BINARY_OP_ARGS | frozenset(
    _INPLACE_METHOD_FOR_BINARY_OP_ARG
)

_NATIVELY_FORMATTED_TYPES = frozenset([str, int, float, bool, type(None)])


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


class StashedConversion(str):
    """
    Stands in for the stashed result of an f-string conversion like "!s".

    The native f-string opcodes may apply a format specification to this object.
    """

    stasher: "FormatStashingValue"

    def __new__(cls, stasher: "FormatStashingValue") -> "StashedConversion":
        self = super().__new__(cls)
        self.stasher = stasher
        return self

    def __format__(self, format_spec: str) -> str:
        stasher = self.stasher
        converted, stasher.stashed = stasher.stashed, None
        return stasher._stash_if_symbolic(format(converted, format_spec))


class FormatStashingValue:
    """
    Formats a value on behalf of the native f-string opcodes.

    Symbolic string results are stored in `stashed`, and an empty string is handed to
    the opcode in their place.
    """

    def __init__(self, value: object, is_ascii_conversion: bool) -> None:
        self.value = value
        self.is_ascii_conversion = is_ascii_conversion
        self.stashed: Optional[AnySymbolicStr] = None

    def _stash_if_symbolic(self, result: str) -> str:
        with NoTracing():
            if isinstance(result, AnySymbolicStr):
                self.stashed = result
                return ""
        return result

    def _convert(self, converter: Callable[[object], str]) -> str:
        result = self._stash_if_symbolic(converter(self.value))
        with NoTracing():
            return result if self.stashed is None else StashedConversion(self)

    def __str__(self) -> str:
        return self._convert(str)

    def __format__(self, format_spec: str) -> str:
        return self._stash_if_symbolic(format(self.value, format_spec))

    def __repr__(self) -> str:
        if self.is_ascii_conversion:
            return ascii(self.value)
        return self._convert(repr)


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


_DICT_KEYS_TYPE: type = type({}.keys())
_DICT_ITEMS_TYPE: type = type({}.items())


def _contains_symbolic(item: object) -> bool:
    if isinstance(item, CrossHairValue):
        return True
    return type(item) is tuple and any(map(_contains_symbolic, item))


class ContainmentInterceptor(TracingModule):
    opcodes_wanted = frozenset([CONTAINS_OP])

    def trace_op(self, frame, codeobj, codenum):
        item = frame_stack_read(frame, -2)
        if not _contains_symbolic(item):
            return
        container = frame_stack_read(frame, -1)
        containertype = type(container)
        new_container = None
        if containertype is str:
            new_container = DeoptimizedContainer(container)
        elif containertype is set or containertype is frozenset:
            new_container = ShellMutableSet(LinearSet(container))
        elif containertype is dict:
            new_container = SimpleDict(list(container.items()))
        elif containertype is _DICT_KEYS_TYPE:
            new_container = SimpleDict([(k, None) for k in container])
        elif containertype is _DICT_ITEMS_TYPE:
            new_container = SimpleDict(list(container)).items()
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

    opcodes_wanted = frozenset(
        [FORMAT_VALUE, CONVERT_VALUE, FORMAT_SIMPLE, FORMAT_WITH_SPEC]
    )

    def trace_op(self, frame: FrameType, codeobj: CodeType, codenum: int) -> None:
        if codenum == FORMAT_SIMPLE:
            conversion, has_spec = 0, False
        elif codenum == FORMAT_WITH_SPEC:
            conversion, has_spec = 0, True
        else:
            flags = frame_op_arg(frame)
            conversion, has_spec = flags & 0x03, bool(flags & 0x04)
        value_idx = -2 if has_spec else -1
        format_spec = ""
        if has_spec:
            format_spec = frame_stack_read(frame, -1)
            if isinstance(format_spec, AnySymbolicStr):
                format_spec = realize(format_spec)
                frame_stack_write(frame, -1, format_spec)
        value = frame_stack_read(frame, value_idx)
        if type(value) in _NATIVELY_FORMATTED_TYPES:
            return

        if (
            isinstance(value, AnySymbolicStr)
            and conversion in (0, 1)
            and format_spec == ""
        ):
            # Just use the symbolic string directly (don't bother formatting at all)
            frame_stack_write(frame, value_idx, "")

            def post_op():
                frame_stack_write(frame, -1, value)

        else:
            # The opcodes check that results are concrete strings. So, we format via
            # a wrapper that stashes symbolic results to swap in later:
            wrapper = FormatStashingValue(value, conversion == 0x03)
            frame_stack_write(frame, value_idx, wrapper)

            def post_op():
                if wrapper.stashed is not None:
                    frame_stack_write(frame, -1, wrapper.stashed)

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


_MATCH_SELF_FLAG = 1 << 22  # _Py_TPFLAGS_MATCH_SELF
_MATCH_SELF_ATTR = "__ch_match_self__"


class _MatchSubject:
    def __init__(self, subject: SymbolicObject):
        self._subject = subject

    def __getattribute__(self, name: str) -> object:
        subject = object.__getattribute__(self, "_subject")
        return subject if name == _MATCH_SELF_ATTR else getattr(subject, name)


class _MatchClass(type):
    """
    Stands in for the class in a class pattern.

    The interpreter calls __instancecheck__ with tracing enabled.
    """

    _ch_class: type

    def __instancecheck__(self, instance: object) -> bool:
        subject = object.__getattribute__(instance, "_subject")
        return isinstance(subject, self._ch_class)


class MatchClassInterceptor(TracingModule):
    """Make class patterns work like isinstance() on values of unknown type."""

    opcodes_wanted = frozenset([MATCH_CLASS])

    def trace_op(self, frame: FrameType, codeobj: CodeType, codenum: int) -> None:
        subject = frame_stack_read(frame, -3)
        if type(subject) is not SymbolicObject:
            return
        cls = frame_stack_read(frame, -2)
        if not isinstance(cls, type):
            return
        namespace: Dict[str, object] = {"_ch_class": cls}
        if hasattr(cls, "__match_args__"):
            namespace["__match_args__"] = cls.__match_args__
        elif cls.__flags__ & _MATCH_SELF_FLAG:
            namespace["__match_args__"] = (_MATCH_SELF_ATTR,)
        frame_stack_write(frame, -3, _MatchSubject(subject))
        frame_stack_write(frame, -2, _MatchClass(cls.__name__, (), namespace))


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


@assert_tracing(True)
def _as_set_operand(x: object) -> Set:
    if isinstance(x, Set):
        return x
    elements = LinearSet.check_unique_and_create(x)
    with NoTracing():
        return ShellMutableSet(elements)


class IterableOperandSet(ShellMutableSet):
    """A set whose ``&``, ``|``, ``-``, and ``^`` accept any iterable, like a dict view."""

    def __and__(self, x):
        return super().__and__(_as_set_operand(x))

    def __or__(self, x):
        return super().__or__(_as_set_operand(x))

    def __sub__(self, x):
        return super().__sub__(_as_set_operand(x))

    def __xor__(self, x):
        return super().__xor__(_as_set_operand(x))


class InplaceOperand:
    """A stand-in for a real container on the left of an in-place operator."""

    def __init__(self, inplace_method: Callable, prepare: Callable):
        self.inplace_method = inplace_method
        self.prepare = prepare

    def _apply(self, other):
        return self.inplace_method(self.prepare(other))

    __iadd__ = __iand__ = __ior__ = __isub__ = __ixor__ = _apply


# Real sets and bytearrays cannot hold symbolic items; real lists and deques can.
_INPLACE_RIGHT_OPERANDS: Mapping[type, Tuple[type, Callable]] = {
    list: (Sequence, iter),
    deque: (Sequence, iter),
    bytearray: (BytesLike, realize),
    set: (SetBase, realize),
}


def _inplace_method_name(frame: FrameType, codenum: int) -> Optional[str]:
    if codenum == BINARY_OP:
        return _INPLACE_METHOD_FOR_BINARY_OP_ARG.get(frame_op_arg(frame))
    return _INPLACE_METHOD_FOR_OPCODE.get(codenum)


def _intercept_inplace_operator(frame: FrameType, codenum: int, left: object) -> None:
    method = _inplace_method_name(frame, codenum)
    if method is None or not hasattr(left, method):
        return
    right_type, prepare = _INPLACE_RIGHT_OPERANDS[type(left)]
    if issubclass(type(frame_stack_read(frame, -1)), right_type):
        frame_stack_write(frame, -2, InplaceOperand(getattr(left, method), prepare))


class ContainerOperatorInterceptor(TracingModule):
    """
    Avoid hashing CrossHair values in set operators with a real dict view on the left.

    The real views implement these operators in C, accepting any iterable on the
    right and hashing its elements. When the right operand is a CrossHair value, or
    a list or tuple containing one, we replace the real view with an equivalent set
    that does not hash.

    Also update a real list, deque, bytearray, or set in place when an in-place
    operator has a CrossHair value on the right. The value's reflected method would
    otherwise build a new container.
    """

    opcodes_wanted = (
        _SET_OPERATOR_OPCODES | frozenset(_INPLACE_METHOD_FOR_OPCODE) | {BINARY_OP}
    )

    def trace_op(self, frame, codeobj, codenum):
        if codenum == BINARY_OP:
            if frame_op_arg(frame) not in _CONTAINER_OPERATOR_BINARY_OP_ARGS:
                return
        left = frame_stack_read(frame, -2)
        left_type = type(left)
        if left_type is not _DICT_KEYS_TYPE and left_type is not _DICT_ITEMS_TYPE:
            if left_type in _INPLACE_RIGHT_OPERANDS:
                if isinstance(frame_stack_read(frame, -1), CrossHairValue):
                    _intercept_inplace_operator(frame, codenum, left)
            return
        if _inplace_method_name(frame, codenum) == "__iadd__":
            return
        right = frame_stack_read(frame, -1)
        if isinstance(right, (CrossHairValue, dict_keys, dict_items)):
            pass
        elif type(right) is list or type(right) is tuple:
            if not any(map(_contains_symbolic, right)):
                return
        else:
            return
        frame_stack_write(frame, -2, IterableOperandSet(LinearSet(list(left))))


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
    register_opcode_patch(MatchClassInterceptor())
    register_opcode_patch(ModuloInterceptor())
    register_opcode_patch(ContainerOperatorInterceptor())
