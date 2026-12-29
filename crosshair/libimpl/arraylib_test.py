from array import array
from fractions import Fraction

import pytest

from crosshair.core import deep_realize, proxy_for_type
from crosshair.libimpl.arraylib import INT_TYPE_BOUNDS, SymbolicArray
from crosshair.statespace import MessageType
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing

TARGET = array("h", [-33, 0])


def test_mutated_array_compares_equal_to_concrete_array():
    def f(a: array) -> None:
        """post: a != TARGET"""
        a.append(0)

    check_states(f, MessageType.POST_FAIL)


def test_extend_keeps_items_before_out_of_range_value(space):
    a = SymbolicArray("B", [1])
    with ResumedTracing():
        with pytest.raises(OverflowError):
            a.extend([2, -1, 3])
        assert a == array("B", [1, 2])


def test_fromlist_is_atomic(space):
    a = SymbolicArray("B", [1])
    with ResumedTracing():
        with pytest.raises(OverflowError):
            a.fromlist([2, -1, 3])
        assert a == array("B", [1])
        with pytest.raises(TypeError):
            a.fromlist((2,))


def test_extended_array_compares_equal_to_concrete_array():
    def f(a: array) -> None:
        """post: a != TARGET"""
        a.extend([0])

    check_states(f, MessageType.POST_FAIL)


def test_array_with_insertion_compares_equal_to_concrete_array():
    def f(a: array) -> None:
        """
        pre: a.typecode == 'h'
        post: a != TARGET
        """
        a.insert(0, -33)

    check_states(f, MessageType.POST_FAIL)


@pytest.mark.parametrize("typecode", INT_TYPE_BOUNDS.keys())
def test_int_type_bounds_match_cpython(typecode):
    minval, maxval = INT_TYPE_BOUNDS[typecode]
    array(typecode, [minval, maxval - 1])
    with pytest.raises(OverflowError):
        array(typecode, [minval - 1])
    with pytest.raises(OverflowError):
        array(typecode, [maxval])


@pytest.mark.parametrize("typecode", INT_TYPE_BOUNDS.keys())
def test_frombytes_decodes_full_itemsize_values(typecode, space):
    itemsize = array(typecode).itemsize
    data = b"\x7f" * itemsize + b"\x80" * itemsize
    expected = array(typecode)
    expected.frombytes(data)
    a = SymbolicArray(typecode, [])
    with ResumedTracing():
        a.frombytes(data)
        assert list(a) == list(expected)


def test_frombytes_rejects_misaligned_length(space):
    a = SymbolicArray("h", [])
    with ResumedTracing():
        with pytest.raises(ValueError):
            a.frombytes(b"\x00")


def test_insert_negative_raises_on_unsigned(space):
    a = SymbolicArray("H", [])
    with ResumedTracing():
        with pytest.raises(OverflowError):
            a.insert(0, -3)


def test_setitem_negative_raises_on_unsigned(space):
    a = SymbolicArray("H", [0])
    with ResumedTracing():
        with pytest.raises(OverflowError):
            a[0] = -3


def test_setitem_checks_index_before_value(space):
    a = SymbolicArray("H", [])
    with ResumedTracing():
        with pytest.raises(IndexError):
            a[5] = -1


def test_add_same_typecode_concatenates(space):
    a = SymbolicArray("h", [1])
    with ResumedTracing():
        assert list(a + array("h", [2])) == [1, 2]


def test_type_error_cases(space):
    a = SymbolicArray("h", [])
    with ResumedTracing():
        with pytest.raises(TypeError):
            a.frombytes([1, 2, 3])  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            _ = a + array("b", [1])
        with pytest.raises(TypeError):
            _ = array("b", [1]) + a
        with pytest.raises(TypeError):
            a + [1]  # type: ignore[operator]
        with pytest.raises(TypeError):
            [1] + a  # type: ignore[operator]
        with pytest.raises(TypeError):
            a.extend(array("b", [1]))
        with pytest.raises(TypeError):
            a += array("b", [1])
        with pytest.raises(TypeError):
            a += [1]  # type: ignore[arg-type]


class HasIndex:
    def __index__(self):
        return 7


def _outcome(operation, *args):
    try:
        return operation(*args)
    except Exception as exc:
        return (type(exc), str(exc))


_ITEM_OPERATIONS = {
    "append": lambda a, item: a.append(item),
    "extend": lambda a, item: a.extend([4, item]),
    "fromlist": lambda a, item: a.fromlist([4, item]),
    "insert": lambda a, item: a.insert(1, item),
    "setitem": lambda a, item: a.__setitem__(0, item),
    "setitem-out-of-bounds": lambda a, item: a.__setitem__(9, item),
}


@pytest.mark.parametrize(
    "item",
    [5, True, HasIndex(), 1.0, 1.5, Fraction(1), "a", b"a", None],
    ids=lambda item: type(item).__name__ + str(item)[:3],
)
@pytest.mark.parametrize("operation", _ITEM_OPERATIONS.values(), ids=_ITEM_OPERATIONS)
def test_item_conversion_matches_cpython(space, operation, item):
    concrete = array("h", [1, 2, 3])
    expected = _outcome(operation, concrete, item)
    symbolic = SymbolicArray("h", [1, 2, 3])
    with ResumedTracing():
        actual = _outcome(operation, symbolic, item)
        items = symbolic.tolist()
    if isinstance(expected, tuple) and expected[0] is IndexError:
        assert actual[0] is IndexError
    else:
        assert actual == expected
    assert items == concrete.tolist()
    assert all(type(i) is int for i in items)


@pytest.mark.parametrize(
    "make_initializer",
    [
        lambda: b"\x01\x00",
        lambda: bytearray(b"\x01\x00"),
        lambda: b"\x01",
        lambda: memoryview(b"\x01\x00"),
        lambda: "ab",
        lambda: "",
        lambda: [True, HasIndex()],
        lambda: [1.5],
        lambda: (i for i in [1, 2]),
        lambda: array("b", [1]),
        lambda: array("d", [1.0]),
        lambda: array("u", "ab"),
        lambda: None,
        lambda: 5,
    ],
)
@pytest.mark.filterwarnings("ignore:The 'u' type code")
def test_constructor_matches_cpython(space, make_initializer):
    expected = _outcome(lambda: array("h", make_initializer()))
    concrete_initializer = make_initializer()
    with ResumedTracing():
        actual = _outcome(lambda: array("h", concrete_initializer))
    assert deep_realize(actual) == expected


def test_constructor_rejects_keywords(space):
    with ResumedTracing():
        with pytest.raises(TypeError):
            array(typecode="h")  # type: ignore[call-arg]


def test_constructor_decodes_symbolic_bytes(space):
    data = proxy_for_type(bytes, "data")
    with ResumedTracing():
        space.add(len(data) == 2)
        a = array("H", data)
        assert len(a) == 1
        assert space.is_possible(a[0] == 0x0102)
        assert space.is_possible(a[0] == 0xFFFF)


def test_stored_symbolics_stay_symbolic(space):
    number = proxy_for_type(int, "number")
    flag = proxy_for_type(bool, "flag")
    with ResumedTracing():
        space.add(number >= 0)
        space.add(number < 10)
        a = array("h", [number])
        a.append(flag)
        assert space.is_possible(a[0] == 3)
        assert space.is_possible(a[0] == 4)
        assert space.is_possible(a[1] == 0)
        assert space.is_possible(a[1] == 1)
        assert type(a[1]) is int


def test_symbolic_float_is_rejected(space):
    number = proxy_for_type(float, "number")
    a = SymbolicArray("h", [])
    with ResumedTracing():
        with pytest.raises(TypeError, match="'float' object cannot be interpreted"):
            a.append(number)


@pytest.mark.parametrize("key", [slice(0, 1), slice(None, None, 2)], ids=str)
@pytest.mark.parametrize(
    "value",
    [
        [5],
        (5,),
        b"ab",
        "ab",
        5,
        None,
        array("b", [5, 6]),
        array("h", [5, 6]),
    ],
    ids=str,
)
def test_slice_assignment_matches_cpython(space, key, value):
    concrete = array("h", [1, 2, 3])
    expected = _outcome(concrete.__setitem__, key, value)
    symbolic = SymbolicArray("h", [1, 2, 3])
    with ResumedTracing():
        actual = _outcome(lambda: symbolic.__setitem__(key, value))
        items = symbolic.tolist()
    assert actual == expected
    assert items == concrete.tolist()


@pytest.mark.parametrize(
    "operation",
    [
        lambda a: a.__delitem__(0),
        lambda a: a.__delitem__(slice(0, 2)),
        lambda a: a.__delitem__(slice(None, None, 2)),
        lambda a: a.pop(),
        lambda a: a.pop(0),
        lambda a: a.remove(2),
        lambda a: a.reverse(),
        lambda a: a.__setitem__(slice(1, 2), a),
    ],
)
def test_resizing_operations_match_cpython(space, operation):
    concrete = array("h", [1, 2, 3])
    expected = operation(concrete)
    symbolic = SymbolicArray("h", [1, 2, 3])
    with ResumedTracing():
        actual = operation(symbolic)
        items = symbolic.tolist()
    assert actual == expected
    assert items == concrete.tolist()


@pytest.mark.parametrize("name", ["sort", "copy", "clear"])
def test_list_only_methods_are_absent(space, name):
    a = SymbolicArray("h", [2, 1])
    with ResumedTracing():
        present = hasattr(a, name)
    assert present == hasattr(array, name)


@pytest.mark.parametrize(
    "buffer",
    [
        array("B", [1, 0]),
        array("b", [1, 0]),
        array("H", [1]),
        memoryview(b"\x01\x00"),
        memoryview(b"\x01\x00").cast("c"),
        memoryview(b"\x01\x00").cast("B", [1, 2]),
        memoryview(array("I", [1])),
        memoryview(b"\x01\x00\x02\x00")[::2],
        [1, 0],
        "ab",
        None,
        2,
    ],
    ids=lambda buffer: type(buffer).__name__,
)
def test_frombytes_matches_cpython(space, buffer):
    concrete = array("h")
    expected = _outcome(concrete.frombytes, buffer)
    symbolic = SymbolicArray("h", [])
    with ResumedTracing():
        actual = _outcome(lambda: symbolic.frombytes(buffer))
        items = symbolic.tolist()
    assert actual == expected
    assert items == concrete.tolist()


def test_frombytes_accepts_symbolic_array(space):
    a = SymbolicArray("h", [])
    with ResumedTracing():
        a.frombytes(SymbolicArray("B", [1, 1]))
        assert a.tolist() == [0x0101]


def test_symbolic_array_rejects_non_integer_append():
    def f(a: array) -> None:
        """
        post: True
        raises: TypeError
        """
        a.append(1.5)
        assert False, "unreachable"

    check_states(f, MessageType.CONFIRMED)
