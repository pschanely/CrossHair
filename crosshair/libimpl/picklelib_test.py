import io
import pickle
from typing import Dict, List, Tuple

import pytest

from crosshair.core import proxy_for_type
from crosshair.statespace import CANNOT_CONFIRM, POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing


class InheritingPickler(pickle.Pickler):
    pass


class Holder:
    def __init__(self, value):
        self.value = value


def _pickle_with_dumps(obj):
    return pickle.dumps(obj)


def _pickle_with_dump(obj):
    buf = io.BytesIO()
    pickle.dump(obj, buf)
    return buf.getvalue()


def _pickle_with_dump_keywords(obj):
    buf = io.BytesIO()
    pickle.dump(obj=obj, file=buf)
    return buf.getvalue()


def _pickler_function(pickler_type):
    def pickle_with_pickler(obj):
        buf = io.BytesIO()
        pickler_type(buf).dump(obj)
        return buf.getvalue()

    return pickle_with_pickler


pickling_functions = pytest.mark.parametrize(
    "pickle_fn",
    [
        _pickle_with_dumps,
        _pickle_with_dump,
        _pickle_with_dump_keywords,
        _pickler_function(pickle.Pickler),
        _pickler_function(InheritingPickler),
    ],
    ids=["dumps", "dump", "dump-keywords", "Pickler", "InheritingPickler"],
)


@pickling_functions
@pytest.mark.parametrize(
    "typ, value",
    [
        (int, 3),
        (bool, True),
        (float, 1.5),
        (str, "ab"),
        (bytes, b"ab"),
        (List[int], [1, 2]),
        (Tuple[int, ...], (1, 2)),
        (Dict[int, int], {1: 2}),
    ],
    ids=str,
)
def test_pickling_symbolic_matches_concrete(space, pickle_fn, typ, value):
    symbolic = proxy_for_type(typ, "symbolic")
    with ResumedTracing():
        if isinstance(value, dict):
            space.add(len(symbolic) == len(value))
            for key, item in value.items():
                space.add(symbolic[key] == item)
        else:
            space.add(symbolic == value)
        pickled = pickle_fn(symbolic)
    assert pickled == pickle_fn(value)


@pickling_functions
def test_pickling_nested_symbolic(space, pickle_fn):
    number = proxy_for_type(int, "number")
    with ResumedTracing():
        space.add(number == 3)
        pickled = pickle_fn([Holder(number)])
    [holder] = pickle.loads(pickled)
    assert type(holder.value) is int
    assert holder.value == 3


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_dump_accepts_symbolic_protocol(space, protocol):
    symbolic_protocol = proxy_for_type(int, "protocol")
    buf = io.BytesIO()
    with ResumedTracing():
        space.add(symbolic_protocol == protocol)
        pickle.dump([1, "a"], buf, symbolic_protocol)
    assert buf.getvalue() == pickle.dumps([1, "a"], protocol)


@pytest.mark.parametrize("function", ["dump", "dumps"])
def test_buffer_callback_is_not_copied(space, function):
    class Collector:
        def __init__(self):
            self.buffers = []

        def collect(self, buffer):
            self.buffers.append(buffer)

    collector = Collector()
    obj = pickle.PickleBuffer(b"data")
    with ResumedTracing():
        if function == "dump":
            pickle.dump(obj, io.BytesIO(), 5, buffer_callback=collector.collect)
        else:
            pickle.dumps(obj, 5, buffer_callback=collector.collect)
    assert len(collector.buffers) == 1


def test_round_trip_through_dump_is_not_an_error():
    def f(x: int) -> int:
        """post: _ == x"""
        buf = io.BytesIO()
        pickle.dump(x, buf)
        return pickle.loads(buf.getvalue())

    check_states(f, CANNOT_CONFIRM)


def test_counterexample_found_through_pickler():
    def f(x: int) -> int:
        """post: _ != 0"""
        buf = io.BytesIO()
        pickle.Pickler(buf).dump(x)
        return pickle.loads(buf.getvalue())

    check_states(f, POST_FAIL)
