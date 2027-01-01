import io
import pickle
import weakref
from typing import Dict, List, Tuple

import pytest

from crosshair.core import proxy_for_type
from crosshair.statespace import CANNOT_CONFIRM, POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing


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


pickling_functions = pytest.mark.parametrize(
    "pickle_fn",
    [
        _pickle_with_dumps,
        _pickle_with_dump,
        _pickle_with_dump_keywords,
    ],
    ids=["dumps", "dump", "dump-keywords"],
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


def test_pickler_keeps_identity_across_dumps(space):
    shared = [1, 2]
    buf = io.BytesIO()
    with ResumedTracing():
        pickler = pickle.Pickler(buf)
        pickler.dump(shared)
        pickler.dump(shared)
    buf.seek(0)
    unpickler = pickle.Unpickler(buf)
    assert unpickler.load() is unpickler.load()


def test_pickler_keeps_symbolic_identity_across_dumps(space):
    shared = proxy_for_type(List[int], "shared")
    buf = io.BytesIO()
    with ResumedTracing():
        space.add(shared == [1, 2])
        pickler = pickle.Pickler(buf)
        pickler.dump(shared)
        pickler.dump(shared)
    buf.seek(0)
    unpickler = pickle.Unpickler(buf)
    assert unpickler.load() is unpickler.load()


def test_pickler_subclass_dump_keeps_symbolic_identity(space):
    # super().dump() is resolved back to this override, so the override itself
    # has to call Pickler.dump. An override that only calls super().dump() runs
    # the C implementation on the symbolic and still raises PicklingError.
    class RecordingPickler(pickle.Pickler):
        def dump(self, obj):
            pickle.Pickler.dump(self, obj)

    shared = proxy_for_type(List[int], "shared")
    buf = io.BytesIO()
    with ResumedTracing():
        space.add(shared == [1, 2])
        pickler = RecordingPickler(buf)
        pickler.dump(shared)
        pickler.dump(shared)
    buf.seek(0)
    unpickler = pickle.Unpickler(buf)
    assert unpickler.load() is unpickler.load()


def test_pickler_persistent_id_matches_repeated_symbolic(space):
    class RememberingPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if obj == [1, 2]:
                return "the-shared-list"
            return None

    shared = proxy_for_type(List[int], "shared")
    buf = io.BytesIO()
    with ResumedTracing():
        space.add(shared == [1, 2])
        pickler = RememberingPickler(buf)
        pickler.dump(shared)
        pickler.dump(shared)
    # The second dump stores a memo reference to the first persistent id.
    assert buf.getvalue().count(b"the-shared-list") == 1


def test_pickler_re_realizes_a_mutated_symbolic(space):
    items = proxy_for_type(List[int], "items")
    buf = io.BytesIO()
    with ResumedTracing():
        space.add(items == [1])
        pickler = pickle.Pickler(buf)
        pickler.dump(items)
        items.append(2)
        pickler.dump(items)
    buf.seek(0)
    unpickler = pickle.Unpickler(buf)
    assert unpickler.load() == [1]
    assert unpickler.load() == [1, 2]


def test_pickler_cache_holds_the_original_not_a_weak_copy(space):
    """
    A realized list cannot be a weak key, so the cache holds the original.

    Holding it is what lets a later dump find the same realization. A weak
    cache of the copy would have lost it, and the two dumps would load as
    different objects.
    """
    items = proxy_for_type(List[int], "items")
    lists = []

    class WatchingPickler(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, list):
                lists.append(obj)
            return None

    buf = io.BytesIO()
    with ResumedTracing():
        space.add(items == [1, 2])
        pickler = WatchingPickler(buf)
        pickler.dump(items)
        assert lists == [[1, 2]]
        with pytest.raises(TypeError):
            weakref.ref(lists[0])
        pickler.dump(items)
        # The second dump is handed the same realized list, not a new copy.
        assert lists[1] is lists[0]
    buf.seek(0)
    unpickler = pickle.Unpickler(buf)
    assert unpickler.load() is unpickler.load()
