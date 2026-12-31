import gc
import sys

import pytest

from crosshair import gc_isolation
from crosshair.gc_isolation import GcIsolation
from crosshair.statespace import CANNOT_CONFIRM, CONFIRMED, optional_context_statespace
from crosshair.test_util import check_states
from crosshair.tracers import ResumedTracing, is_tracing
from crosshair.util import IgnoreAttempt


def tracing_status():
    return (is_tracing(), optional_context_statespace() is not None)


@pytest.fixture
def registered_callback():
    statuses = []

    def callback(phase, info):
        statuses.append(tracing_status())

    gc.callbacks.append(callback)
    try:
        yield callback, statuses
    finally:
        if callback in gc.callbacks:
            gc.callbacks.remove(callback)


def test_existing_callback_runs_untraced(registered_callback):
    callback, statuses = registered_callback
    inner_statuses = []

    def inner_callback(phase, info):
        inner_statuses.append(tracing_status())

    def f(x: int):
        """post: True"""
        gc.callbacks.append(inner_callback)
        gc.collect()
        gc.callbacks.remove(inner_callback)
        return x

    check_states(f, CONFIRMED)
    assert len(inner_statuses) > 0
    assert set(inner_statuses) == {(True, True)}
    assert (False, True) in statuses
    assert not any(traced for traced, _ in statuses)
    assert gc.callbacks.count(callback) == 1
    assert any(cb is callback for cb in gc.callbacks)


def test_existing_callback_can_be_removed_during_path(registered_callback):
    callback, _ = registered_callback

    def f(x: int):
        """post: True"""
        if callback in gc.callbacks:
            gc.callbacks.remove(callback)
        return x

    check_states(f, CONFIRMED)
    assert callback not in gc.callbacks
    assert not any(getattr(cb, "callback", None) is callback for cb in gc.callbacks)


class Cycle:
    def __init__(self, on_finalize):
        self.on_finalize = on_finalize
        self.me = self

    def __del__(self):
        self.on_finalize()


def test_path_garbage_is_finalized_traced_at_path_end():
    statuses = []

    def f(x: int):
        """post: True"""
        Cycle(lambda: statuses.append(tracing_status()))
        return x

    check_states(f, CONFIRMED)
    assert len(statuses) > 0
    assert set(statuses) == {(True, True)}


def test_path_garbage_surviving_a_collection_is_finalized_at_path_end():
    statuses = []

    def f(x: int):
        """post: True"""
        cycle = Cycle(lambda: statuses.append(tracing_status()))
        gc.collect()
        assert not statuses
        del cycle
        return x

    check_states(f, CONFIRMED)
    assert len(statuses) > 0
    assert set(statuses) == {(True, True)}


def test_path_garbage_can_branch_when_finalized():
    signs = []

    def f(x: int):
        """post: True"""
        Cycle(lambda: signs.append(bool(x > 0)))
        return x

    check_states(f, CONFIRMED)
    assert set(signs) == {True, False}


def test_finalizer_errors_at_path_end_are_unraisable(monkeypatch):
    unraisables = []
    monkeypatch.setattr(sys, "unraisablehook", unraisables.append)

    def fail():
        raise ValueError("finalizer failed")

    def f(x: int):
        """post: True"""
        Cycle(fail)
        return x

    check_states(f, CONFIRMED)
    assert len(unraisables) > 0
    assert {type(u.exc_value) for u in unraisables} == {ValueError}


def test_finalizer_can_abandon_path_at_path_end():
    def ignore():
        raise IgnoreAttempt

    def f(x: int):
        """post: True"""
        Cycle(ignore)
        return x

    check_states(f, CANNOT_CONFIRM)


@pytest.mark.parametrize("initially_enabled", [True, False])
def test_automatic_collection_is_paused_during_path(initially_enabled):
    enabled_during_path = []

    def f(x: int):
        """post: True"""
        enabled_during_path.append(gc.isenabled())
        return x

    was_enabled = gc.isenabled()
    if not initially_enabled:
        gc.disable()
    try:
        check_states(f, CONFIRMED)
        assert gc.isenabled() == initially_enabled
    finally:
        if was_enabled:
            gc.enable()
    assert set(enabled_during_path) == {False}


def test_nested_isolation_restores_callbacks(registered_callback):
    callback, _ = registered_callback
    was_enabled = gc.isenabled()

    def is_wrapped():
        return not any(cb is callback for cb in gc.callbacks)

    with GcIsolation():
        with GcIsolation():
            assert is_wrapped()
            assert not gc.isenabled()
        assert is_wrapped()
        assert not gc.isenabled()
    assert not is_wrapped()
    assert gc.callbacks.count(callback) == 1
    assert gc.isenabled() == was_enabled


@pytest.mark.skipif(
    sys.version_info[:2] == (3, 12),
    reason="On 3.12, collections freeze immortal objects",
)
def test_nested_isolation_unfreezes_once():
    assert gc.get_freeze_count() == 0
    with GcIsolation():
        frozen = gc.get_freeze_count()
        assert frozen > 0
        with GcIsolation():
            pass
        assert gc.get_freeze_count() >= frozen
    assert gc.get_freeze_count() == 0


@pytest.mark.skipif(
    sys.version_info[:2] == (3, 12),
    reason="On 3.12, collections freeze immortal objects",
)
def test_isolation_keeps_existing_freeze():
    gc.freeze()
    try:
        frozen = gc.get_freeze_count()
        with GcIsolation():
            pass
        assert gc.get_freeze_count() >= frozen
    finally:
        gc.unfreeze()


def test_objects_from_before_isolation_are_not_collected_inside():
    finalized = []
    cycle = Cycle(lambda: finalized.append(True))
    with GcIsolation():
        del cycle
        gc.collect()
        assert finalized == []
    gc.collect()
    assert finalized == [True]


def test_isolation_freezes_after_full_collection():
    finalized = []
    cycle = Cycle(lambda: finalized.append(True))
    gc.collect()
    with GcIsolation():
        with GcIsolation():
            del cycle
            gc.collect()
            assert finalized == []
    gc.collect()
    assert finalized == [True]


def test_isolation_periodically_collects_old_garbage(monkeypatch):
    finalized = []
    cycle = Cycle(lambda: finalized.append(True))
    gc.collect()
    del cycle
    monkeypatch.setattr(gc_isolation, "_FULL_COLLECTION_INTERVAL", 1)
    with GcIsolation():
        assert finalized == [True]


def test_exit_while_tracing_restores_gc(space):
    was_enabled = gc.isenabled()
    isolation = GcIsolation()
    isolation.__enter__()
    with ResumedTracing():
        isolation.__exit__(None, None, None)
    assert gc.isenabled() == was_enabled
    assert not gc_isolation._freezing
