import gc
import sys
from typing import Callable, Dict, List, Literal, Optional

from crosshair.tracers import NoTracing, ResumedTracing
from crosshair.util import ControlFlowException, NotDeterministic, assert_tracing

GcPhase = Literal["start", "stop"]
GcCallback = Callable[[GcPhase, Dict[str, int]], object]


class _UntracedGcCallback:
    """Runs a ``gc.callbacks`` entry with tracing off; compares equal to it."""

    def __init__(self, callback: GcCallback):
        self.callback = callback

    def __call__(self, phase: GcPhase, info: Dict[str, int]) -> None:
        with NoTracing():
            self.callback(phase, info)

    def __eq__(self, other: object) -> bool:
        return self.callback == other

    def __hash__(self) -> int:
        return hash(self.callback)


_FULL_COLLECTION_INTERVAL = 50
_entries_since_full_collection = 0
_freezing = False


def _has_frozen_objects() -> bool:
    if sys.version_info[:2] == (3, 12):
        # Collections move immortal objects into the permanent generation, so
        # the freeze count cannot tell whether anything else froze objects.
        return False
    return gc.get_freeze_count() > 0


class GcIsolation:
    """
    Confine garbage collection inside the block to explicit collections.

    On entry, disables automatic collection and wraps each existing
    ``gc.callbacks`` entry so that it runs with tracing off. Explicit
    collections still run, and so do callbacks registered inside the block,
    with whatever tracing status the collection has.

    Unless an enclosing block or anything else has frozen objects, collects the
    youngest generation (or, periodically, all of them) and then freezes every
    object, so that collections inside the block only see objects created
    inside it. Otherwise, collects all garbage instead. On Python 3.12, objects
    frozen outside of these blocks go undetected.

    On exit, unfreezes all objects if it froze them (including any frozen
    inside the block), restores the original callbacks (keeping ones
    registered inside the block), and re-enables automatic collection if it
    was enabled on entry.
    """

    def __init__(self) -> None:
        self._was_enabled = False
        self._froze = False
        self._wrappers: List[_UntracedGcCallback] = []

    @assert_tracing(False)
    def __enter__(self) -> "GcIsolation":
        global _entries_since_full_collection, _freezing
        self._froze = not _freezing and not _has_frozen_objects()
        if self._froze:
            _freezing = True
            _entries_since_full_collection += 1
            if _entries_since_full_collection >= _FULL_COLLECTION_INTERVAL:
                _entries_since_full_collection = 0
                gc.collect()
            else:
                gc.collect(0)
            gc.freeze()
        else:
            gc.collect()
        self._was_enabled = gc.isenabled()
        gc.disable()
        callbacks = gc.callbacks
        for idx, callback in enumerate(callbacks):
            if not isinstance(callback, _UntracedGcCallback):
                wrapper = _UntracedGcCallback(callback)
                callbacks[idx] = wrapper
                self._wrappers.append(wrapper)
        return self

    def __exit__(self, *a: object) -> None:
        global _freezing
        with NoTracing():
            wrapper_ids = set(map(id, self._wrappers))
            callbacks = gc.callbacks
            for idx, callback in enumerate(callbacks):
                if id(callback) in wrapper_ids:
                    callbacks[idx] = callback.callback  # type: ignore
            self._wrappers.clear()
            if self._froze:
                gc.unfreeze()
                _freezing = False
            if self._was_enabled:
                gc.enable()


@assert_tracing(True)
def collect_garbage(generation: int = 2) -> None:
    """
    Collect garbage in the given generation and younger ones.

    As in ``gc.collect()``, exceptions raised by finalizers and callbacks are
    passed to ``sys.unraisablehook``, except for CrossHair's own exceptions for
    abandoning a path: the first of those is raised after the collection.
    """
    with NoTracing():
        abandoning_exc: Optional[BaseException] = None
        prev_hook = sys.unraisablehook

        def on_unraisable(unraisable: "sys.UnraisableHookArgs") -> None:
            nonlocal abandoning_exc
            with NoTracing():
                exc = unraisable.exc_value
                if isinstance(exc, (ControlFlowException, NotDeterministic)):
                    if abandoning_exc is None:
                        abandoning_exc = exc
                else:
                    prev_hook(unraisable)

        sys.unraisablehook = on_unraisable
        try:
            with ResumedTracing():
                gc.collect(generation)
        finally:
            sys.unraisablehook = prev_hook
        if abandoning_exc is not None:
            raise abandoning_exc
