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


class GcIsolation:
    """
    Confine garbage collection inside the block to explicit collections.

    On entry, collects all garbage, disables automatic collection, and wraps
    each existing ``gc.callbacks`` entry so that it runs with tracing off.
    Explicit collections still run, and so do callbacks registered inside the
    block, with whatever tracing status the collection has.

    On exit, restores the original callbacks (keeping ones registered inside
    the block) and re-enables automatic collection if it was enabled on entry.
    """

    def __init__(self) -> None:
        self._was_enabled = False
        self._wrappers: List[_UntracedGcCallback] = []
        self._collections_on_entry = 0

    @assert_tracing(False)
    def __enter__(self) -> "GcIsolation":
        gc.collect()
        self._was_enabled = gc.isenabled()
        gc.disable()
        self._collections_on_entry = _count_collections()
        callbacks = gc.callbacks
        for idx, callback in enumerate(callbacks):
            if not isinstance(callback, _UntracedGcCallback):
                wrapper = _UntracedGcCallback(callback)
                callbacks[idx] = wrapper
                self._wrappers.append(wrapper)
        return self

    @assert_tracing(False)
    def __exit__(self, *a: object) -> None:
        wrapper_ids = set(map(id, self._wrappers))
        callbacks = gc.callbacks
        for idx, callback in enumerate(callbacks):
            if id(callback) in wrapper_ids:
                callbacks[idx] = callback.callback  # type: ignore
        self._wrappers.clear()
        if self._was_enabled:
            gc.enable()

    @assert_tracing(True)
    def collect_new_garbage(self) -> None:
        """
        Collect garbage like ``collect_garbage``.

        Covers at least every object allocated since entry.
        """
        with NoTracing():
            collected_since_entry = _count_collections() != self._collections_on_entry
        collect_garbage(2 if collected_since_entry else 0)


def _count_collections() -> int:
    return sum(stats["collections"] for stats in gc.get_stats())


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
