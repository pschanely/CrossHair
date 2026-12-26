"""Import-triggered lazy registration for optional and deferred modules."""

import importlib
import importlib.abc
import sys
import threading
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

from crosshair.tracers import NoTracing

_LOCK = threading.RLock()
_PENDING_REGISTRATIONS: Dict[str, List[Callable[[], None]]] = {}
_FIRED_CALLBACKS: Dict[str, List[Callable[[], None]]] = {}
_FIRE_ATTEMPTS: Dict[str, int] = {}
_WRAPPED_LOADS: Dict[str, int] = {}


def _is_module_ready(module_name: str) -> bool:
    return (
        sys.modules.get(module_name) is not None and module_name not in _WRAPPED_LOADS
    )


def _run_callback(module_name: str, callback: Callable[[], None]) -> None:
    with _LOCK:
        fired = _FIRED_CALLBACKS.setdefault(module_name, [])
        if callback in fired:
            return
        fired.append(callback)
    try:
        with NoTracing():
            callback()
    except BaseException:
        with _LOCK:
            fired.remove(callback)
        raise


def _requeue(module_name: str, callbacks: Sequence[Callable[[], None]]) -> None:
    if not callbacks:
        return
    with _LOCK:
        pending = _PENDING_REGISTRATIONS.setdefault(module_name, [])
        for callback in callbacks:
            if callback not in pending:
                pending.append(callback)


def _fire_pending(module_name: str) -> None:
    first_error: Optional[Exception] = None
    failed: List[Callable[[], None]] = []
    try:
        while True:
            with _LOCK:
                callbacks = _PENDING_REGISTRATIONS.pop(module_name, None)
                if not callbacks:
                    break
                _FIRE_ATTEMPTS[module_name] = _FIRE_ATTEMPTS.get(module_name, 0) + 1
            next_idx = 0
            try:
                for idx, callback in enumerate(callbacks):
                    next_idx = idx
                    try:
                        _run_callback(module_name, callback)
                    except Exception as exc:
                        failed.append(callback)
                        if first_error is None:
                            first_error = exc
                next_idx = len(callbacks)
            finally:
                _requeue(module_name, callbacks[next_idx:])
    finally:
        _requeue(module_name, failed)
    if first_error is not None:
        raise first_error


def _enter_wrapped_load(module_name: str) -> None:
    with _LOCK:
        _WRAPPED_LOADS[module_name] = _WRAPPED_LOADS.get(module_name, 0) + 1


def _exit_wrapped_load(module_name: str) -> None:
    with _LOCK:
        count = _WRAPPED_LOADS.get(module_name, 0)
        if count <= 1:
            _WRAPPED_LOADS.pop(module_name, None)
        else:
            _WRAPPED_LOADS[module_name] = count - 1


def _exec_and_fire(
    exec_module: Callable[[ModuleType], None], module: ModuleType, fullname: str
) -> None:
    if sys.modules.get(fullname) is not module:
        exec_module(module)
        return
    _enter_wrapped_load(fullname)
    try:
        exec_module(module)
        _fire_pending(fullname)
    finally:
        _exit_wrapped_load(fullname)


def _hook_instance_exec_module(loader: Any, fullname: str) -> bool:
    original = loader.exec_module

    def exec_module(module: ModuleType) -> None:
        if vars(loader).get("exec_module") is exec_module:
            del loader.exec_module
        if getattr(module, "__name__", None) == fullname:
            _exec_and_fire(original, module, fullname)
        else:
            original(module)

    try:
        loader.exec_module = exec_module
    except (AttributeError, TypeError):
        return False
    return True


class _PostImportExecLoader(importlib.abc.Loader):
    def __init__(self, loader: Any, fullname: str) -> None:
        self._loader = loader
        self._fullname = fullname

    def create_module(self, spec: ModuleSpec) -> Optional[ModuleType]:
        create_module = getattr(self._loader, "create_module", None)
        if create_module is None:
            return None
        orig_spec_loader = spec.loader
        if orig_spec_loader is self:
            spec.loader = self._loader
        try:
            return create_module(spec)
        finally:
            if spec.loader is self._loader:
                spec.loader = orig_spec_loader

    def exec_module(self, module: ModuleType) -> None:
        if getattr(module, "__loader__", None) is self:
            module.__loader__ = self._loader
        spec = getattr(module, "__spec__", None)
        if spec is not None and spec.loader is self:
            spec.loader = self._loader
        _exec_and_fire(self._loader.exec_module, module, self._fullname)

    def __getattr__(self, name: str) -> Any:
        if name == "_loader":
            raise AttributeError(name)
        return getattr(self._loader, name)


class _PostImportLegacyLoader:
    def __init__(self, loader: Any, fullname: str, spec: ModuleSpec) -> None:
        self._loader = loader
        self._fullname = fullname
        self._spec = spec

    def load_module(self, fullname: str) -> ModuleType:
        if self._spec.loader is self:
            self._spec.loader = self._loader
        _enter_wrapped_load(self._fullname)
        try:
            module = self._loader.load_module(fullname)
            if getattr(module, "__loader__", None) is self:
                module.__loader__ = self._loader
            mod_spec = getattr(module, "__spec__", None)
            if mod_spec is not None and mod_spec.loader is self:
                mod_spec.loader = self._loader
            _fire_pending(self._fullname)
            return module
        finally:
            _exit_wrapped_load(self._fullname)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


def _wrap_loader(loader: Any, fullname: str, spec: ModuleSpec) -> Any:
    if isinstance(loader, (_PostImportExecLoader, _PostImportLegacyLoader)):
        if loader._fullname == fullname:
            return loader
    if hasattr(loader, "exec_module"):
        if not isinstance(loader, type) and _hook_instance_exec_module(
            loader, fullname
        ):
            return loader
        return _PostImportExecLoader(loader, fullname)
    if hasattr(loader, "load_module"):
        return _PostImportLegacyLoader(loader, fullname, spec)
    return loader


class _LazyRegistrationFinder(importlib.abc.MetaPathFinder):
    _is_crosshair_lazy_finder = True

    def __init__(self) -> None:
        self._local = threading.local()

    def _in_progress(self) -> Set[str]:
        in_progress: Optional[Set[str]] = getattr(self._local, "in_progress", None)
        if in_progress is None:
            in_progress = set()
            self._local.in_progress = in_progress
        return in_progress

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Optional[ModuleType] = None,
    ) -> Optional[ModuleSpec]:
        in_progress = self._in_progress()
        with _LOCK:
            watched = fullname in _PENDING_REGISTRATIONS
        if not watched or fullname in in_progress:
            return None
        in_progress.add(fullname)
        try:
            meta_path = list(sys.meta_path)
            try:
                start = meta_path.index(self) + 1
            except ValueError:
                start = 0
            for finder in meta_path[start:]:
                if getattr(finder, "_is_crosshair_lazy_finder", False):
                    continue
                find_spec = getattr(finder, "find_spec", None)
                if find_spec is None:
                    continue
                spec = find_spec(fullname, path, target)
                if spec is not None:
                    if spec.loader is not None:
                        spec.loader = _wrap_loader(spec.loader, fullname, spec)
                    return spec
            return None
        finally:
            in_progress.discard(fullname)


_FINDER = _LazyRegistrationFinder()


def _ensure_finder_installed() -> None:
    with _LOCK:
        if sys.meta_path and sys.meta_path[0] is _FINDER:
            return
        sys.meta_path[:] = [
            finder
            for finder in sys.meta_path
            if finder is not _FINDER
            and not getattr(finder, "_is_crosshair_lazy_finder", False)
        ]
        sys.meta_path.insert(0, _FINDER)


def register_lazy_module(module_name: str, callback: Callable[[], None]) -> None:
    """
    Run ``callback`` once ``module_name`` has finished importing.

    If ``module_name`` is already in ``sys.modules`` (and not currently inside
    a wrapped lazy load), ``callback`` runs immediately with tracing disabled.
    Otherwise ``callback`` is queued and invoked right after the module
    finishes executing, before the importer receives it. Each ``callback``
    (by ``==``) runs at most once per registration cycle until registrations
    are reset. If a callback raises, remaining callbacks for the module still
    run, the first error propagates, and the failed callback stays pending so
    that it runs again on the next import attempt.
    """
    _ensure_finder_installed()
    run_now = False
    with _LOCK:
        if callback in _FIRED_CALLBACKS.get(module_name, ()):
            return
        if _is_module_ready(module_name):
            run_now = True
        else:
            pending = _PENDING_REGISTRATIONS.setdefault(module_name, [])
            if callback not in pending:
                pending.append(callback)
    if run_now:
        _run_callback(module_name, callback)


def load_lazy_registrations(module_names: Optional[Iterable[str]] = None) -> None:
    """
    Import and fire pending lazy registrations whose target modules can be imported.

    ``ImportError`` raised while importing the target module itself (for example,
    an uninstalled optional dependency) is skipped; ``ImportError`` raised by a
    registration callback propagates.
    """
    _ensure_finder_installed()
    with _LOCK:
        targets = (
            list(_PENDING_REGISTRATIONS.keys())
            if module_names is None
            else list(module_names)
        )
    for module_name in targets:
        with _LOCK:
            if module_name not in _PENDING_REGISTRATIONS:
                continue
            attempts_before = _FIRE_ATTEMPTS.get(module_name, 0)
        try:
            importlib.import_module(module_name)
        except ImportError:
            with _LOCK:
                if _FIRE_ATTEMPTS.get(module_name, 0) == attempts_before:
                    continue
            raise
        if _is_module_ready(module_name):
            _fire_pending(module_name)


def clear_lazy_registrations() -> None:
    with _LOCK:
        _PENDING_REGISTRATIONS.clear()
        _FIRED_CALLBACKS.clear()
        _FIRE_ATTEMPTS.clear()
