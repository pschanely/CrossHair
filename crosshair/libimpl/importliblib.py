from importlib._bootstrap import _exec, _find_and_load_unlocked  # type: ignore
from types import ModuleType

from crosshair import NoTracing, deep_realize, realize, register_patch


# Do not import with tracing enabled.
# (it's expensive, and won't behave deterministically)
#
# NOTE: _find_and_load_unlocked covers the import statement, __import__, and
# importlib.import_module; importlib.reload only goes through _exec.
def __find_and_load_unlocked(name, *a, **kw):
    name = realize(name)
    with NoTracing():
        return _find_and_load_unlocked(name, *a, **kw)


def __exec(*a, **kw):
    with NoTracing():
        return _exec(*a, **kw)


def _import(name: str, *a, **kw) -> ModuleType:
    with NoTracing():
        name = realize(name)
        if "fromlist" in kw:
            kw["fromlist"] = deep_realize(kw["fromlist"])
        elif len(a) >= 3:
            a = (*a[:2], deep_realize(a[2]), *a[3:])
    return __import__(name, *a, **kw)


def make_registrations() -> None:
    register_patch(_find_and_load_unlocked, __find_and_load_unlocked)
    register_patch(_exec, __exec)
    register_patch(__import__, _import)
