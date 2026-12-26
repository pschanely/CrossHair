import copy
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import subprocess
import sys
import types

import pytest

import crosshair
from crosshair import core as crosshair_core
from crosshair import core_and_libs
from crosshair.core import (
    _ACTIVE_PATCHES,
    _PATCH_REGISTRATIONS,
    _SIMPLE_PROXIES,
    Patched,
    _reset_all_registrations,
    proxy_for_type,
    register_lazy_module,
    register_patch,
    register_type,
    standalone_statespace,
)
from crosshair.lazy_registration import (
    _FINDER,
    _FIRED_CALLBACKS,
    _PENDING_REGISTRATIONS,
    _LazyRegistrationFinder,
    _PostImportExecLoader,
    _PostImportLegacyLoader,
    load_lazy_registrations,
)
from crosshair.statespace import POST_FAIL
from crosshair.test_util import check_states
from crosshair.tracers import (
    COMPOSITE_TRACER,
    NoTracing,
    PushedModule,
    ResumedTracing,
    TracingModule,
    is_tracing,
)
from crosshair.util import CrossHairInternal


@pytest.fixture
def lazy_cleanup():
    modules = []
    patches = []
    types_ = []
    finders = []
    yield modules, patches, types_, finders
    for finder in finders:
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)
    for entity in patches:
        _PATCH_REGISTRATIONS.pop(entity, None)
        assert not any(
            orig is entity for _, orig in COMPOSITE_TRACER.patching_module.nextfn
        )
        assert COMPOSITE_TRACER.patching_module.overrides.get(entity, entity) is entity
        COMPOSITE_TRACER.patching_module.overrides.pop(entity, None)
    for typ in types_:
        _SIMPLE_PROXIES.pop(typ, None)
    for name in modules:
        _PENDING_REGISTRATIONS.pop(name, None)
        _FIRED_CALLBACKS.pop(name, None)
        sys.modules.pop(name, None)


def test_package_root_exports_register_lazy_module():
    assert crosshair.register_lazy_module is register_lazy_module


def test_uninstalled_optional_module_never_fires_or_raises(lazy_cleanup):
    modules, _, _, _ = lazy_cleanup
    mod_name = "_crosshair_not_installed_optional_pkg_xyz"
    modules.append(mod_name)
    fired = []
    register_lazy_module(mod_name, lambda: fired.append(True))
    assert mod_name in _PENDING_REGISTRATIONS
    assert fired == []
    load_lazy_registrations([mod_name])
    assert fired == []
    assert mod_name in _PENDING_REGISTRATIONS


def test_unloaded_stdlib_modules_stay_unimported_at_startup():
    script = (
        "import sys\n"
        "import crosshair.core_and_libs\n"
        "for mod in ('hashlib', 'heapq', 'pickle', 'crosshair.libimpl.hashliblib', "
        "'crosshair.libimpl.heapqlib', 'crosshair.libimpl.picklelib'):\n"
        "    assert mod not in sys.modules, f'{mod} was eagerly imported'\n"
        "if 'msvcrt' in sys.modules:\n"
        "    assert 'crosshair.libimpl.msvcrtlib' in sys.modules, (\n"
        "        'crosshair.libimpl.msvcrtlib did not register for pre-imported msvcrt'\n"
        "    )\n"
        "else:\n"
        "    assert 'crosshair.libimpl.msvcrtlib' not in sys.modules, (\n"
        "        'crosshair.libimpl.msvcrtlib was eagerly imported'\n"
        "    )\n"
        "import pickle\n"
        "assert 'crosshair.libimpl.picklelib' in sys.modules\n"
        "from crosshair.core import _PATCH_REGISTRATIONS\n"
        "assert pickle.dumps in _PATCH_REGISTRATIONS\n"
        "import heapq\n"
        "assert 'crosshair.libimpl.heapqlib' in sys.modules\n"
        "assert heapq.heapify in _PATCH_REGISTRATIONS\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_deferred_import_fires_after_exec_before_first_use(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, patches, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_order_mod"
    modules.append(mod_name)
    (tmp_path / f"{mod_name}.py").write_text(
        "LOADER_IN_EXEC = __loader__\n"
        "SPEC_LOADER_IN_EXEC = __spec__.loader\n"
        "VALUE = 10\n"
        "def compute(x):\n"
        "    return x + VALUE\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    events = []

    def on_import():
        mod = sys.modules[mod_name]
        events.append(("callback", mod.VALUE, is_tracing()))
        patches.append(mod.compute)
        register_patch(mod.compute, lambda x: x + 100)

    register_lazy_module(mod_name, on_import)
    assert events == []
    mod = importlib.import_module(mod_name)
    assert events == [("callback", 10, False)]
    assert not isinstance(mod.LOADER_IN_EXEC, _PostImportExecLoader)
    assert not isinstance(mod.SPEC_LOADER_IN_EXEC, _PostImportExecLoader)
    assert not isinstance(mod.__loader__, _PostImportExecLoader)
    assert not isinstance(mod.__spec__.loader, _PostImportExecLoader)
    assert mod.compute in _PATCH_REGISTRATIONS
    assert mod_name not in _PENDING_REGISTRATIONS


def test_builtin_importer_module_fires_and_restores_loader(lazy_cleanup):
    modules, _, _, _ = lazy_cleanup
    candidates = [
        n for n in sys.builtin_module_names if n not in sys.modules and n != "__main__"
    ]
    if not candidates:
        pytest.skip("all builtin modules already loaded")
    mod_name = candidates[0]
    modules.append(mod_name)
    fired = []
    register_lazy_module(mod_name, lambda: fired.append(mod_name))
    mod = importlib.import_module(mod_name)
    assert fired == [mod_name]
    assert not isinstance(mod.__loader__, _PostImportExecLoader)
    assert not isinstance(mod.__spec__.loader, _PostImportExecLoader)


def test_submodule_import_fires_for_exact_fullname_only(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, _, _, _ = lazy_cleanup
    sub_name = "_ch_lazy_pkg.sub"
    modules.extend([sub_name, "_ch_lazy_pkg"])
    pkg = tmp_path / "_ch_lazy_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("PKG_LOADED = True\n", encoding="utf-8")
    (pkg / "sub.py").write_text("SUB_VAL = 7\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    fired = []
    register_lazy_module(sub_name, lambda: fired.append(sys.modules[sub_name].SUB_VAL))
    importlib.import_module("_ch_lazy_pkg")
    assert fired == []
    importlib.import_module(sub_name)
    assert fired == [7]


def test_already_imported_module_fires_once_with_tracing_on_and_off(
    space, lazy_cleanup
):
    modules, _, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_already_mod"
    modules.append(mod_name)
    sys.modules[mod_name] = types.ModuleType(mod_name)
    observed = []

    def cb_traced():
        observed.append(("traced", is_tracing()))

    def cb_untraced():
        observed.append(("untraced", is_tracing()))

    assert not is_tracing()
    register_lazy_module(mod_name, cb_untraced)
    register_lazy_module(mod_name, cb_untraced)
    assert not is_tracing()

    with ResumedTracing():
        assert is_tracing()
        register_lazy_module(mod_name, cb_traced)
        register_lazy_module(mod_name, cb_traced)
        assert is_tracing()

    assert observed == [("untraced", False), ("traced", False)]
    assert mod_name not in _PENDING_REGISTRATIONS


def test_mid_initialization_module_defers_when_wrapped_and_fires_when_unwrapped(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, _, _, _ = lazy_cleanup
    wrapped_mod = "_ch_lazy_mid_init_wrapped"
    unwrapped_mod = "_ch_lazy_mid_init_unwrapped"
    modules.extend([wrapped_mod, unwrapped_mod])

    (tmp_path / f"{wrapped_mod}.py").write_text(
        "from crosshair.core import register_lazy_module\n"
        "EVENTS = []\n"
        f"register_lazy_module({wrapped_mod!r}, lambda: EVENTS.append(('fired', DONE)))\n"
        "EVENTS.append(('body_before_done',))\n"
        "DONE = True\n",
        encoding="utf-8",
    )
    (tmp_path / f"{unwrapped_mod}.py").write_text(
        "from crosshair.core import register_lazy_module\n"
        "EVENTS = []\n"
        "READY = 1\n"
        f"register_lazy_module({unwrapped_mod!r}, lambda: EVENTS.append(('fired', READY)))\n"
        "EVENTS.append(('body_after',))\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    register_lazy_module(wrapped_mod, lambda: None)
    mod_w = importlib.import_module(wrapped_mod)
    assert mod_w.EVENTS == [("body_before_done",), ("fired", True)]

    mod_u = importlib.import_module(unwrapped_mod)
    assert mod_u.EVENTS == [("fired", 1), ("body_after",)]
    assert unwrapped_mod not in _PENDING_REGISTRATIONS


def test_callback_registering_another_callback_for_same_module_drains(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, _, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_same_mod_re_reg"
    modules.append(mod_name)
    (tmp_path / f"{mod_name}.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    events = []

    def cb2():
        events.append("cb2")

    def cb1():
        events.append("cb1")
        register_lazy_module(mod_name, cb2)

    register_lazy_module(mod_name, cb1)
    importlib.import_module(mod_name)
    assert events == ["cb1", "cb2"]
    assert mod_name not in _PENDING_REGISTRATIONS


def test_failed_exec_module_does_not_fire_or_consume_pending(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, _, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_fail_mod"
    modules.append(mod_name)
    mod_file = tmp_path / f"{mod_name}.py"
    mod_file.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    fired = []
    register_lazy_module(mod_name, lambda: fired.append(True))
    with pytest.raises(RuntimeError, match="boom"):
        importlib.import_module(mod_name)
    assert fired == []
    assert mod_name in _PENDING_REGISTRATIONS
    assert mod_name not in sys.modules

    mod_file.write_text("OK = 1\n", encoding="utf-8")
    importlib.invalidate_caches()
    mod = importlib.import_module(mod_name)
    assert mod.OK == 1
    assert fired == [True]
    assert mod_name not in _PENDING_REGISTRATIONS


def test_raising_callback_runs_remaining_and_retries_on_next_import(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, _, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_cb_err_mod"
    modules.append(mod_name)
    (tmp_path / f"{mod_name}.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    ran = []

    def bad_cb():
        ran.append("bad")
        raise ValueError("callback failed")

    def good_cb():
        ran.append("good")

    register_lazy_module(mod_name, bad_cb)
    register_lazy_module(mod_name, good_cb)
    with pytest.raises(ValueError, match="callback failed"):
        importlib.import_module(mod_name)
    assert ran == ["bad", "good"]
    assert bad_cb not in _FIRED_CALLBACKS.get(mod_name, ())
    assert good_cb in _FIRED_CALLBACKS.get(mod_name, ())
    assert _PENDING_REGISTRATIONS[mod_name] == [bad_cb]
    assert mod_name not in sys.modules

    with pytest.raises(ValueError, match="callback failed"):
        importlib.import_module(mod_name)
    assert ran == ["bad", "good", "bad"]


def test_raising_callback_for_imported_module_runs_again_when_reregistered(
    lazy_cleanup,
):
    ran = []

    def bad_cb():
        ran.append("bad")
        raise ValueError("callback failed")

    for _ in range(2):
        with pytest.raises(ValueError, match="callback failed"):
            register_lazy_module("types", bad_cb)
    assert ran == ["bad", "bad"]
    assert bad_cb not in _FIRED_CALLBACKS.get("types", ())


def test_lookup_only_find_spec_keeps_original_loader(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, _, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_lookup_mod"
    modules.append(mod_name)
    (tmp_path / f"{mod_name}.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    fired = []
    register_lazy_module(mod_name, lambda: fired.append(True))

    spec = importlib.util.find_spec(mod_name)
    assert type(spec.loader) is importlib.machinery.SourceFileLoader
    copy.deepcopy(spec)
    detached = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detached)
    assert detached.X == 1
    assert fired == []
    assert mod_name in _PENDING_REGISTRATIONS

    importlib.import_module(mod_name)
    assert fired == [True]


def test_wrapped_class_loader_is_copyable():
    wrapper = _PostImportExecLoader(importlib.machinery.BuiltinImporter, "x")
    clone = copy.copy(wrapper)
    assert clone._loader is importlib.machinery.BuiltinImporter


def test_proxy_for_type_remakes_cleared_registrations_inside_patched():
    with standalone_statespace as space:
        with NoTracing():
            _SIMPLE_PROXIES.clear()
            x = proxy_for_type(int, "x")
            with ResumedTracing():
                assert space.is_possible(x == 0)
                assert space.is_possible(x != 0)
            assert _ACTIVE_PATCHES == _PATCH_REGISTRATIONS
            overrides = COMPOSITE_TRACER.patching_module.overrides
            assert all(overrides[k] is v for k, v in _PATCH_REGISTRATIONS.items())
    assert _ACTIVE_PATCHES == {}
    assert all(overrides[k] == k for k in _PATCH_REGISTRATIONS)


def test_load_lazy_registrations_propagates_callback_import_error(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, _, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_cb_import_err_mod"
    modules.append(mod_name)
    (tmp_path / f"{mod_name}.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    def broken_cb():
        raise ImportError("missing internal dependency")

    register_lazy_module(mod_name, broken_cb)
    with pytest.raises(ImportError, match="missing internal dependency"):
        load_lazy_registrations([mod_name])


@pytest.mark.skipif(
    sys.version_info >= (3, 15),
    reason="Python 3.15 removed legacy load_module() loader support from importlib",
)
def test_legacy_load_module_loader_supported_and_restored(lazy_cleanup):
    modules, _, _, finders = lazy_cleanup
    mod_name = "_ch_lazy_legacy_mod"
    modules.append(mod_name)

    class _LegacyLoader:
        def load_module(self, fullname):
            mod = types.ModuleType(fullname)
            mod.VALUE = 42
            mod.__loader__ = self
            sys.modules[fullname] = mod
            return mod

    class _LegacyFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname == mod_name:
                return importlib.machinery.ModuleSpec(fullname, _LegacyLoader())
            return None

    finder = _LegacyFinder()
    finders.append(finder)
    sys.meta_path.append(finder)
    fired = []
    register_lazy_module(mod_name, lambda: fired.append(sys.modules[mod_name].VALUE))
    mod = importlib.import_module(mod_name)
    assert fired == [42]
    assert not isinstance(mod.__loader__, _PostImportLegacyLoader)
    assert not isinstance(mod.__spec__.loader, _PostImportLegacyLoader)


def test_reload_after_firing_does_not_double_register(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, patches, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_reload_mod"
    modules.append(mod_name)
    (tmp_path / f"{mod_name}.py").write_text(
        "def f(x):\n    return x\n", encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    calls = []

    def on_import():
        calls.append(1)
        fn = sys.modules[mod_name].f
        patches.append(fn)
        register_patch(fn, lambda x: x)

    register_lazy_module(mod_name, on_import)
    mod = importlib.import_module(mod_name)
    assert calls == [1]
    importlib.reload(mod)
    assert calls == [1]


def test_multiple_callbacks_and_chained_watched_imports(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, _, _, _ = lazy_cleanup
    mod_a = "_ch_lazy_chain_a"
    mod_b = "_ch_lazy_chain_b"
    modules.extend([mod_a, mod_b])
    (tmp_path / f"{mod_a}.py").write_text("A = 1\n", encoding="utf-8")
    (tmp_path / f"{mod_b}.py").write_text("B = 2\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    order = []

    def cb_a1():
        order.append("a1")
        importlib.import_module(mod_b)

    def cb_a2():
        order.append("a2")

    def cb_b():
        order.append("b")

    register_lazy_module(mod_a, cb_a1)
    register_lazy_module(mod_a, cb_a1)
    register_lazy_module(mod_a, cb_a2)
    register_lazy_module(mod_b, cb_b)
    importlib.import_module(mod_a)
    assert order == ["a1", "b", "a2"]


def test_reset_and_remake_registrations_refires_once_per_make(monkeypatch):
    import pickle

    calls = []
    orig_make = core_and_libs._LibImplRegistrar.__call__

    def counting_call(self):
        if self.libimpl_name == "picklelib":
            calls.append(1)
        return orig_make(self)

    monkeypatch.setattr(core_and_libs._LibImplRegistrar, "__call__", counting_call)
    try:
        _reset_all_registrations()
        assert pickle.dumps not in _PATCH_REGISTRATIONS
        assert _PENDING_REGISTRATIONS == {}
        assert _FIRED_CALLBACKS == {}

        core_and_libs._make_registrations()
        assert calls == [1]
        assert pickle.dumps in _PATCH_REGISTRATIONS
        assert (
            sum(getattr(f, "_is_crosshair_lazy_finder", False) for f in sys.meta_path)
            == 1
        )
        assert sys.meta_path[0] is _FINDER

        core_and_libs._register_lazy_libimpl("pickle", "picklelib")
        assert calls == [1]

        core_and_libs._make_registrations()
        assert calls == [1, 1]
        assert pickle.dumps in _PATCH_REGISTRATIONS
        assert (
            sum(getattr(f, "_is_crosshair_lazy_finder", False) for f in sys.meta_path)
            == 1
        )
    finally:
        monkeypatch.undo()
        core_and_libs._make_registrations()


def test_icontract_and_deal_lazy_configuration(tmp_path):
    script = (
        "import sys, types\n"
        "from pathlib import Path\n"
        f"td = Path({str(tmp_path)!r})\n"
        "(td / 'icontract.py').write_text(\n"
        "    \"__version__ = '2.6.0'\\n\"\n"
        '    "class _Checkers:\\n"\n'
        "    \"    _assert_invariant = staticmethod(lambda *a, **kw: 'orig')\\n\"\n"
        "    \"    _assert_preconditions = staticmethod(lambda *a, **kw: 'orig')\\n\"\n"
        "    \"    _assert_postconditions = staticmethod(lambda *a, **kw: 'orig')\\n\"\n"
        '    "_checkers = _Checkers()\\n"\n'
        ")\n"
        "(td / 'deal.py').write_text(\n"
        "    \"__version__ = '4.24.0'\\n\"\n"
        '    "DISABLED = []\\n"\n'
        '    "def disable(**kw): DISABLED.append(kw)\\n"\n'
        ")\n"
        "sys.path.insert(0, str(td))\n"
        "sys.modules['icontract'] = None\n"
        "sys.modules['deal'] = None\n"
        "import crosshair.core_and_libs\n"
        "del sys.modules['icontract']\n"
        "del sys.modules['deal']\n"
        "import icontract, deal\n"
        "assert icontract._checkers._assert_preconditions() is None\n"
        "assert icontract._checkers._assert_postconditions() is None\n"
        "assert icontract._checkers._assert_invariant() is None\n"
        "assert deal.DISABLED == [{'warn': False}]\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout


def test_mid_analysis_lazy_import_activates_patch_type_and_cleans_up(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, patches, types_, _ = lazy_cleanup
    mod_name = "_ch_lazy_mid_analysis_mod"
    modules.append(mod_name)
    (tmp_path / f"{mod_name}.py").write_text(
        "class Widget:\n"
        "    def __init__(self, n):\n"
        "        self.n = n\n"
        "def double(x):\n"
        "    return x * 2\n"
        "def triple(x):\n"
        "    return x * 3\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    patched_double = lambda x: x * 10
    patched_triple = lambda x: x * 20

    class _ExtraModule(TracingModule):
        opcodes_wanted = frozenset()

    def on_import():
        mod = sys.modules[mod_name]
        patches.extend([mod.double, mod.triple])
        types_.append(mod.Widget)
        register_patch(mod.double, patched_double)
        register_patch(mod.triple, patched_triple)
        register_type(mod.Widget, lambda p: mod.Widget(p(int)))

    pre_overrides = dict(COMPOSITE_TRACER.patching_module.overrides)
    register_lazy_module(mod_name, on_import)
    with Patched():
        with COMPOSITE_TRACER:
            with PushedModule(_ExtraModule()):
                mod = importlib.import_module(mod_name)
                assert (
                    COMPOSITE_TRACER.patching_module.overrides[mod.double]
                    is patched_double
                )
                assert (
                    COMPOSITE_TRACER.patching_module.overrides[mod.triple]
                    is patched_triple
                )
                assert mod.Widget in _SIMPLE_PROXIES
    assert COMPOSITE_TRACER.patching_module.overrides.get(mod.double) is mod.double
    assert COMPOSITE_TRACER.patching_module.overrides.get(mod.triple) is mod.triple
    for orig, prev in pre_overrides.items():
        assert COMPOSITE_TRACER.patching_module.overrides.get(orig) is prev
    with Patched():
        assert COMPOSITE_TRACER.patching_module.overrides[mod.double] is patched_double
        assert COMPOSITE_TRACER.patching_module.overrides[mod.triple] is patched_triple


def test_nested_patched_unwinds_late_patches_at_outermost_exit(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, patches, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_nested_patched_mod"
    modules.append(mod_name)
    (tmp_path / f"{mod_name}.py").write_text(
        "def f1(x):\n    return x\ndef f2(x):\n    return x\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    p1 = lambda x: x + 1
    p2 = lambda x: x + 2

    def on_import():
        mod = sys.modules[mod_name]
        patches.extend([mod.f1, mod.f2])
        register_patch(mod.f1, p1)
        register_patch(mod.f2, p2)

    register_lazy_module(mod_name, on_import)
    with Patched():
        with Patched():
            mod = importlib.import_module(mod_name)
            assert COMPOSITE_TRACER.patching_module.overrides[mod.f1] is p1
            assert COMPOSITE_TRACER.patching_module.overrides[mod.f2] is p2
        assert COMPOSITE_TRACER.patching_module.overrides[mod.f1] is p1
        assert COMPOSITE_TRACER.patching_module.overrides[mod.f2] is p2
    assert COMPOSITE_TRACER.patching_module.overrides.get(mod.f1) is mod.f1
    assert COMPOSITE_TRACER.patching_module.overrides.get(mod.f2) is mod.f2
    assert _ACTIVE_PATCHES == {}
    assert crosshair_core._PATCHED_DEPTH == 0


def test_analyze_function_importing_watched_module_finds_counterexample(
    tmp_path, monkeypatch, lazy_cleanup
):
    modules, patches, _, _ = lazy_cleanup
    mod_name = "_ch_lazy_analyze_mod"
    modules.append(mod_name)
    (tmp_path / f"{mod_name}.py").write_text(
        "def secret(x):\n    return 0\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    def on_import():
        mod = sys.modules[mod_name]
        patches.append(mod.secret)
        register_patch(mod.secret, lambda x: x + 1)

    def f(x: int) -> int:
        """
        post: _ != 42
        """
        mod = importlib.import_module(mod_name)
        return mod.secret(x)

    register_lazy_module(mod_name, on_import)
    assert mod_name not in sys.modules
    check_states(f, POST_FAIL)
    assert mod_name in sys.modules
    assert len(patches) == 1
