import importlib
import importlib.machinery
import shutil
import sys

import pytest

import _crosshair_tracers
from crosshair.pure_importer import prefer_pure_python_imports


def test_prefer_pure_python_imports(tmp_path, monkeypatch):
    # The extension file is not a valid "dualmod" module, so it fails to import.
    ext_suffix = importlib.machinery.EXTENSION_SUFFIXES[0]
    shutil.copy(_crosshair_tracers.__file__, tmp_path / f"dualmod{ext_suffix}")
    (tmp_path / "dualmod.py").write_text("IS_PURE = True\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        with pytest.raises(ImportError):
            importlib.import_module("dualmod")
        with prefer_pure_python_imports():
            assert importlib.import_module("dualmod").IS_PURE
    finally:
        sys.modules.pop("dualmod", None)
