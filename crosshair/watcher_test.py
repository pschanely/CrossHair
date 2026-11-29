import os
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

from crosshair.main import command_line_parser
from crosshair.options import option_set_from_dict
from crosshair.statespace import AnalysisMessage, MessageType
from crosshair.test_util import simplefs
from crosshair.watcher import Watcher

# TODO: DRY a bit with main_test.py


@pytest.fixture(autouse=True)
def rewind_modules():
    defined_modules = list(sys.modules.keys())
    yield None
    for name, module in list(sys.modules.items()):
        # Some standard library modules aren't happy with getting reloaded.
        if name.startswith("multiprocessing"):
            continue
        if name not in defined_modules:
            del sys.modules[name]


BUGGY_FOO = {
    "foo.py": """
def foofn(x: int) -> int:
  ''' post: _ == x '''
  print("this print does not confuse the watcher")
  return x + 1
"""
}

CORRECT_FOO = {
    "foo.py": """
def foofn(x: int) -> int:
  ''' post: _ == 1 + x '''
  return x + 1
"""
}

BAD_SYNTAX_FOO = {
    "foo.py": """
def foofn(x: int) -> int:
  ''' post: _ == x '''
  return $ x + 1
"""
}

CHATTY_FOO = {
    "foo.py": """
from subprocess import Popen
def foofn(x: int) -> int:
  ''' post: _ == x '''
  Popen(['echo', 'hello']).communicate()
  return x
"""
}

EMPTY_BAR = {
    "bar.py": """
# Nothing here
"""
}


def test_added_file(tmp_path: Path):
    simplefs(tmp_path, CORRECT_FOO)
    watcher = Watcher([tmp_path])
    assert watcher.check_changed()
    assert not watcher.check_changed()
    simplefs(tmp_path, EMPTY_BAR)
    assert watcher.check_changed()


def test_added_file_to_empty_dir(tmp_path: Path):
    watcher = Watcher([tmp_path])
    assert list(watcher.run_iteration()) == [(Counter(), [])]
    simplefs(tmp_path, BUGGY_FOO)  # Add new file.
    watcher._next_file_check = time.time() - 1
    # Detect file (yields empty result to wake up the loop)
    assert list(watcher.run_iteration()) == [(Counter(), [])]
    # Find bug in new file after restart.
    results = list(watcher.run_iteration())
    assert len(results) == 1
    assert [m.state for m in results[0][1]] == [MessageType.POST_FAIL]


def test_modified_file(tmp_path: Path):
    simplefs(tmp_path, CORRECT_FOO)
    watcher = Watcher([tmp_path])
    assert watcher.check_changed()
    assert not watcher.check_changed()
    time.sleep(0.01)  # Ensure mtime is actually different!
    simplefs(tmp_path, BUGGY_FOO)
    assert watcher.check_changed()
    assert not watcher.check_changed()


def test_removed_file(tmp_path: Path):
    simplefs(tmp_path, CORRECT_FOO)
    simplefs(tmp_path, EMPTY_BAR)
    watcher = Watcher([tmp_path])
    assert watcher.check_changed()
    assert not watcher.check_changed()
    (tmp_path / "bar.py").unlink()
    assert watcher.check_changed()


def test_removed_file_given_as_argument(tmp_path: Path):
    simplefs(tmp_path, CORRECT_FOO)
    watcher = Watcher([tmp_path / "foo.py"])
    assert watcher.check_changed()
    (tmp_path / "foo.py").unlink()
    assert watcher.check_changed()


@pytest.mark.parametrize(
    "unblock,expected_state",
    [
        ("--unblock=subprocess.Popen:echo", MessageType.CONFIRMED),
        ("--unblock=subprocess.Popen:xyz", MessageType.EXEC_ERR),
    ],
)
def test_auditwall_unblock(unblock: str, expected_state: MessageType, tmp_path: Path):
    parsed_args, _ = command_line_parser().parse_known_args(
        ["watch", unblock, "-v", "dummy"]
    )
    optionset = option_set_from_dict(parsed_args.__dict__)
    simplefs(tmp_path, CHATTY_FOO)
    watcher = Watcher([tmp_path], optionset)

    watcher._next_file_check = time.time() - 1
    # Detect file (yields empty result to wake up the loop)
    assert list(watcher.run_iteration()) == [(Counter(), [])]
    # real results in new file after restart:
    results = list(watcher.run_iteration())
    assert len(results) == 1
    assert [m.state for m in results[0][1]] == [expected_state]


class LateResultPool:
    """Each worker finishes just after a get_result() call times out."""

    def __init__(self):
        self.running = []
        self.results = []

    def submit(self, item):
        self.running.append((item[0], Counter(), []))

    def garden_workers(self):
        pass

    def is_working(self):
        return bool(self.running)

    def has_result(self):
        return bool(self.results)

    def get_result(self, timeout):
        if self.results:
            return self.results.pop()
        self.results.extend(self.running)
        self.running.clear()
        return None

    def terminate(self):
        pass


class LateResultWatcher(Watcher):
    def startpool(self):
        return LateResultPool()


def test_result_from_finished_worker_is_not_dropped(tmp_path: Path):
    simplefs(tmp_path, CORRECT_FOO)
    watcher = LateResultWatcher([tmp_path])
    assert watcher.check_changed()
    watcher._next_file_check = time.time() + 1_000
    assert list(watcher.run_iteration()) == [(Counter(), [])]


class SaveDuringAnalysisPool(LateResultPool):
    """A file is rewritten after each worker starts."""

    def __init__(self, changed_file):
        super().__init__()
        self.changed_file = changed_file

    def submit(self, item):
        message = AnalysisMessage(
            MessageType.POST_FAIL, "stale", str(item[0]), 3, 0, ""
        )
        self.running.append((item[0], Counter(), [message]))
        self.changed_file.write_text("x = 1\n")
        later = self.changed_file.stat().st_mtime + 10
        os.utime(self.changed_file, (later, later))


@pytest.mark.parametrize("changed_file", ["foo.py", "bar.py"])
def test_result_after_change_during_analysis_is_dropped(tmp_path: Path, changed_file):
    simplefs(tmp_path, {**CORRECT_FOO, "bar.py": ""})

    class SaveDuringAnalysisWatcher(Watcher):
        def startpool(self):
            return SaveDuringAnalysisPool(tmp_path / changed_file)

    watcher = SaveDuringAnalysisWatcher([tmp_path])
    assert watcher.check_changed()
    watcher._next_file_check = time.time() + 1_000
    for _, messages in watcher.run_iteration():
        assert not any(m.message == "stale" for m in messages)
