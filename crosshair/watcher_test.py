import os
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from crosshair.main import command_line_parser
from crosshair.options import AnalysisOptionSet, option_set_from_dict
from crosshair.statespace import AnalysisMessage, MessageType
from crosshair.test_util import simplefs
from crosshair.watcher import (
    FileState,
    SettleReason,
    Watcher,
    WorkItem,
    WorkResult,
    pool_worker_process_item,
)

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
    assert list(watcher.run_iteration()) == [(Counter(), None)]
    simplefs(tmp_path, BUGGY_FOO)  # Add new file.
    # Detect file and start analyzing it:
    assert list(watcher.run_iteration()) == [(Counter(), None)]
    # Find bug in new file.
    results = list(watcher.run_iteration())
    assert len(results) == 1
    assert [m.state for m in results[0][1] or []] == [MessageType.POST_FAIL]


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

    # Detect file and start analyzing it:
    assert list(watcher.run_iteration()) == [(Counter(), None)]
    # Real results in new file:
    results = list(watcher.run_iteration())
    assert len(results) == 1
    assert [m.state for m in results[0][1] or []] == [expected_state]


def make_message(path, text="msg", state=MessageType.POST_FAIL):
    return AnalysisMessage(state, text, str(path), 3, 0, "")


class LateResultPool:
    """Each worker finishes just after a get_result() call times out."""

    def __init__(self):
        self.running = []
        self.results = []

    def result_for(self, item):
        return WorkResult(item.path, item.generation, Counter(), [], frozenset())

    def submit(self, item, urgent=False):
        self.running.append(self.result_for(item))

    def cancel(self, paths):
        self.running = [r for r in self.running if r.path not in paths]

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


def test_result_from_finished_worker_is_not_dropped(tmp_path: Path):
    simplefs(tmp_path, CORRECT_FOO)

    class MessagePool(LateResultPool):
        def result_for(self, item):
            result = super().result_for(item)
            result.messages.append(make_message(item.path))
            return result

    class MessageWatcher(Watcher):
        def startpool(self):
            return MessagePool()

    watcher = MessageWatcher([tmp_path])
    assert watcher.check_changed()
    watcher._next_file_check = time.time() + 1_000
    events = list(watcher.run_iteration())
    assert [[m.message for m in msgs or []] for _, msgs in events] == [["msg"]]


class SaveDuringAnalysisPool(LateResultPool):
    """A file is rewritten after the first worker starts."""

    def __init__(self, changed_file):
        super().__init__()
        self.changed_file = changed_file
        self.submitted_paths = set()

    def result_for(self, item):
        result = super().result_for(item)
        if self.submitted_paths:
            result.messages.append(make_message(item.path, "fresh"))
        else:
            result.messages.append(make_message(item.path, "stale"))
            self.changed_file.write_text("x = 1\n")
            later = self.changed_file.stat().st_mtime + 10
            os.utime(self.changed_file, (later, later))
        self.submitted_paths.add(item.path)
        return result


@pytest.mark.parametrize("changed_file", ["foo.py", "bar.py"])
def test_result_after_change_during_analysis_is_dropped(tmp_path: Path, changed_file):
    simplefs(tmp_path, {**CORRECT_FOO, "bar.py": ""})

    class SaveDuringAnalysisWatcher(Watcher):
        def startpool(self):
            return SaveDuringAnalysisPool(tmp_path / changed_file)

    watcher = SaveDuringAnalysisWatcher([tmp_path])
    assert watcher.check_changed()
    watcher._next_file_check = time.time() + 1_000
    seen: set = set()
    for _, messages in watcher.run_iteration():
        seen.update(m.message for m in messages or [])
    assert "stale" not in seen
    assert "fresh" in seen


class RecordingPool(LateResultPool):
    def __init__(self):
        super().__init__()
        self.cancelled = []

    def cancel(self, paths):
        self.cancelled.append(set(paths))
        super().cancel(paths)


class RecordingWatcher(Watcher):
    def startpool(self):
        return RecordingPool()


def resolved(tmp_path, *names):
    return {(tmp_path / n).resolve() for n in names}


def test_invalidate_only_dependents(tmp_path: Path):
    simplefs(tmp_path, {"a.py": "", "b.py": "", "c.py": ""})
    watcher = RecordingWatcher([tmp_path])
    watcher.check_changed()
    files = watcher._files
    files[tmp_path / "a.py"].deps = frozenset(resolved(tmp_path, "a.py", "b.py"))
    files[tmp_path / "b.py"].deps = frozenset(resolved(tmp_path, "b.py"))
    files[tmp_path / "c.py"].deps = frozenset(resolved(tmp_path, "c.py"))
    generations = {p: s.generation for p, s in files.items()}
    watcher.invalidate(resolved(tmp_path, "b.py"))
    bumped = {p.name for p, s in files.items() if s.generation != generations[p]}
    assert bumped == {"a.py", "b.py"}


def test_invalidate_unknown_deps(tmp_path: Path):
    simplefs(tmp_path, {"a.py": "", "b.py": ""})
    watcher = RecordingWatcher([tmp_path])
    watcher.check_changed()
    files = watcher._files
    files[tmp_path / "b.py"].deps = frozenset(resolved(tmp_path, "b.py"))
    assert files[tmp_path / "a.py"].deps is None
    generations = {p: s.generation for p, s in files.items()}
    watcher.invalidate(resolved(tmp_path, "unrelated.py"))
    bumped = {p.name for p, s in files.items() if s.generation != generations[p]}
    assert bumped == {"a.py"}


def test_invalidate_cancels_running_work(tmp_path: Path):
    simplefs(tmp_path, {"a.py": ""})
    watcher = RecordingWatcher([tmp_path])
    watcher.check_changed()
    watcher.submit(tmp_path / "a.py")
    watcher.invalidate(resolved(tmp_path, "a.py"))
    pool = watcher._pool
    assert isinstance(pool, RecordingPool)
    assert pool.cancelled == [{tmp_path / "a.py"}]
    assert watcher._files[tmp_path / "a.py"].running  # (resubmitted)


def test_file_settles_after_quiet_analyses():
    state = FileState(mtime=0.0, budget=5)
    message = make_message("a.py")
    assert state.merge(
        WorkResult(Path("a.py"), 0, Counter(), [message], None), sys.maxsize
    )
    for _ in range(3):
        assert not state.settled
        assert not state.merge(
            WorkResult(Path("a.py"), 0, Counter(), [message], None), sys.maxsize
        )
    assert state.settle_reason == SettleReason.QUIET
    assert state.budget == 5 * 2**4


def test_file_settling_resets_on_upgraded_message():
    state = FileState(mtime=0.0, budget=5)
    state.quiet_analyses = 2
    confirmed = make_message("a.py", state=MessageType.CONFIRMED)
    assert state.merge(
        WorkResult(Path("a.py"), 0, Counter(), [confirmed], None), sys.maxsize
    )
    assert state.quiet_analyses == 0


def test_watcher_goes_idle_once_settled(tmp_path: Path):
    simplefs(tmp_path, CORRECT_FOO)
    watcher = RecordingWatcher([tmp_path])
    watcher.check_changed()
    watcher._next_file_check = time.time() + 1_000
    for _ in range(3):
        assert not watcher.is_settled
        list(watcher.run_iteration())
    assert watcher.is_settled
    time.sleep(0.01)
    simplefs(tmp_path, BUGGY_FOO)
    watcher._next_file_check = 0.0
    list(watcher.run_iteration())  # (idle; detects the change)
    assert not watcher.is_settled


MIXED_FOO = {
    "foo.py": """
def confirmed(x: int) -> int:
  ''' post: _ == x '''
  return x

def refuted(x: int) -> int:
  ''' post: _ != 42 '''
  return x

def unsatisfiable(x: int) -> int:
  '''
  pre: x != x
  post: _ == x
  '''
  return x

def unbounded(n: int) -> int:
  ''' post: _ >= 0 '''
  total = 0
  while n > 0:
    n -= 1
    total += 1
  return total
"""
}


def test_worker_skips_concluded_conditions(tmp_path: Path):
    simplefs(tmp_path, MIXED_FOO)
    options = AnalysisOptionSet(max_uninteresting_iterations=5)
    item = WorkItem(tmp_path / "foo.py", 0, options, float("inf"))
    result = pool_worker_process_item(item)
    assert sorted(target.name for target, _ in result.concluded) == [
        "foo.confirmed",
        "foo.refuted",
    ]
    assert result.num_open == 2
    assert {m.state for m in result.messages} == {
        MessageType.CONFIRMED,
        MessageType.POST_FAIL,
        MessageType.PRE_UNSAT,
        MessageType.CANNOT_CONFIRM,
    }
    rerun = pool_worker_process_item(replace(item, skip=result.concluded))
    assert rerun.concluded == frozenset()
    assert rerun.num_open == 2
    assert {m.state for m in rerun.messages} == {
        MessageType.PRE_UNSAT,
        MessageType.CANNOT_CONFIRM,
    }


def test_file_without_open_conditions_settles():
    state = FileState(mtime=0.0, budget=5)
    message = make_message("a.py", state=MessageType.CONFIRMED)
    result = WorkResult(Path("a.py"), 0, Counter(), [message], frozenset())
    state.merge(replace(result, num_open=1), sys.maxsize)
    assert not state.settled
    state.merge(replace(result, num_open=0), sys.maxsize)
    assert state.settle_reason == SettleReason.NO_OPEN_CONDITIONS
    state.reset(5)
    assert not state.settled


def test_file_settles_at_budget_cap():
    state = FileState(mtime=0.0, budget=5)
    for budget, message_text in [(5, "a"), (10, "b"), (12, "c")]:
        assert not state.settled
        assert state.budget == budget
        message = make_message("a.py", text=message_text)
        message = replace(message, line=len(message_text) + budget)
        result = WorkResult(Path("a.py"), 0, Counter(), [message], None, num_open=1)
        assert state.merge(result, 12)
    assert state.settle_reason == SettleReason.BUDGET_CAP


@pytest.mark.parametrize(
    "user_budget,initial,cap",
    [(None, 5, sys.maxsize), (12, 5, 12), (3, 3, 3), (0, 5, sys.maxsize)],
)
def test_user_budget_caps_watch_budget(user_budget, initial, cap):
    options = AnalysisOptionSet(max_uninteresting_iterations=user_budget)
    watcher = Watcher([], options)
    assert watcher.initial_budget() == initial
    assert watcher.budget_cap() == cap


@pytest.mark.parametrize("command", [["watch", "foo.py"], ["server"]])
def test_max_uninteresting_iterations_option(command):
    args = command_line_parser().parse_args(
        command + ["--max_uninteresting_iterations=12"]
    )
    options = option_set_from_dict(args.__dict__)
    assert Watcher([], options).budget_cap() == 12


def test_file_status():
    state = FileState(mtime=0.0, budget=5)
    confirmed = make_message("a.py", state=MessageType.CONFIRMED)
    failed = replace(make_message("a.py"), line=2)
    result = WorkResult(
        Path("a.py"),
        0,
        Counter(num_paths=7),
        [confirmed, failed],
        frozenset(),
        frozenset({("target", 0)}),  # type: ignore
        num_open=1,
    )
    state.merge(result, sys.maxsize)
    state.merge(replace(result, stats=Counter(num_paths=3)), sys.maxsize)
    status = state.status(Path("a.py"))
    assert status.settle_reason is None
    assert status.budget == 20
    assert status.num_analyses == 2
    assert status.num_paths == 10
    assert status.num_open == 1
    assert status.num_concluded == 1
    assert status.message_counts == {MessageType.CONFIRMED: 1, MessageType.POST_FAIL: 1}
    state.reset(5)
    assert state.status(Path("a.py")).num_paths == 0
