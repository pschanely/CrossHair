import base64
import binascii
import enum
import multiprocessing
import os
import pickle
import queue
import subprocess
import sys
import threading
import time
import traceback
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from typing import (
    Any,
    Counter,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Optional,
    Set,
    Tuple,
    Union,
)

from crosshair.auditwall import engage_auditwall, opened_auditwall
from crosshair.core import CheckTarget, MessageCollector
from crosshair.core_and_libs import (
    AnalysisMessage,
    MessageType,
    analyze_module,
)
from crosshair.fnutil import NotFound, walk_paths
from crosshair.options import DEFAULT_OPTIONS, AnalysisOptionSet
from crosshair.util import (
    CrossHairInternal,
    ErrorDuringImport,
    debug,
    load_file,
    set_debug,
)

# Use "spawn" in stead of fork() because we've already imported the code we're watching:
multiproc_spawn = multiprocessing.get_context("spawn")


def mtime(path: Path) -> Optional[float]:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


# A checkable's target, and its position among the checkables sharing that target.
ConditionKey = Tuple[CheckTarget, int]


@dataclass
class WorkItem:
    path: Path
    generation: int
    options: AnalysisOptionSet
    deadline: float
    skip: FrozenSet[ConditionKey] = frozenset()


@dataclass
class WorkResult:
    path: Path
    generation: int
    stats: Counter[str]
    messages: List[AnalysisMessage]
    # Resolved paths of every module loaded during analysis; None when unknown.
    deps: Optional[FrozenSet[Path]]
    # Analyzed conditions that were confirmed or refuted.
    concluded: FrozenSet[ConditionKey] = frozenset()
    # Number of analyzed conditions that remain unknown; None when unknown.
    num_open: Optional[int] = None


# (stats, the full current message list or None if messages are unchanged)
WatchEvent = Tuple[Counter[str], Optional[List[AnalysisMessage]]]


def serialize(obj: object) -> str:
    return str(base64.b64encode(zlib.compress(pickle.dumps(obj))), "ascii")


def deserialize(data: Union[bytes, str]) -> Any:
    try:
        return pickle.loads(zlib.decompress(base64.b64decode(data)))
    except binascii.Error:
        debug(f"Unable to deserialize this data: {data!r}")
        raise


def import_error_msg(err: ErrorDuringImport) -> AnalysisMessage:
    cause = err.__cause__ if err.__cause__ else err
    tb = cause.__traceback__
    if tb:
        filename, line = tb.tb_frame.f_code.co_filename, tb.tb_lineno
        tbstr = "".join(traceback.format_tb(tb))
    else:
        filename, line = "<unknown>", 0
        tbstr = ""
    return AnalysisMessage(MessageType.IMPORT_ERR, str(cause), filename, line, 0, tbstr)


def loaded_module_files() -> FrozenSet[Path]:
    files = set()
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            files.add(Path(filename).resolve())
    return frozenset(files)


_INCONCLUSIVE_MESSAGE_TYPES = (MessageType.CANNOT_CONFIRM, MessageType.PRE_UNSAT)


def pool_worker_process_item(item: WorkItem) -> WorkResult:
    stats: Counter[str] = Counter()
    item.options.stats = stats
    try:
        module = load_file(str(item.path))
    except NotFound as e:
        debug(f'Not analyzing "{item.path}" because sub-module import failed: {e}')
        return WorkResult(item.path, item.generation, stats, [], None)
    except ErrorDuringImport as e:
        debug(f'Not analyzing "{item.path}" because import failed: {e}')
        messages = [import_error_msg(e)]
        return WorkResult(item.path, item.generation, stats, messages, None)
    collector = MessageCollector()
    concluded = set()
    num_open = 0
    target_counts: Counter[CheckTarget] = Counter()
    for checkable in analyze_module(module, item.options):
        target = checkable.target()
        key = (target, target_counts[target])
        target_counts[target] += 1
        if key in item.skip:
            continue
        messages = list(checkable.analyze())
        collector.extend(messages)
        if any(m.state in _INCONCLUSIVE_MESSAGE_TYPES for m in messages):
            num_open += 1
        elif messages:
            concluded.add(key)
    return WorkResult(
        item.path,
        item.generation,
        stats,
        collector.get(),
        loaded_module_files(),
        frozenset(concluded),
        num_open,
    )


class PoolWorkerShell(threading.Thread):
    def __init__(self, input_item: WorkItem, results: "queue.Queue[WorkResult]"):
        self.input_item = input_item
        self.results = results
        self.proc: Optional[subprocess.Popen] = None
        super().__init__()

    def run(self) -> None:
        item = self.input_item
        encoded_input = serialize(item)
        worker_args = [
            sys.executable,
            "-c",
            f"import crosshair.watcher; crosshair.watcher.pool_worker_main()",
            encoded_input,
        ]
        self.proc = subprocess.Popen(
            worker_args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        stdout, _stderr = self.proc.communicate(b"")
        if stdout:
            last_line = stdout.splitlines()[-1]  # (in case of spurious print()s)
            self.results.put(deserialize(last_line))
        else:
            # Killed or crashed; report an empty result so the file isn't stuck.
            self.results.put(
                WorkResult(item.path, item.generation, Counter(), [], None)
            )


def pool_worker_main() -> None:
    item: WorkItem = deserialize(sys.argv[-1])
    try:
        if hasattr(os, "nice"):  # analysis should run at a low priority
            # Note that the following "type: ignore" is ONLY required for mypy on
            # Windows, where the nice function does not exist:
            os.nice(10)  # type: ignore
        set_debug(False)
        engage_auditwall(DEFAULT_OPTIONS.overlay(item.options).unblock)
        print(serialize(pool_worker_process_item(item)))
    except BaseException as e:
        raise CrossHairInternal(
            "Worker failed while analyzing " + str(item.path)
        ) from e


class Pool:
    _workers: List[PoolWorkerShell]
    _work: List[WorkItem]
    _results: "Queue[WorkResult]"
    _max_processes: int

    def __init__(self, max_processes: int) -> None:
        self._workers = []
        self._work = []
        self._results = Queue()
        self._max_processes = max_processes

    def _spawn_workers(self):
        work_list = self._work
        workers = self._workers
        while work_list and len(self._workers) < self._max_processes:
            work_item = work_list.pop(0)
            # NOTE: We are martialling data manually.
            # Earlier versions used multiprocessing and Queues, but
            # multiprocessing.Process is incompatible with pygls on windows
            # (something with the async blocking on stdin, which must remain open
            # in the child).

            thread = PoolWorkerShell(work_item, self._results)
            workers.append(thread)
            thread.start()

    def _stop_workers(self, workers: List[PoolWorkerShell]) -> None:
        procs = [
            (w, proc) for w in workers if w.is_alive() and (proc := w.proc) is not None
        ]
        for _, proc in procs:
            proc.terminate()
        if procs:
            time.sleep(0.5)
        for worker, proc in procs:
            if worker.is_alive():
                proc.kill()
                worker.join()

    def _prune_workers(self, curtime: float) -> None:
        expired = [w for w in self._workers if curtime > w.input_item.deadline]
        if expired:
            debug("Killing workers over deadline", expired)
            self._stop_workers(expired)
        self._workers = [w for w in self._workers if w.is_alive()]

    def terminate(self) -> None:
        self._prune_workers(float("+inf"))
        self._work = []

    def cancel(self, paths: Set[Path]) -> None:
        self._work = [item for item in self._work if item.path not in paths]
        self._stop_workers([w for w in self._workers if w.input_item.path in paths])
        self._workers = [w for w in self._workers if w.is_alive()]

    def garden_workers(self) -> None:
        self._prune_workers(time.time())
        self._spawn_workers()

    def is_working(self) -> bool:
        return bool(self._workers or self._work)

    def submit(self, item: WorkItem, urgent: bool = False) -> None:
        if urgent:
            self._work.insert(0, item)
        else:
            self._work.append(item)

    def has_result(self) -> bool:
        return not self._results.empty()

    def get_result(self, timeout: float) -> Optional[WorkResult]:
        try:
            return self._results.get(timeout=timeout)
        except queue.Empty:
            return None


DEFAULT_WATCH_MAX_UNINTERESTING_ITERATIONS = 125


def analysis_budget(max_iterations: int, analysis_index: int) -> Optional[int]:
    """
    Get the max_uninteresting_iterations for one of a file's successive analyses.

    The analyses use max_iterations to the 1/3, the 2/3, and then the full
    max_iterations; None means that no analysis remains.
    A max_iterations of zero means unbounded: budgets grow by 5x forever.

    >>> [analysis_budget(125, i) for i in range(4)]
    [5, 25, 125, None]
    >>> [analysis_budget(2, i) for i in range(3)]
    [1, 2, None]
    >>> [analysis_budget(0, i) for i in range(4)]
    [5, 25, 125, 625]
    """
    if max_iterations == 0:
        return 5 ** (analysis_index + 1)
    budgets = sorted(
        {max(1, round(max_iterations ** (i / 3))) for i in (1, 2)} | {max_iterations}
    )
    return budgets[analysis_index] if analysis_index < len(budgets) else None


class SettleReason(enum.Enum):
    NO_OPEN_CONDITIONS = "no_open_conditions"
    BUDGET_CAP = "budget_cap"


@dataclass(frozen=True)
class FileStatus:
    """Analysis progress for one file since it, or a file it imports, last changed."""

    path: Path
    running: bool
    settle_reason: Optional[SettleReason]
    budget: Optional[int]
    num_analyses: int
    num_paths: int
    num_open: Optional[int]
    num_concluded: int
    message_counts: Dict[MessageType, int]


@dataclass
class FileState:
    mtime: float
    max_iterations: int
    generation: int = 0
    deps: Optional[FrozenSet[Path]] = None
    running: bool = False
    num_analyses: int = 0
    num_paths: int = 0
    num_open: Optional[int] = None
    concluded: Set[ConditionKey] = field(default_factory=set)
    messages: Dict[Tuple[str, int], AnalysisMessage] = field(default_factory=dict)

    @property
    def budget(self) -> Optional[int]:
        """The max_uninteresting_iterations for the current or next analysis."""
        return analysis_budget(self.max_iterations, self.num_analyses)

    @property
    def settle_reason(self) -> Optional[SettleReason]:
        if self.num_open == 0:
            return SettleReason.NO_OPEN_CONDITIONS
        if self.budget is None:
            return SettleReason.BUDGET_CAP
        return None

    @property
    def settled(self) -> bool:
        return self.settle_reason is not None

    def status(self, path: Path) -> FileStatus:
        return FileStatus(
            path=path,
            running=self.running,
            settle_reason=self.settle_reason,
            budget=self.budget,
            num_analyses=self.num_analyses,
            num_paths=self.num_paths,
            num_open=self.num_open,
            num_concluded=len(self.concluded),
            message_counts=dict(Counter(m.state for m in self.messages.values())),
        )

    def depends_on_any(self, resolved_paths: Set[Path]) -> bool:
        return self.deps is None or not self.deps.isdisjoint(resolved_paths)

    def reset(self) -> None:
        self.generation += 1
        self.running = False
        self.num_analyses = 0
        self.num_paths = 0
        self.num_open = None
        self.concluded.clear()
        self.messages.clear()

    def merge(self, result: WorkResult) -> bool:
        """Record a finished analysis and return whether it reported anything new."""
        self.running = False
        self.num_analyses += 1
        self.num_paths += result.stats["num_paths"]
        self.deps = result.deps
        self.num_open = result.num_open
        self.concluded |= result.concluded
        any_new = False
        for message in result.messages:
            key = (message.filename, message.line)
            prior = self.messages.get(key)
            if prior is None or prior.state < message.state:
                self.messages[key] = message
                any_new = True
        return any_new


class Watcher:
    _paths: Set[Path]
    _pool: Pool
    _files: Dict[Path, FileState]
    _options: AnalysisOptionSet
    _next_file_check: float = 0.0
    _stop_flag: bool = False

    def __init__(
        self, files: Iterable[Path], options: AnalysisOptionSet = AnalysisOptionSet()
    ):
        self._paths = set(files)
        self._pool = self.startpool()
        self._files = {}
        self._options = options

    @property
    def num_files(self) -> int:
        return len(self._files)

    @property
    def is_settled(self) -> bool:
        """Whether no further analysis will happen until something changes."""
        return all(s.settled and not s.running for s in self._files.values())

    def file_statuses(self) -> List[FileStatus]:
        return [state.status(path) for path, state in self._files.items()]

    def current_messages(self) -> List[AnalysisMessage]:
        return [m for s in self._files.values() for m in s.messages.values()]

    def shutdown(self):
        self._stop_flag = True

    def update_paths(self, paths: Iterable[Path]):
        self._paths = set(paths)

    def startpool(self) -> Pool:
        return Pool(multiprocessing.cpu_count() - 1)

    def max_iterations(self) -> int:
        """The max_uninteresting_iterations of each file's final analysis (0: none)."""
        max_iterations = self._options.max_uninteresting_iterations
        if max_iterations is None:
            return DEFAULT_WATCH_MAX_UNINTERESTING_ITERATIONS
        return max_iterations

    def submit(self, path: Path, urgent: bool = False) -> None:
        state = self._files[path]
        budget = state.budget
        assert budget is not None
        options = self._options.overlay(
            AnalysisOptionSet(max_uninteresting_iterations=budget)
        )
        worker_timeout = max(10.0, budget * 1_000.0)  # TODO: times 1000? is that right?
        state.running = True
        deadline = time.time() + worker_timeout
        skip = frozenset(state.concluded)
        self._pool.submit(
            WorkItem(path, state.generation, options, deadline, skip), urgent=urgent
        )

    def run_iteration(self) -> Iterator[WatchEvent]:
        """
        Analyze each unsettled file once more, yielding as results arrive.

        Files invalidated by changes during the iteration are re-analyzed within it.
        """
        pool = self._pool
        idle_unsettled = [
            p for p, s in self._files.items() if not (s.settled or s.running)
        ]
        idle_unsettled.sort(key=lambda p: -self._files[p].mtime)
        debug("Starting iteration over", idle_unsettled)
        for path in idle_unsettled:
            self.submit(path)
        pool.garden_workers()
        if not pool.is_working():
            time.sleep(1.5)
            self._next_file_check = 0.0
            changed = self.handle_periodic()
            yield (Counter(), self.current_messages() if changed else None)
            return
        while pool.is_working() or pool.has_result():
            result = pool.get_result(timeout=1.0)
            if result is not None:
                # Ensure the result isn't for a file that changed since it started:
                self._next_file_check = 0.0
            changed = self.handle_periodic()
            if self._stop_flag:
                return
            if result is not None:
                state = self._files.get(result.path)
                if state is not None and state.generation == result.generation:
                    changed |= state.merge(result)
                yield (result.stats, self.current_messages() if changed else None)
            elif changed:
                yield (Counter(), self.current_messages())
            pool.garden_workers()
        debug("Worker pool tasks complete")

    def handle_periodic(self) -> bool:
        """Respond to file changes and return whether any messages were discarded."""
        if self._stop_flag:
            debug("Aborting iteration on shutdown request")
            self._pool.terminate()
            return False
        if time.time() < self._next_file_check:
            return False
        self._next_file_check = time.time() + 1.0
        changed_files = self.check_changed()
        if not changed_files:
            return False
        return self.invalidate({p.resolve() for p in changed_files})

    def invalidate(self, resolved_paths: Set[Path]) -> bool:
        """
        Restart analysis of files that depend on any of the given paths.

        Return whether any messages were discarded.
        """
        invalidated = {
            path
            for path, state in self._files.items()
            if path.resolve() in resolved_paths or state.depends_on_any(resolved_paths)
        }
        if not invalidated:
            return False
        debug("Invalidating", invalidated)
        self._pool.cancel({p for p in invalidated if self._files[p].running})
        discarded_messages = False
        for path in invalidated:
            state = self._files[path]
            discarded_messages |= bool(state.messages)
            state.reset()
            self.submit(path, urgent=True)
        return discarded_messages

    def check_changed(self) -> Set[Path]:
        """Update the set of watched files, returning those added, modified, or removed."""
        unchecked = set(self._files.keys())
        changed = set()
        for curfile in walk_paths(self._paths, ignore_missing=True):
            cur_mtime = mtime(curfile)
            if cur_mtime is None:
                # Unlikely; race condition on an interleaved file delete
                continue
            unchecked.discard(curfile)
            state = self._files.get(curfile)
            if state is None:
                self._files[curfile] = FileState(cur_mtime, self.max_iterations())
            elif state.mtime != cur_mtime:
                state.mtime = cur_mtime
            else:
                continue
            changed.add(curfile)
        running_deleted = {p for p in unchecked if self._files[p].running}
        if running_deleted:
            self._pool.cancel(running_deleted)
        for delfile in unchecked:
            del self._files[delfile]
            changed.add(delfile)
        return changed
