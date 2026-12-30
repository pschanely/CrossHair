import builtins
import collections
import enum
import re
import sys
import traceback
from dataclasses import dataclass
from inspect import BoundArguments
from typing import Callable, Dict, List, Optional, Set, TextIO, Tuple

from crosshair.core import (
    ExceptionFilter,
    FunctionInterps,
    LazyCreationRepr,
    deep_realize,
    explore_paths,
    realize,
    registered_contract_patches,
)
from crosshair.fnutil import FunctionInfo
from crosshair.options import AnalysisOptions
from crosshair.statespace import RootNode, StateSpace, context_statespace
from crosshair.tracers import (
    CoverageResult,
    CoverageTracingModule,
    NoTracing,
    PushedModule,
)
from crosshair.util import (
    ReferencedIdentifier,
    ch_stack,
    debug,
    format_boundargs,
)


class CoverageType(enum.Enum):
    OPCODE = "OPCODE"
    PATH = "PATH"


@dataclass
class PathSummary:
    args: BoundArguments
    formatted_args: str
    result: str
    exc_type: Optional[str]
    exc_message: Optional[str]
    post_args: BoundArguments
    coverage: CoverageResult
    references: Set[ReferencedIdentifier]
    patch: Optional[str] = None


def path_cover(
    ctxfn: FunctionInfo,
    options: AnalysisOptions,
    coverage_type: CoverageType,
    arg_formatter: Callable[[BoundArguments], str] = format_boundargs,
    on_nondeterminism: Optional[Callable[[], None]] = None,
) -> List[PathSummary]:
    fn, sig = ctxfn.callable()
    while getattr(fn, "__wrapped__", None):
        # Usually we don't want to run decorator code. (and we certainly don't want
        # to measure coverage on the decorator rather than the real body) Unwrap:
        fn = fn.__wrapped__  # type: ignore
    search_root = RootNode()

    coverage: CoverageTracingModule = CoverageTracingModule(fn)

    def run_path(args: BoundArguments):
        nonlocal coverage
        with NoTracing():
            coverage = CoverageTracingModule(fn)
        with PushedModule(coverage):
            return fn(*args.args, **args.kwargs)

    def on_path_complete(
        space: StateSpace,
        pre_args: BoundArguments,
        post_args: BoundArguments,
        ret,
        exc: Optional[BaseException],
        exc_stack: Optional[traceback.StackSummary],
    ) -> Optional[PathSummary]:
        with ExceptionFilter() as efilter:
            space.detach_path()

            reprer = context_statespace().extra(LazyCreationRepr)
            formatted_pre_args = reprer.eval_friendly_format(pre_args, arg_formatter)

            pre_args = deep_realize(pre_args)
            post_args = deep_realize(post_args)
            ret = reprer.eval_friendly_format(ret, lambda x: builtins.repr(x))
            exc_type = None
            if exc is not None:
                exc_type = reprer.eval_friendly_format(
                    type(exc), lambda x: builtins.repr(x)
                )
            references = reprer.repr_references

            cov = coverage.get_results(fn)
            patch = space.extra(FunctionInterps).cover_patch_string()
            debug("Realized args:", formatted_pre_args)
            exc_message = None
            if exc is not None:
                debug("user-level exception found", type(exc), exc, ch_stack(exc_stack))
                exc_message = realize(str(exc)) if len(exc.args) > 0 else None
            else:
                debug("Realized return:", ret)
            return PathSummary(
                pre_args,
                formatted_pre_args,
                ret,
                exc_type,
                exc_message,
                post_args,
                cov,
                references,
                patch,
            )
        debug("Skipping path (failed to realize values)", efilter.user_exc)
        return None

    with registered_contract_patches():
        paths: List[PathSummary] = list(
            explore_paths(
                run_path,
                sig,
                options,
                search_root,
                on_path_complete,
                on_nondeterminism=on_nondeterminism,
            )
        )

    opcodes_found: Set[int] = set()
    selected: List[PathSummary] = []
    while paths:
        next_best = max(
            paths,
            key=lambda p: (
                len(p.coverage.offsets_covered - opcodes_found),  # high coverage
                -len(p.formatted_args),  # with small input size
            ),
        )
        cur_offsets = next_best.coverage.offsets_covered
        if coverage_type == CoverageType.OPCODE:
            debug("Next best path covers these opcode offsets:", cur_offsets)
            if len(cur_offsets - opcodes_found) == 0:
                break
        selected.append(next_best)
        opcodes_found |= cur_offsets
        paths = [p for p in paths if p is not next_best]
    return selected


def output_argument_dictionary_paths(
    fn: Callable, paths: List[PathSummary], stdout: TextIO, stderr: TextIO
):
    for path in paths:
        stdout.write(path.formatted_args + "\n")
    stdout.flush()


def output_eval_exression_paths(
    fn: Callable, paths: List[PathSummary], stdout: TextIO, stderr: TextIO
):
    for path in paths:
        stdout.write(fn.__name__ + "(" + path.formatted_args + ")\n")
    stdout.flush()


_UNRESOLVABLE = object()


def _resolve_binding(ref: ReferencedIdentifier) -> Tuple[str, object]:
    """
    Find the name that importing `ref` binds, and the value bound to it.

    The value is _UNRESOLVABLE when `ref` does not name a loaded object.
    """
    name = ref.qualname.split(".", 1)[0]
    if ref.modulename == "":
        return (name, sys.modules.get(name, name))
    bound = getattr(sys.modules.get(ref.modulename), name, _UNRESOLVABLE)
    obj = bound
    for part in ref.qualname.split(".")[1:]:
        obj = getattr(obj, part, _UNRESOLVABLE)
    return (name, _UNRESOLVABLE if obj is _UNRESOLVABLE else bound)


def import_statements_for_references(references: Set[ReferencedIdentifier]) -> Set[str]:
    """
    Make the import statements that bind the names used by `references`.

    A module is identified with an empty modulename.
    References that do not resolve to a loaded object are not imported.
    Neither is a name that would be bound to more than one value.
    """
    values_by_name: Dict[str, List[object]] = collections.defaultdict(list)
    importable: List[Tuple[str, ReferencedIdentifier]] = []
    for ref in references:
        name, value = _resolve_binding(ref)
        if value is _UNRESOLVABLE:
            continue
        values_by_name[name].append(value)
        importable.append((name, ref))
    imports: Set[str] = set()
    for name, ref in importable:
        if ref.modulename == "builtins":
            continue
        values = values_by_name[name]
        if any(value is not values[0] for value in values):
            continue
        if ref.modulename == "":
            imports.add(f"import {ref.qualname}")
        else:
            imports.add(f"from {ref.modulename} import {name}")
    return imports


def output_pytest_paths(
    fn: Callable, paths: List[PathSummary]
) -> Tuple[Set[ReferencedIdentifier], List[str]]:
    """
    Make pytest test functions for `paths`.

    Returns the identifiers that the tests reference, and the test source lines.
    """
    fn_name = fn.__qualname__
    lines: List[str] = []
    references = {ReferencedIdentifier(fn.__module__, fn_name)}

    name_with_underscores = fn_name.replace(".", "_")
    for idx, path in enumerate(paths):
        test_name_suffix = "" if idx == 0 else "_" + str(idx + 1)
        exec_fn = f"{fn_name}({path.formatted_args})"
        lines.append(f"def test_{name_with_underscores}{test_name_suffix}():")
        body_indent = "    "
        if path.patch:
            references.add(ReferencedIdentifier("crosshair", "patch_to_return"))
            for module_name in re.findall(
                r"\b([A-Za-z_][\w.]*)\.[A-Za-z_]", path.patch
            ):
                references.add(ReferencedIdentifier("", module_name.split(".", 1)[0]))
            lines.append(f"    with {path.patch}:")
            body_indent = "        "
        if path.exc_type is None:
            lines.append(f"{body_indent}assert {exec_fn} == {path.result}")
        else:
            references.add(ReferencedIdentifier("", "pytest"))
            raises_args = path.exc_type
            if path.exc_message is not None:
                raises_args += f", match={repr(re.escape(path.exc_message))}"
            lines.append(f"{body_indent}with pytest.raises({raises_args}):")
            lines.append(f"{body_indent}    {exec_fn}")
        lines.append("")
        references |= path.references
    return (references, lines)
