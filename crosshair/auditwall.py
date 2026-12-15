import importlib
import inspect
import itertools
import os
import shlex
import subprocess
import sys
import traceback
from contextlib import contextmanager
from types import ModuleType
from typing import (
    Callable,
    Dict,
    Generator,
    Iterable,
    NoReturn,
    Optional,
    Sequence,
    Set,
    Tuple,
)


class SideEffectDetected(Exception):
    pass


_BLOCKED_OPEN_FLAGS = (
    os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_EXCL | os.O_TRUNC
)

# Audit events whose args we canonicalize to an argv token sequence before
# matching --unblock prefixes (see :func:`match_tokens`).  These are the
# process-spawn events, whose raw audit args differ by platform.
_SPAWN_EVENTS = frozenset(("subprocess.Popen", "os.posix_spawn"))


def _as_text(value: object) -> str:
    return os.fsdecode(value) if isinstance(value, (bytes, os.PathLike)) else str(value)


def _split_windows_command(cmd: str) -> Sequence[str]:
    """Invert subprocess.list2cmdline (a subset of the CRT's quoting rules)."""
    tokens = []
    argument: list[str] = []
    started = quoted = False
    index = 0
    while index < len(cmd):
        char = cmd[index]
        if char in " \t" and not quoted:
            if started:
                tokens.append("".join(argument))
                argument = []
                started = False
            index += 1
            continue
        started = True
        if char == "\\":
            start = index
            while index < len(cmd) and cmd[index] == "\\":
                index += 1
            count = index - start
            if index == len(cmd) or cmd[index] != '"':
                argument.extend("\\" * count)
                continue
            argument.extend("\\" * (count // 2))
            if count % 2:
                argument.append('"')
                index += 1
                continue
            char = '"'
        if char == '"':
            quoted = not quoted
            index += 1
        else:
            argument.append(char)
            index += 1
    if started:
        tokens.append("".join(argument))
    return tokens


def _split_command_string(cmd: str) -> Sequence[str]:
    if sys.platform == "win32":
        return _split_windows_command(cmd)
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def match_tokens(event: str, args: Tuple) -> Tuple[str, ...]:
    """The token sequence a ``--unblock`` arg-prefix matches this event against.

    For process-spawn events we canonicalize to the argv ``(program, *arguments)``
    so a prefix like ``subprocess.Popen:echo`` matches on every platform.  The
    raw audit args differ: POSIX delivers ``(argv0, [argv...], cwd, env)`` while
    Windows delivers ``(None, "<joined cmdline>", None, None)`` (the argv already
    joined by ``list2cmdline``).  Every other event keeps its raw positional args,
    stringified, exactly as before."""
    if event in _SPAWN_EVENTS and len(args) >= 2:
        executable, cmd = args[0], args[1]
        if isinstance(cmd, (list, tuple)):
            tokens = [_as_text(a) for a in cmd]
        elif isinstance(cmd, (str, bytes, os.PathLike)):
            tokens = list(_split_command_string(_as_text(cmd)))
        else:
            tokens = []
        if not tokens and executable is not None:
            tokens = [_as_text(executable)]
        if tokens:
            return tuple(tokens)
    return tuple(map(str, args))


def accept(event: str, args: Tuple) -> None:
    pass


def explain(event: str, args: Tuple) -> str:
    tokens = match_tokens(event, args)
    option = f"--unblock={_encode_unblock_prefix(event, tokens)}"
    display_option = _quote_shell_argument(option, posix=os.name == "posix")
    parts = [
        f"It's dangerous to run CrossHair on code with side effects.",
        f"To allow this operation anyway, use {display_option}.",
    ]
    if tokens:
        parts.append("(or some colon-delimited prefix)")
    return " ".join(parts)


def _quote_shell_argument(argument: str, posix: bool) -> str:
    return shlex.quote(argument) if posix else subprocess.list2cmdline([argument])


def _encode_unblock_prefix(event: str, tokens: Sequence[str]) -> str:
    encoded_tokens = []
    for token in tokens:
        encoded = []
        for index, char in enumerate(token):
            if char == ":":
                encoded.append("\\:")
            elif char == "\\" and (
                index + 1 == len(token) or token[index + 1] in ("\\", ":")
            ):
                encoded.append("\\\\")
            else:
                encoded.append(char)
        encoded_tokens.append("".join(encoded))
    return event + "".join(f":{token}" for token in encoded_tokens)


def _decode_unblock_prefix(prefix: str) -> Tuple[str, Tuple[str, ...]]:
    event, separator, arguments = prefix.partition(":")
    if not separator:
        return event, ()

    tokens = []
    token = []
    index = 0
    while index < len(arguments):
        char = arguments[index]
        if (
            char == "\\"
            and index + 1 < len(arguments)
            and arguments[index + 1] in ("\\", ":")
        ):
            token.append(arguments[index + 1])
            index += 2
        elif char == ":":
            tokens.append("".join(token))
            token = []
            index += 1
        else:
            token.append(char)
            index += 1
    tokens.append("".join(token))
    return event, tuple(tokens)


def reject(event: str, args: Tuple) -> NoReturn:
    raise SideEffectDetected(
        f'A "{event}" operation was detected. ' + explain(event, args)
    )


def inside_module(modules: Iterable[ModuleType]) -> bool:
    """Checks whether the current call stack is inside one of the given modules."""
    for frame, _lineno in traceback.walk_stack(None):
        frame_module = inspect.getmodule(frame)
        if frame_module and frame_module in modules:
            return True
    return False


def check_open(event: str, args: Tuple) -> None:
    filename_or_descriptor, mode, flags = args
    if filename_or_descriptor in ("/dev/null", "nul"):
        # (no-op writes on unix/windows)
        return
    if flags & _BLOCKED_OPEN_FLAGS:
        raise SideEffectDetected(
            f'We\'ve blocked a file writing operation on "{filename_or_descriptor}". '
            + explain(event, args)
        )


def check_msvcrt_open(event: str, args: Tuple) -> None:
    handle, flags = args
    if flags & _BLOCKED_OPEN_FLAGS:
        raise SideEffectDetected(
            f'We\'ve blocked a file writing operation on "{handle}". '
            + explain(event, args)
        )


_MODULES_THAT_CAN_POPEN: Optional[Set[ModuleType]] = None


def modules_with_allowed_subprocess():
    global _MODULES_THAT_CAN_POPEN
    if _MODULES_THAT_CAN_POPEN is None:
        allowed_module_names = ("_aix_support", "ctypes", "platform", "uuid")
        _MODULES_THAT_CAN_POPEN = set()
        for module_name in allowed_module_names:
            try:
                _MODULES_THAT_CAN_POPEN.add(importlib.import_module(module_name))
            except ImportError:
                pass
    return _MODULES_THAT_CAN_POPEN


def check_subprocess(event: str, args: Tuple) -> None:
    if not inside_module(modules_with_allowed_subprocess()):
        reject(event, args)


_SPECIAL_HANDLERS: Dict[str, Callable[[str, Tuple], None]] = {
    "open": check_open,
    "subprocess.Popen": check_subprocess,
    "os.posix_spawn": check_subprocess,
    "msvcrt.open_osfhandle": check_msvcrt_open,
}


def make_handler(event: str) -> Callable[[str, Tuple], None]:
    special_handler = _SPECIAL_HANDLERS.get(event, None)
    if special_handler:
        return special_handler
    # Block certain events
    if event in (
        "winreg.CreateKey",
        "winreg.DeleteKey",
        "winreg.DeleteTree",
        "winreg.DeleteValue",
        "winreg.LoadKey",
        "winreg.SaveKey",
        "winreg.SetValue",
        "winreg.DisableReflectionKey",
        "winreg.EnableReflectionKey",
    ):
        return reject
    # Allow certain events.
    if event in (
        # These seem not terribly dangerous to allow:
        "os.putenv",
        "os.unsetenv",
        "msvcrt.heapmin",
        "msvcrt.kbhit",
        # These involve I/O, but are hopefully non-destructive:
        "glob.glob",
        "msvcrt.get_osfhandle",
        "msvcrt.setmode",
        "os.listdir",  # (important for Python's importer)
        "os.scandir",  # (important for Python's importer)
        "os.chdir",
        "os.fwalk",
        "os.getxattr",
        "os.listxattr",
        "os.walk",
        "pathlib.Path.glob",
        "socket.gethostbyname",  # (FastAPI TestClient uses this)
        "socket.__new__",  # (FastAPI TestClient uses this)
        "socket.bind",  # pygls's asyncio needs this on windows
        "socket.connect",  # pygls's asyncio needs this on windows
    ):
        return accept
    # Block groups of events.
    event_prefix = event.split(".", 1)[0]
    if event_prefix in (
        "os",
        "fcntl",
        "ftplib",
        "glob",
        "imaplib",
        "msvcrt",
        "nntplib",
        "pathlib",
        "poplib",
        "shutil",
        "smtplib",
        "socket",
        "sqlite3",
        "subprocess",
        "telnetlib",
        "urllib",
        "webbrowser",
    ):
        return reject
    # Allow other events.
    return accept


_HANDLERS: Dict[str, Callable[[str, Tuple], None]] = {}
_ENABLED = True
_HOOK_INSTALLED = False


def audithook(event: str, args: Tuple) -> None:
    if not _ENABLED:
        return
    handler = _HANDLERS.get(event)
    if handler is None:
        handler = make_handler(event)
        _HANDLERS[event] = handler
    handler(event, args)


@contextmanager
def opened_auditwall() -> Generator:
    global _ENABLED
    assert _ENABLED
    _ENABLED = False
    try:
        yield
    finally:
        _ENABLED = True


@contextmanager
def enabled_auditwall(
    allow_prefixes: Sequence[str] = (),
    reject_prefixes: Sequence[str] = (),
) -> Generator:
    """Enable the auditwall just for the duration of this context.

    Installs the audit hook (with default, maximally-restrictive config) if it
    isn't engaged yet, and restores the prior active state on exit -- so a wall
    that was dormant (never engaged, or opened) stays dormant afterward, and one
    already engaged (possibly with custom ``--unblock`` prefixes) keeps its config
    untouched. Use this to police a short, self-contained region for side effects
    (e.g. probing whether an operation reaches for I/O), without leaving the wall
    active for surrounding work.

    ``allow_prefixes`` / ``reject_prefixes`` layer extra event rules on top of the
    default handlers just for this scope: an ``allow`` entry accepts an event (the
    ``--unblock`` form -- ``"event"`` or ``"event:arg:prefix"``), a ``reject`` entry
    blocks one.  This is how a caller tightens the wall temporarily -- e.g. the
    operation-classification probe rejects ``os.chdir`` / ``glob.glob`` / ``socket``
    events the default allows for analysis convenience.  We snapshot the special-
    handler table and the resolved-handler cache and restore them on exit, so any
    prior configuration (including startup ``--unblock`` prefixes) comes back
    exactly -- which is why this can safely take prefixes a temporary scope owns."""
    global _ENABLED, _SPECIAL_HANDLERS, _HANDLERS
    was_active = _HOOK_INSTALLED and _ENABLED
    saved_special = dict(_SPECIAL_HANDLERS)
    saved_cache = dict(_HANDLERS)
    if not _HOOK_INSTALLED:
        engage_auditwall()
    if allow_prefixes:
        _update_special_handlers(allow_prefixes, accept)
    if reject_prefixes:
        _update_special_handlers(reject_prefixes, reject)
    if allow_prefixes or reject_prefixes:
        _HANDLERS.clear()  # resolved-handler cache is now stale
    _ENABLED = True
    try:
        yield
    finally:
        _ENABLED = was_active
        _SPECIAL_HANDLERS.clear()
        _SPECIAL_HANDLERS.update(saved_special)
        _HANDLERS.clear()
        _HANDLERS.update(saved_cache)


def _make_prefix_based_handler(
    arg_prefixes: Sequence[Sequence[str]],
    previous_handler: Optional[Callable[[str, Tuple], None]] = None,
    on_match: Callable[[str, Tuple], None] = accept,
) -> Callable[[str, Tuple], None]:
    # On a matching arg-prefix, apply ``on_match`` (accept for an allow rule, reject
    # for a reject rule).  Otherwise chain to the prior handler, or -- with none --
    # fall back to the OPPOSITE of on_match (an allow rule rejects everything else;
    # a reject rule leaves everything else alone).
    on_miss = previous_handler or (reject if on_match is accept else accept)
    trie: Dict = {}
    for prefix in arg_prefixes:
        current = trie
        for part in prefix:
            current = current.setdefault(part, {})
        current[None] = True  # Mark the end of a valid prefix

    def handler(event: str, args: Tuple) -> None:
        current = trie
        for arg in match_tokens(event, args):
            if arg not in current:
                break
            current = current[arg]
            if None in current:
                return on_match(event, args)  # matched a listed prefix
        return on_miss(event, args)

    return handler


def _update_special_handlers(
    prefixes: Sequence[str], terminal: Callable[[str, Tuple], None]
) -> None:
    """Install per-event rules from ``--unblock``-style entries: a bare ``"event"``
    applies ``terminal`` (``accept`` / ``reject``) to the whole event, while
    ``"event:arg:prefix"`` applies it only to matching args."""
    for event, group_itr in itertools.groupby(
        sorted(_decode_unblock_prefix(prefix) for prefix in prefixes),
        lambda prefix: prefix[0],
    ):
        group = tuple(group_itr)
        if any(not args for _, args in group):
            _SPECIAL_HANDLERS[event] = terminal
        else:
            args = tuple(args for _, args in group)
            _SPECIAL_HANDLERS[event] = _make_prefix_based_handler(
                args, _SPECIAL_HANDLERS.get(event), terminal
            )


def engage_auditwall(allow_prefixes: Sequence[str] = ()) -> None:
    global _HOOK_INSTALLED
    if "EVERYTHING" in allow_prefixes:
        return
    _update_special_handlers(allow_prefixes, accept)
    sys.dont_write_bytecode = True  # disable .pyc file writing
    sys.addaudithook(audithook)
    _HOOK_INSTALLED = True


def disable_auditwall() -> None:
    global _ENABLED
    assert _ENABLED
    _ENABLED = False
