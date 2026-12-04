import logging
import os
import pathlib
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, Thread
from typing import Any, Counter, Dict, List, Optional
from urllib.parse import unquote, urlparse

from lsprotocol.types import (
    SHUTDOWN,
    TEXT_DOCUMENT_DID_CHANGE,
    TEXT_DOCUMENT_DID_CLOSE,
    TEXT_DOCUMENT_DID_OPEN,
    TEXT_DOCUMENT_DID_SAVE,
    Diagnostic,
    DiagnosticSeverity,
    DidChangeTextDocumentParams,
    DidCloseTextDocumentParams,
    DidOpenTextDocumentParams,
    LogMessageParams,
    Position,
    PublishDiagnosticsParams,
    Range,
)
from lsprotocol.types import MessageType as LspMessageType

try:
    from pygls.lsp.server import LanguageServer  # (v2.x)
except ImportError:
    from pygls.server import LanguageServer  # (v1.x)

from crosshair import __version__, env_info
from crosshair.options import DEFAULT_OPTIONS, AnalysisOptionSet
from crosshair.statespace import AnalysisMessage, MessageType
from crosshair.watcher import Watcher

# logging.basicConfig(
#     filename="/Users/pschanely/pygls.log", filemode="w", level=logging.DEBUG
# )


class CrossHairLanguageServer(LanguageServer):
    def __init__(self, options: AnalysisOptionSet):
        self.options = options
        super().__init__("CrossHairServer", __version__)

    def window_log_message(self, message: str):
        # Just for version 1 & 2 compatibility
        if hasattr(self, "show_message_log"):
            self.show_message_log(message)
        else:
            super().window_log_message(
                LogMessageParams(type=LspMessageType.Log, message=message)
            )

    def publish_file_diagnostics(self, uri: str, diagnostics: List[Diagnostic]):
        # Just for version 1 & 2 compatibility
        if hasattr(self, "text_document_publish_diagnostics"):
            self.text_document_publish_diagnostics(
                PublishDiagnosticsParams(uri=uri, diagnostics=diagnostics)
            )
        else:
            self.publish_diagnostics(uri, diagnostics)

    CMD_REGISTER_COMPLETIONS = "registerCompletions"
    CMD_UNREGISTER_COMPLETIONS = "unregisterCompletions"


def get_diagnostic(message: AnalysisMessage, doclines: List[str]) -> Diagnostic:
    line = message.line - 1
    col = endcol = message.column
    if col == 0:
        if line < len(doclines):
            line_text = doclines[line]
            match = re.compile(r"^\s*(.*?)\s*$").fullmatch(line_text)
            if match:
                col, endcol = match.start(1), match.end(1)
    if message.state < MessageType.PRE_UNSAT:
        severity = DiagnosticSeverity.Information
    elif message.state == MessageType.PRE_UNSAT:
        severity = DiagnosticSeverity.Warning
    else:
        severity = DiagnosticSeverity.Error
    return Diagnostic(
        range=Range(
            start=Position(line=line, character=col),
            end=Position(line=line, character=endcol),
        ),
        severity=severity,
        message=message.message,
        source="CrossHair",
    )


def publish_messages(
    messages: Dict[str, Optional[Dict[int, AnalysisMessage]]],
    server: CrossHairLanguageServer,
):
    for uri, file_messages in list(messages.items()):
        doc = server.workspace.documents.get(uri, None)
        if file_messages is None:
            # closed/editing, and client already notified as empty
            continue
        diagnostics = []
        for message in file_messages.values():
            if message.state < MessageType.PRE_UNSAT:
                continue
            # TODO: consider server.window_log_message()ing the long description
            diagnostics.append(get_diagnostic(message, doc.lines if doc else []))
        server.publish_file_diagnostics(uri, diagnostics)
        if not diagnostics:
            # After we publish an empty set, it's safe to forget about the file:
            del messages[uri]


@dataclass
class LocalState:
    watcher: Watcher
    server: CrossHairLanguageServer
    active_messages: Dict[str, Optional[Dict[int, AnalysisMessage]]] = field(
        default_factory=lambda: defaultdict(dict)
    )
    messages_lock: Lock = field(default_factory=Lock)
    should_shutdown: bool = False

    def start_loop_thread(self):
        self.loop = Thread(target=self.run_watch_loop)
        self.loop.start()

    def shutdown(self):
        self.should_shutdown = True
        self.watcher.shutdown()
        self.loop.join(3.0)  # run_iteration should check the flag 1x / second

    def clear_file_messages(self, uri: str, suppress: bool) -> None:
        """Clear a file's diagnostics, holding back new ones when `suppress` is set."""
        with self.messages_lock:
            self.active_messages[uri] = None if suppress else {}
            self.server.publish_file_diagnostics(uri, [])

    def show_messages(self, messages: List[AnalysisMessage]) -> None:
        by_uri: Dict[str, Dict[int, AnalysisMessage]] = defaultdict(dict)
        for message in messages:
            file_messages = by_uri[Path(message.filename).as_uri()]
            prior = file_messages.get(message.line)
            if prior is None or prior.state < message.state:
                file_messages[message.line] = message
        with self.messages_lock:
            active_messages = self.active_messages
            for uri in set(active_messages.keys()) | set(by_uri.keys()):
                if active_messages.get(uri, {}) is not None:
                    active_messages[uri] = by_uri.get(uri, {})
            publish_messages(active_messages, self.server)

    def run_watch_loop(
        self,
        max_watch_iterations: int = sys.maxsize,
    ) -> None:
        watcher = self.watcher
        stats: Counter[str] = Counter()
        status = ""
        for _i in range(max_watch_iterations):
            if self.should_shutdown:
                return
            for curstats, messages in watcher.run_iteration():
                stats.update(curstats)
                if messages is not None:
                    self.show_messages(messages)
            if self.should_shutdown:
                return
            numpaths = stats["num_paths"]
            if numpaths > 0:
                new_status = f"Analyzed {numpaths} paths in {watcher.num_files} files."
                if watcher.is_settled:
                    new_status += " Idle until files change."
                if new_status != status:
                    status = new_status
                    self.server.window_log_message(status)
            time.sleep(0.25)


_LS: Optional[LocalState] = None


def getlocalstate(server: CrossHairLanguageServer) -> LocalState:
    global _LS
    if _LS is None:
        server.window_log_message(env_info())
        watcher = Watcher([], server.options)
        watcher.startpool()
        _LS = LocalState(watcher, server)
        _LS.start_loop_thread()
    else:
        _LS.server = server
    return _LS


def update_paths(server: CrossHairLanguageServer):
    paths = []
    for uri, doc in server.workspace.documents.items():
        if not doc.filename.endswith(".py"):
            continue
        parsed = urlparse(uri)
        if parsed.netloc != "":
            continue
        path = unquote(parsed.path)
        if os.name == "nt":
            while path.startswith("/"):
                path = path[1:]  # Remove leading slashes on windows
            path = path.replace("/", "\\")
        paths.append(pathlib.Path(path))
    watcher = getlocalstate(server).watcher
    server.window_log_message("New path set: " + repr(paths))
    watcher.update_paths(paths)


def create_lsp_server(options: AnalysisOptionSet) -> CrossHairLanguageServer:

    crosshair_lsp_server = CrossHairLanguageServer(options)

    @crosshair_lsp_server.feature(TEXT_DOCUMENT_DID_CHANGE)
    def did_change(
        server: CrossHairLanguageServer, params: DidChangeTextDocumentParams
    ):
        # server.window_log_message("did_change")
        uri = params.text_document.uri
        getlocalstate(server).clear_file_messages(uri, suppress=True)

    @crosshair_lsp_server.feature(TEXT_DOCUMENT_DID_CLOSE)
    def did_close(server: CrossHairLanguageServer, params: DidCloseTextDocumentParams):
        # server.window_log_message("did_close")
        uri = params.text_document.uri
        getlocalstate(server).clear_file_messages(uri, suppress=True)
        update_paths(server)

    @crosshair_lsp_server.feature(TEXT_DOCUMENT_DID_OPEN)
    def did_open(server: CrossHairLanguageServer, params: DidOpenTextDocumentParams):
        uri = params.text_document.uri
        getlocalstate(server).clear_file_messages(uri, suppress=False)
        update_paths(server)

    @crosshair_lsp_server.feature(TEXT_DOCUMENT_DID_SAVE)
    def did_save(server: CrossHairLanguageServer, params: DidOpenTextDocumentParams):
        uri = params.text_document.uri
        update_paths(server)
        getlocalstate(server).clear_file_messages(uri, suppress=False)

    @crosshair_lsp_server.feature(SHUTDOWN)
    def did_shutdown(
        server: CrossHairLanguageServer,
        params: Any,
    ):
        getlocalstate(server).shutdown()

    return crosshair_lsp_server
