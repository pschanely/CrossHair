import asyncio
import sys
import textwrap
from types import SimpleNamespace

import pytest
from lsprotocol.types import (
    TEXT_DOCUMENT_PUBLISH_DIAGNOSTICS,
    ClientCapabilities,
    Diagnostic,
    DiagnosticSeverity,
    DidOpenTextDocumentParams,
    InitializedParams,
    InitializeParams,
    Position,
    Range,
    TextDocumentItem,
)
from pygls.lsp.client import LanguageClient

from crosshair.lsp_server import (
    STATUS_NOTIFICATION,
    LocalState,
    create_lsp_server,
    get_diagnostic,
    normalize_uri,
)
from crosshair.options import AnalysisOptionSet
from crosshair.statespace import AnalysisMessage, MessageType
from crosshair.watcher import Watcher


@pytest.fixture
def state():
    server = create_lsp_server(AnalysisOptionSet())
    return LocalState(Watcher([]), server)


def test_get_diagnostic():
    msg = AnalysisMessage(MessageType.POST_ERR, "exception raised", __file__, 2, 0, "")
    assert get_diagnostic(msg, ["one", "  two  ", "three"]) == Diagnostic(
        range=Range(
            start=Position(line=1, character=2),
            end=Position(line=1, character=5),
        ),
        severity=DiagnosticSeverity.Error,
        message="exception raised",
        source="CrossHair",
    )


def test_watch_loop(state: LocalState):
    state.run_watch_loop(max_watch_iterations=1)


class RecordingServer:
    def __init__(self):
        self.workspace = SimpleNamespace(text_documents={})
        self.published = []

    def publish_file_diagnostics(self, uri, diagnostics):
        self.published.append((uri, [d.message for d in diagnostics]))


def test_clear_file_messages(tmp_path):
    server = RecordingServer()
    state = LocalState(Watcher([]), server)
    filename = tmp_path / "foo.py"
    message = AnalysisMessage(MessageType.POST_FAIL, "fail", str(filename), 2, 0, "")
    uri = normalize_uri(filename.as_uri())
    state.clear_file_messages(uri, suppress=True)
    state.show_messages([message])
    assert server.published == [(uri, [])]
    state.clear_file_messages(uri, suppress=False)
    state.show_messages([message])
    assert server.published[-1] == (uri, ["fail"])


async def analyze_until_idle(path, timeout):
    """Open `path` in a server; return its diagnostics and its first idle status."""
    client = LanguageClient("test-client", "v1")
    diagnostics = []
    idle = asyncio.get_running_loop().create_future()

    @client.feature(TEXT_DOCUMENT_PUBLISH_DIAGNOSTICS)
    def on_diagnostics(params):
        diagnostics.append(params)

    @client.feature(STATUS_NOTIFICATION)
    def on_status(params):
        if params.state == "idle" and params.files and not idle.done():
            idle.set_result(params)

    await client.start_io(sys.executable, "-m", "crosshair", "server")
    try:
        await client.initialize_async(
            InitializeParams(capabilities=ClientCapabilities())
        )
        client.initialized(InitializedParams())
        client.text_document_did_open(
            DidOpenTextDocumentParams(
                text_document=TextDocumentItem(
                    uri=path.as_uri(),
                    language_id="python",
                    version=1,
                    text=path.read_text(),
                )
            )
        )
        return diagnostics, await asyncio.wait_for(idle, timeout)
    finally:
        await client.shutdown_async(None)
        client.exit(None)
        await client.stop()


def test_server_reports_diagnostics_and_status(tmp_path):
    path = tmp_path / "foo.py"
    path.write_text(
        textwrap.dedent(
            """\
            def f(x: int) -> int:
                '''post: _ != 3'''
                return x
            """
        )
    )
    diagnostics, status = asyncio.run(analyze_until_idle(path, timeout=30))
    uri = normalize_uri(path.as_uri())
    [*_, params] = [p for p in diagnostics if p.diagnostics]
    assert params.uri == uri
    [diagnostic] = params.diagnostics
    assert diagnostic.severity == DiagnosticSeverity.Error
    assert "false when calling f(3)" in diagnostic.message
    [file_status] = status.files
    assert file_status.uri == uri
    assert file_status.settleReason == "no_open_conditions"
    assert file_status.concludedConditions == 1
    assert file_status.paths > 0
    assert status.paths >= file_status.paths
