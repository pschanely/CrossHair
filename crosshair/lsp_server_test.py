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


async def diagnostics_from_server(path, timeout):
    client = LanguageClient("test-client", "v1")
    found = asyncio.get_running_loop().create_future()

    @client.feature(TEXT_DOCUMENT_PUBLISH_DIAGNOSTICS)
    def on_diagnostics(params):
        if params.diagnostics and not found.done():
            found.set_result(params)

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
        return await asyncio.wait_for(found, timeout)
    finally:
        await client.shutdown_async(None)
        client.exit(None)
        await client.stop()


def test_server_publishes_diagnostics(tmp_path):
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
    params = asyncio.run(diagnostics_from_server(path, timeout=30))
    assert params.uri == normalize_uri(path.as_uri())
    [diagnostic] = params.diagnostics
    assert diagnostic.severity == DiagnosticSeverity.Error
    assert "false when calling f(3)" in diagnostic.message
