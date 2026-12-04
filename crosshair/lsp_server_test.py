from types import SimpleNamespace

import pytest
from lsprotocol.types import Diagnostic, DiagnosticSeverity, Position, Range

from crosshair.lsp_server import LocalState, create_lsp_server, get_diagnostic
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
        self.workspace = SimpleNamespace(documents={})
        self.published = []

    def publish_file_diagnostics(self, uri, diagnostics):
        self.published.append((uri, [d.message for d in diagnostics]))


def test_clear_file_messages(tmp_path):
    server = RecordingServer()
    state = LocalState(Watcher([]), server)
    filename = tmp_path / "foo.py"
    message = AnalysisMessage(MessageType.POST_FAIL, "fail", str(filename), 2, 0, "")
    uri = filename.as_uri()
    state.clear_file_messages(uri, suppress=True)
    state.show_messages([message])
    assert server.published == [(uri, [])]
    state.clear_file_messages(uri, suppress=False)
    state.show_messages([message])
    assert server.published[-1] == (uri, ["fail"])
