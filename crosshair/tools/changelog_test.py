from crosshair.tools.changelog import (
    MARKER,
    release_changes,
    splice_unreleased_changes,
)

CHANGELOG_TEXT = f"""Next Version
------------

{MARKER}


Version 1.0
-----------

 * Old change.
"""


def test_splice_unreleased_changes(tmp_path):
    (tmp_path / "b.rst").write_text(" * Second.\n")
    (tmp_path / "a.rst").write_text(" * First.\n   Continued.\n\n")
    (tmp_path / "README.md").write_text("ignored")
    spliced = splice_unreleased_changes(CHANGELOG_TEXT, tmp_path)
    assert " * First.\n   Continued.\n * Second.\n\n\nVersion 1.0" in spliced
    assert MARKER not in spliced


def test_splice_without_fragments(tmp_path):
    assert " * Nothing yet!" in splice_unreleased_changes(CHANGELOG_TEXT, tmp_path)


def test_release_changes(tmp_path):
    changelog = tmp_path / "changelog.rst"
    changelog.write_text(CHANGELOG_TEXT)
    changes_dir = tmp_path / "changes"
    changes_dir.mkdir()
    (changes_dir / "x.rst").write_text(" * New change.\n")
    release_changes("1.1", changelog, changes_dir)
    assert (
        changelog.read_text()
        == f"""Next Version
------------

{MARKER}


Version 1.1
-----------

 * New change.


Version 1.0
-----------

 * Old change.
"""
    )
    assert list(changes_dir.iterdir()) == []
