#!/usr/bin/env python3

"""
Assemble the changelog from fragment files.

Each pull request adds one ``doc/changes/<unique-name>.rst`` file holding
reStructuredText bullets. The documentation build shows them under
"Next Version"; ``python -m crosshair.tools.changelog VERSION`` moves them into
a new release section of ``doc/source/changelog.rst`` and deletes them.
"""

import argparse
from pathlib import Path

DOC_DIR = Path(__file__).resolve().parents[2] / "doc"
CHANGES_DIR = DOC_DIR / "changes"
CHANGELOG = DOC_DIR / "source" / "changelog.rst"
MARKER = ".. unreleased-changes"


def fragment_paths(changes_dir: Path) -> list[Path]:
    return sorted(changes_dir.glob("*.rst"))


def join_fragments(fragments: list[Path]) -> str:
    return "\n".join(f.read_text().rstrip() for f in fragments)


def splice_unreleased_changes(changelog_text: str, changes_dir: Path) -> str:
    bullets = join_fragments(fragment_paths(changes_dir)) or " * Nothing yet!"
    return changelog_text.replace(MARKER, bullets, 1)


def add_release_section(changelog_text: str, version: str, bullets: str) -> str:
    heading = f"Version {version}"
    section = f"{MARKER}\n\n\n{heading}\n{'-' * len(heading)}\n\n{bullets}"
    return changelog_text.replace(MARKER, section, 1)


def release_changes(version: str, changelog: Path, changes_dir: Path) -> None:
    fragments = fragment_paths(changes_dir)
    if not fragments:
        raise SystemExit(f"No change fragments in {changes_dir}")
    text = changelog.read_text()
    if MARKER not in text:
        raise SystemExit(f"Missing '{MARKER}' in {changelog}")
    changelog.write_text(add_release_section(text, version, join_fragments(fragments)))
    for fragment in fragments:
        fragment.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="the version being released, e.g. 0.0.116")
    args = parser.parse_args()
    release_changes(args.version, CHANGELOG, CHANGES_DIR)


if __name__ == "__main__":
    main()
