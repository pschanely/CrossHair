# CrossHair devcontainer

A reproducible dev environment that matches CI — dev dependencies, pre-commit
hooks, and pyenv-managed Python — keeping the project's Python toolchain
separate from whatever you have on your host.

## Getting started

Open the repo in the container with **Dev Containers: Reopen in Container**
(VS Code / Cursor). The first build installs Python 3.13 via pyenv and runs
`pip install -e .[dev]`. No git hook is installed; run checks with
`pre-commit run`.

## Multiple checkouts

Each clone gets its own container, Python installs and built C extension. Git
worktrees of your host checkout don't work when opened as their own container,
because their `.git` file points at a host path that isn't mounted.

Worktrees created inside a container look "prunable" from the host.
`git worktree prune` (which `git gc` also runs for older entries) can
unregister them. Use `git worktree lock` to protect one.

## Python versions

CrossHair is version-sensitive. Switch interpreters with `switch-python 3.11`;
`switch-python --install-all` preinstalls them all.
Run `switch-python --list` to see what's installed.

## What's shared with your host

The container isolates the **Python toolchain**, but it is not a security
sandbox. Claude Code state (credentials and sessions) and shell history live in
the named volumes `crosshair-claude` and `crosshair-commandhistory`, which
persist across rebuilds and are shared by all clones. Don't treat the container
as a trust boundary for anything you wouldn't already expose to your host
credentials.
