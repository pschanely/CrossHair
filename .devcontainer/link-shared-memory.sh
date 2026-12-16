#!/usr/bin/env bash
# Point Claude's per-project memory dir for a workspace (default: cwd) at a
# memory dir shared by every clone, merging in any memories already there.
set -euo pipefail

shared=~/.claude/shared-devcontainer-memory/crosshair
workspace=${1:-$(pwd)}
proj=~/.claude/projects/$(printf '%s' "$workspace" | sed 's/[^a-zA-Z0-9]/-/g')/memory

mkdir -p "$shared"
touch "$shared/MEMORY.md"
if [ -d "$proj" ] && [ ! -L "$proj" ]; then
  for f in "$proj"/*.md; do
    [ -e "$f" ] || continue
    if [ "$(basename "$f")" = MEMORY.md ]; then
      grep -vxF -f "$shared/MEMORY.md" "$f" >> "$shared/MEMORY.md" || true
    else
      cp -n "$f" "$shared/"
    fi
  done
  rm -rf "$proj"
fi
mkdir -p "$(dirname "$proj")"
ln -sfn "$shared" "$proj"
