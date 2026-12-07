#!/usr/bin/env bash
set -euo pipefail
SRC="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-}"
if [[ -z "$TARGET" || ! -d "$TARGET/.git" ]]; then
  echo "Usage: bash $0 /path/to/your-existing-rootwise-git-repository" >&2; exit 2
fi
TARGET="$(cd "$TARGET" && pwd)"
if [[ "$SRC" == "$TARGET" ]]; then
  echo "Do not install from the same directory as the target." >&2; exit 2
fi
if [[ -n "$(git -C "$TARGET" status --porcelain)" ]]; then
  echo "Existing Git repo has uncommitted or untracked changes. Commit or back them up first." >&2
  echo "Repository unchanged." >&2; exit 3
fi
BACKUP="$(mktemp -d "$HOME/rootwise-before-final-XXXXXXXX")"
for name in rootwise tests docs README.md requirements.txt .gitignore; do
  if [[ -e "$TARGET/$name" ]]; then cp -a "$TARGET/$name" "$BACKUP/"; fi
done
printf 'Saved pre-final code backup to: %s\n' "$BACKUP"
(
 cd "$TARGET"
 git rm -r -q --ignore-unmatch rootwise tests docs || true
 rm -rf rootwise tests docs
 cp -a "$SRC/rootwise" "$SRC/tests" "$SRC/docs" .
 cp "$SRC/README.md" "$SRC/requirements.txt" "$SRC/.gitignore" .
 mkdir -p scripts
 cp -a "$SRC/scripts/"*.py scripts/
 cp -a "$SRC/scripts/"*.sh scripts/
 git add -A rootwise tests docs scripts README.md requirements.txt .gitignore
 git diff --cached --check
 git status --short
)
echo 'Review staged changes, then commit/push manually. Existing data, models, reports, and .git were NOT deleted.'
