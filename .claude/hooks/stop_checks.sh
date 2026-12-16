#!/usr/bin/env bash
# Stop: refuse to stop while Python changes are uncommitted and the fast checks fail.
input=$(cat)
active=$(printf '%s' "$input" | python3 -c 'import json,sys; print(json.load(sys.stdin).get("stop_hook_active", False))')
[ "$active" = "True" ] && exit 0
cd "$CLAUDE_PROJECT_DIR" || exit 0
[ -z "$(git status --porcelain -- '*.py')" ] && exit 0
out=$(make check-fast 2>&1)
if [ $? -ne 0 ]; then
  printf 'Fast checks fail. Fix them, or record the failure in docs/plan/PROGRESS.md, before you stop:\n%s\n' \
    "$(printf '%s' "$out" | tail -40)" >&2
  exit 2
fi
exit 0
