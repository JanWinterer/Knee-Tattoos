#!/usr/bin/env bash
# PostToolUse: format and lint-fix the Python file Claude just edited.
f=$(python3 -c 'import json,sys; print(json.load(sys.stdin).get("tool_input",{}).get("file_path",""))')
case "$f" in
  *.py) ;;
  *) exit 0 ;;
esac
RUFF="$CLAUDE_PROJECT_DIR/.venv/bin/ruff"
[ -x "$RUFF" ] || exit 0
"$RUFF" format --quiet "$f"
"$RUFF" check --fix --quiet "$f" >/dev/null 2>&1
exit 0
