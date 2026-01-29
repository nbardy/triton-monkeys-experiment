#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

args=("$@")
if [[ "${#args[@]}" -ge 1 && "${args[0]}" != "-"* ]]; then
  args=(--run-dir "${args[0]}" "${args[@]:1}")
fi

exec uv run --isolated --with-requirements "${ROOT_DIR}/requirements.txt" -- \
  python3 "${ROOT_DIR}/ralph_tui.py" "${args[@]}"
