#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Convenience: if you pass `--`, we treat everything after it as `ralph run`
# arguments, and auto-launch the swarm in the background before attaching the TUI.
#
# Example:
#   ./ralph_tui.sh targets/pixeldt -- --workers claude:opus:2 codex:gpt-5.2:high:2
args=("$@")
sep_idx=-1
for i in "${!args[@]}"; do
  if [[ "${args[$i]}" == "--" ]]; then
    sep_idx="$i"
    break
  fi
done

if [[ "$sep_idx" -ge 0 ]]; then
  if [[ "$sep_idx" -lt 1 ]]; then
    echo "Usage: ./ralph_tui.sh <run_dir> -- <ralph run args...>" >&2
    exit 2
  fi
  run_dir="${args[0]}"
  run_args=("${args[@]:$((sep_idx+1))}")
  "${ROOT_DIR}/ralph.sh" --target "${run_dir}" "${run_args[@]}" >/dev/null 2>&1 &
  # Only pass the prefix (everything before `--`) to the TUI.
  args=("${args[@]:0:$sep_idx}")
fi

exec "${ROOT_DIR}/extras/tui/ralph_tui.sh" "${args[@]}"
