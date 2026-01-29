#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Back-compat convenience: if the first arg isn't a subcommand, assume `run`.
cmd="${1:-}"
if [[ "${cmd}" == "--help" || "${cmd}" == "-h" ]]; then
  exec python3 "${ROOT_DIR}/ralph.py" --help
fi
case "${cmd}" in
  run|worker|record|new-attempt|reset|tui)
    exec python3 "${ROOT_DIR}/ralph.py" "$@"
    ;;
  *)
    exec python3 "${ROOT_DIR}/ralph.py" run "$@"
    ;;
esac
