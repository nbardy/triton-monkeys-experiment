#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STATE_DIR="${ROOT_DIR}/triton_attempts/state"

if [[ "${1:-}" == "--all" || -z "${1:-}" ]]; then
  rm -rf "${STATE_DIR}"
  echo "Reset: removed ${STATE_DIR#${ROOT_DIR}/}"
  exit 0
fi

AGENT_ID="${1}"
mkdir -p "${STATE_DIR}"
echo "1" > "${STATE_DIR}/agent_${AGENT_ID}_next_try.txt"
echo "Reset: ${STATE_DIR#${ROOT_DIR}/}/agent_${AGENT_ID}_next_try.txt = 1"

