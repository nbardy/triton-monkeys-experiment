#!/usr/bin/env bash
set -euo pipefail

KERNEL_NAME_RAW="${1:-}"
AGENT_ID="${2:-}"
TRY_ID="${3:-}"

if [[ -z "${KERNEL_NAME_RAW}" || -z "${AGENT_ID}" || -z "${TRY_ID}" ]]; then
  echo "Usage: $(basename "$0") <kernel_name> <agent_id> <try_id>"
  echo
  echo "Example:"
  echo "  $(basename "$0") dwconv3x3_backward_reduction 1 7"
  exit 2
fi

# Normalize to a conservative folder name.
# Use printf (not echo) to avoid introducing a trailing newline that becomes `_`.
kernel_name="$(printf "%s" "${KERNEL_NAME_RAW}" \
  | tr '[:upper:]' '[:lower:]' \
  | tr -cs 'a-z0-9_' '_' \
  | sed -e 's/^_\\+//' -e 's/_\\+$//')"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ATTEMPT_DIR="${ROOT_DIR}/attempts/${kernel_name}/agent_${AGENT_ID}_try_${TRY_ID}"

mkdir -p "${ATTEMPT_DIR}"

readme="${ATTEMPT_DIR}/README.md"
if [[ ! -f "${readme}" ]]; then
  {
    echo "# ${kernel_name} / agent ${AGENT_ID} / try ${TRY_ID}"
    echo
    echo "- Goal:"
    echo "- Hypothesis:"
    echo "- What changed:"
    echo "- How to run:"
    echo
    echo "## Files"
    echo
    echo '- `kernel.py` (or similar)'
    echo '- `bench.py` (or similar)'
    echo '- `results.txt`'
  } > "${readme}"
fi

echo "${ATTEMPT_DIR#${ROOT_DIR}/}"
