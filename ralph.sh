#!/usr/bin/env bash
set -euo pipefail

# Unified ralph runner supporting both Claude and Codex backends
#
# Usage:
#   ./ralph.sh --workers claude:5 codex:4 --iterations 20
#   ./ralph.sh --workers claude:2 --iterations 10
#   ./ralph.sh --workers codex:3 --iterations 15
#
# Environment variables:
#   CLAUDE_MODEL    - Claude model (default: opus)
#   CODEX_MODEL     - Codex model (default: gpt-5.2)
#   RALPH_SLEEP_SECS - Sleep between iterations (default: 2)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Defaults
ITERATIONS=20
WORKERS_SPEC=""

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --workers|-w)
      WORKERS_SPEC="$2"
      shift 2
      ;;
    --iterations|-i)
      ITERATIONS="$2"
      shift 2
      ;;
    --help|-h)
      echo "Usage: $(basename "$0") --workers <spec> --iterations <n>"
      echo ""
      echo "Worker spec format: backend:count [backend:count ...]"
      echo "  Examples:"
      echo "    --workers claude:5 codex:4"
      echo "    --workers claude:2"
      echo "    --workers codex:3"
      echo ""
      echo "Options:"
      echo "  --workers, -w     Worker specification (required)"
      echo "  --iterations, -i  Iterations per worker (default: 20)"
      echo ""
      echo "Environment:"
      echo "  CLAUDE_MODEL      Claude model (default: opus)"
      echo "  CODEX_MODEL       Codex model (default: gpt-5.2)"
      exit 0
      ;;
    *)
      # Append to workers spec (allows: --workers claude:5 codex:4)
      if [[ -n "${WORKERS_SPEC}" ]]; then
        WORKERS_SPEC="${WORKERS_SPEC} $1"
      fi
      shift
      ;;
  esac
done

if [[ -z "${WORKERS_SPEC}" ]]; then
  echo "ERROR: --workers is required"
  echo "Example: $(basename "$0") --workers claude:2 codex:3 --iterations 20"
  exit 2
fi

# Parse worker specs
CLAUDE_COUNT=0
CODEX_COUNT=0

for spec in ${WORKERS_SPEC}; do
  backend="${spec%%:*}"
  count="${spec##*:}"

  case "${backend}" in
    claude)
      CLAUDE_COUNT="${count}"
      ;;
    codex)
      CODEX_COUNT="${count}"
      ;;
    *)
      echo "ERROR: Unknown backend '${backend}'. Use 'claude' or 'codex'."
      exit 2
      ;;
  esac
done

TOTAL_WORKERS=$((CLAUDE_COUNT + CODEX_COUNT))

if [[ "${TOTAL_WORKERS}" -eq 0 ]]; then
  echo "ERROR: No workers specified"
  exit 2
fi

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║  🐒 TRITON-MONKEYS                                             ║"
echo "╠════════════════════════════════════════════════════════════════╣"
echo "║  Workers: ${CLAUDE_COUNT} Claude + ${CODEX_COUNT} Codex = ${TOTAL_WORKERS} total"
printf "║  %-62s ║\n" "Iterations: ${ITERATIONS} per worker"
printf "║  %-62s ║\n" "Project: ${ROOT_DIR}"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""

# Track PIDs for cleanup
PIDS=()

cleanup() {
  echo ""
  echo "Stopping all workers..."
  for pid in "${PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  wait
  echo "All workers stopped."
}

trap cleanup EXIT INT TERM

# Start workers
AGENT_ID=1

# Start Claude workers
for i in $(seq 1 "${CLAUDE_COUNT}"); do
  echo "Starting Claude worker ${AGENT_ID} (${i}/${CLAUDE_COUNT})..."
  "${ROOT_DIR}/run_agent_loop.sh" "${AGENT_ID}" "${ITERATIONS}" --backend claude &
  PIDS+=($!)
  AGENT_ID=$((AGENT_ID + 1))
  sleep 0.5  # Stagger starts slightly
done

# Start Codex workers
for i in $(seq 1 "${CODEX_COUNT}"); do
  echo "Starting Codex worker ${AGENT_ID} (${i}/${CODEX_COUNT})..."
  "${ROOT_DIR}/run_agent_loop.sh" "${AGENT_ID}" "${ITERATIONS}" --backend codex &
  PIDS+=($!)
  AGENT_ID=$((AGENT_ID + 1))
  sleep 0.5  # Stagger starts slightly
done

echo ""
echo "All ${TOTAL_WORKERS} workers started. Press Ctrl+C to stop."
echo ""

# Wait for all workers
wait
