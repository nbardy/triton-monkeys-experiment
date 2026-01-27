#!/usr/bin/env bash
set -euo pipefail

NUM_ITERS="${1:-}"
if [[ -z "${NUM_ITERS}" ]]; then
  echo "Usage: $(basename "$0") <num_iters>"
  echo
  echo "Example:"
  echo "  $(basename "$0") 25"
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
state_dir="${ROOT_DIR}/./state"

if [[ "${RALPH_RESET_STATE:-0}" == "1" ]]; then
  rm -rf "${state_dir}"
  echo "State reset: ./state"
fi

mkdir -p "${state_dir}"

lock_dir="${state_dir}/ralph_loop_lock"
if [[ "${RALPH_ALLOW_MULTIPLE:-0}" != "1" ]]; then
  if ! mkdir "${lock_dir}" 2>/dev/null; then
    lock_pid=""
    [[ -f "${lock_dir}/pid" ]] && lock_pid="$(cat "${lock_dir}/pid" 2>/dev/null || true)"
    [[ -z "${lock_pid}" && -f "${state_dir}/ralph_loop_pid.txt" ]] && lock_pid="$(cat "${state_dir}/ralph_loop_pid.txt" 2>/dev/null || true)"

    if [[ "${lock_pid}" =~ ^[0-9]+$ ]] && ! kill -0 "${lock_pid}" 2>/dev/null; then
      echo "WARNING: stale ralph_loop lock detected (pid ${lock_pid} not running); removing ${lock_dir#${ROOT_DIR}/}"
      rm -rf "${lock_dir}"
      mkdir "${lock_dir}" 2>/dev/null || {
        echo "ERROR: failed to reacquire lock after removing stale lock"
        exit 3
      }
    else
      echo "ERROR: ralph_loop already running (lock: ${lock_dir#${ROOT_DIR}/})"
      [[ "${lock_pid}" =~ ^[0-9]+$ ]] && echo "  PID: ${lock_pid}"
      echo "  Reset: ././reset_state.sh --all"
      echo "  Override: RALPH_ALLOW_MULTIPLE=1 ././ralph_loop.sh ${NUM_ITERS}"
      exit 3
    fi
  fi
  echo "$$" > "${lock_dir}/pid"
fi

pid1=""
pid2=""
cleanup() {
  [[ -n "${pid1}" ]] && kill "${pid1}" 2>/dev/null || true
  [[ -n "${pid2}" ]] && kill "${pid2}" 2>/dev/null || true
  [[ "${RALPH_ALLOW_MULTIPLE:-0}" != "1" ]] && rm -rf "${lock_dir}" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

agent1_next="$(cat "${state_dir}/agent_1_next_try.txt" 2>/dev/null || echo "1")"
agent2_next="$(cat "${state_dir}/agent_2_next_try.txt" 2>/dev/null || echo "1")"

agent1_log="${ROOT_DIR}/./_sessions/agent_1_stdout.log"
agent2_log="${ROOT_DIR}/./_sessions/agent_2_stdout.log"
mkdir -p "${ROOT_DIR}/./_sessions"

echo "Starting ralph_loop with 2 agents for ${NUM_ITERS} iterations each"
echo "Sandbox: ${RALPH_SANDBOX_MODE:-workspace-write}"
echo "Next tries: agent1=${agent1_next} agent2=${agent2_next} (reset with RALPH_RESET_STATE=1 or ././reset_state.sh --all)"
echo "Logs:"
echo "  ${agent1_log#${ROOT_DIR}/}"
echo "  ${agent2_log#${ROOT_DIR}/}"

set +e
(
  cd "${ROOT_DIR}" && ././run_agent_loop.sh 1 "${NUM_ITERS}"
) 2>&1 | sed -u 's/^/[agent 1] /' | tee "${agent1_log}" &
pid1=$!

(
  cd "${ROOT_DIR}" && ././run_agent_loop.sh 2 "${NUM_ITERS}"
) 2>&1 | sed -u 's/^/[agent 2] /' | tee "${agent2_log}" &
pid2=$!
set -e

wait "${pid1}"
wait "${pid2}"
