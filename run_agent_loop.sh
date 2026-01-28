#!/usr/bin/env bash
set -euo pipefail

# Usage: run_agent_loop.sh <agent_id> <num_iters> [--backend claude|codex]

AGENT_ID="${1:-}"
NUM_ITERS="${2:-}"
shift 2 || true

# Parse optional flags
BACKEND="${RALPH_BACKEND:-codex}"
while [[ $# -gt 0 ]]; do
  case $1 in
    --backend)
      BACKEND="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

if [[ -z "${AGENT_ID}" || -z "${NUM_ITERS}" ]]; then
  echo "Usage: $(basename "$0") <agent_id> <num_iters> [--backend claude|codex]"
  exit 2
fi

if [[ "${BACKEND}" != "claude" && "${BACKEND}" != "codex" ]]; then
  echo "ERROR: --backend must be 'claude' or 'codex', got '${BACKEND}'"
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_DIR="${ROOT_DIR}/state"
SESSIONS_DIR="${ROOT_DIR}/_sessions"
NOTES_DIR="${ROOT_DIR}/agent_notes"
PROMPT_TEMPLATE="${ROOT_DIR}/config/prompt_template.md"

# Backend-specific defaults
if [[ "${BACKEND}" == "claude" ]]; then
  MODEL="${CLAUDE_MODEL:-opus}"
else
  MODEL="${CODEX_MODEL:-gpt-5.2}"
fi

SLEEP_SECS="${RALPH_SLEEP_SECS:-2}"
SANDBOX_MODE="${RALPH_SANDBOX_MODE:-workspace-write}"
CONTEXT_LINES="${RALPH_CONTEXT_LINES:-120}"
INJECT_CONTEXT="${RALPH_INJECT_CONTEXT:-1}"
REASONING_EFFORT="${RALPH_REASONING_EFFORT:-}"

mkdir -p "${STATE_DIR}" "${SESSIONS_DIR}" "${NOTES_DIR}"

state_file="${STATE_DIR}/agent_${AGENT_ID}_next_try.txt"
if [[ ! -f "${state_file}" ]]; then
  echo "1" > "${state_file}"
fi

for _ in $(seq 1 "${NUM_ITERS}"); do
  ts="$(date +"%Y-%m-%d_%H%M%S")"

  try_id="$(cat "${state_file}")"
  next_try="$((try_id + 1))"
  echo "${next_try}" > "${state_file}"

  note_path="${NOTES_DIR}/${ts}_agent_${AGENT_ID}.md"
  session_dir="${SESSIONS_DIR}/agent_${AGENT_ID}_try_${try_id}_${ts}"
  mkdir -p "${session_dir}"

  prompt_file="${session_dir}/prompt.md"
  events_file="${session_dir}/events.jsonl"
  stderr_file="${session_dir}/stderr.txt"
  stream_file="${session_dir}/stream.txt"
  last_msg_file="${session_dir}/last_message.txt"

  # Ensure artifacts exist even if agent crashes early.
  : > "${stderr_file}"
  : > "${last_msg_file}"

  # Build prompt
  {
    echo "# ralph_loop metadata"
    echo
    echo "- AGENT_ID: ${AGENT_ID}"
    echo "- TRY_ID: ${try_id}"
    echo "- NOTE_PATH: ${note_path#${ROOT_DIR}/}"
    echo "- BACKEND: ${BACKEND}"
    echo
    cat "${PROMPT_TEMPLATE}"

    if [[ "${INJECT_CONTEXT}" == "1" ]]; then
      echo
      echo "## Auto-injected context (skip tool reads unless needed)"

      # Inject files listed in config/context_files.txt (if it exists)
      context_list="${ROOT_DIR}/config/context_files.txt"
      if [[ -f "${context_list}" ]]; then
        while IFS= read -r cfile || [[ -n "${cfile}" ]]; do
          # Skip empty lines and comments
          [[ -z "${cfile}" || "${cfile}" == \#* ]] && continue
          # Resolve relative to ROOT_DIR
          if [[ "${cfile}" != /* ]]; then
            cfile="${ROOT_DIR}/${cfile}"
          fi
          if [[ -f "${cfile}" ]]; then
            echo
            echo "### ${cfile#${ROOT_DIR}/} (head)"
            sed -n "1,${CONTEXT_LINES}p" "${cfile}" 2>/dev/null || true
          fi
        done < "${context_list}"
      fi

      # Always inject learnings if it exists
      echo
      echo "### config/learnings.md (head)"
      sed -n "1,${CONTEXT_LINES}p" "${ROOT_DIR}/config/learnings.md" 2>/dev/null || true
      echo
      echo "### ./logs.csv (tail)"
      tail -n 20 "${ROOT_DIR}/logs.csv" 2>/dev/null || true
      echo
      echo "### ./logs.csv (best per kernel; lower is better)"
      python3 - "${ROOT_DIR}/logs.csv" <<'PY' 2>/dev/null || true
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.exists():
    raise SystemExit(0)

best: dict[str, tuple[float, dict[str, str]]] = {}
with path.open(newline="") as f:
    r = csv.DictReader(f)
    for row in r:
        k = (row.get("kernel_name") or "").strip()
        if not k:
            continue
        try:
            speed = float((row.get("speed_ms") or "").strip())
        except Exception:
            continue
        prev = best.get(k)
        if prev is None or speed < prev[0]:
            best[k] = (speed, row)

for k, (speed, row) in sorted(best.items(), key=lambda kv: kv[1][0]):
    print(f"- {k}: {speed} ms (agent {row.get('agent_id')} try {row.get('try_id')}, {row.get('git_sha')})")
    print(f"  - main: {row.get('main_file')}")
    print(f"  - note: {row.get('note_file')}")
PY
      echo
      echo "### ./agent_notes (latest 2, head)"
      (ls -1t "${NOTES_DIR}"/*.md 2>/dev/null || true) \
        | head -n 2 \
        | while IFS= read -r f; do
            [[ -z "${f}" ]] && continue
            echo
            echo "#### $(basename "${f}")"
            sed -n "1,${CONTEXT_LINES}p" "${f}" 2>/dev/null || true
          done
    fi
  } > "${prompt_file}"

  echo "[${BACKEND}] try ${try_id} @ ${ts} (model=${MODEL})"
  echo "session: ${session_dir#${ROOT_DIR}/}"
  echo "note: ${note_path#${ROOT_DIR}/}"

  set +e

  if [[ "${BACKEND}" == "claude" ]]; then
    # === CLAUDE BACKEND ===
    claude -p \
      --model "${MODEL}" \
      --dangerously-skip-permissions \
      --output-format stream-json \
      < "${prompt_file}" 2> "${stderr_file}" \
      | tee "${events_file}" \
      | python3 -u "${ROOT_DIR}/parse_claude_stream.py" \
      | tee "${stream_file}"
    exit_code="${PIPESTATUS[0]}"

  else
    # === CODEX BACKEND ===
    cmd=(codex exec -m "${MODEL}" -s "${SANDBOX_MODE}" -C "${ROOT_DIR}")
    cmd+=(-c sandbox_workspace_write.network_access=true)
    if [[ -n "${REASONING_EFFORT}" ]]; then
      cmd+=(-c "model_reasoning_effort=\"${REASONING_EFFORT}\"")
    fi
    cmd+=(--add-dir "${ROOT_DIR}")
    cmd+=(--add-dir "${ROOT_DIR}/.git")
    cmd+=(--json -o "${last_msg_file}")

    AGENT_ID="${AGENT_ID}" TRY_ID="${try_id}" NOTE_PATH="${note_path#${ROOT_DIR}/}" \
      "${cmd[@]}" < "${prompt_file}" 2> "${stderr_file}" \
      | tee "${events_file}" \
      | python3 -u "${ROOT_DIR}/stream_codex_events.py" \
          --agent "${AGENT_ID}" \
          --try-id "${try_id}" \
          --note-path "${note_path#${ROOT_DIR}/}" \
          --last-message-path "${last_msg_file}" \
          --stderr-path "${stderr_file}" \
          --live-jsonl "${STATE_DIR}/agent_${AGENT_ID}_live.jsonl" \
      | tee "${stream_file}"
    exit_code="${PIPESTATUS[0]}"
  fi

  set -e

  if [[ ! -f "${note_path}" ]]; then
    {
      echo "# agent ${AGENT_ID} try ${try_id} (failed to write note)"
      echo
      echo "**Date:** ${ts}"
      echo
      echo "${BACKEND} exit code: ${exit_code}"
      echo
      echo "Session: ${session_dir#${ROOT_DIR}/}"
      echo
      echo "The agent did not create the required note at:"
      echo "\`${note_path#${ROOT_DIR}/}\`"
    } > "${note_path}"
  fi

  sleep "${SLEEP_SECS}"
done
