#!/usr/bin/env bash
set -euo pipefail

# Append a row to ./logs.csv and create a git commit for the attempt.
#
# Usage:
#   ././commit_attempt.sh <agent_id> <try_id> <kernel_name> <speed_ms> <short_desc> <main_file> <note_file>
#
# Example:
#   ././commit_attempt.sh 1 7 dwconv3x3_backward_reduction 0.812 \
#     "grad_w reduction (no atomics) - total bwd" \
#     ./dwconv3x3_backward_reduction/agent_1_try_7/kernel.py \
#     ./agent_notes/2026-01-22_120102_agent_1.md

AGENT_ID="${1:-}"
TRY_ID="${2:-}"
KERNEL_NAME="${3:-}"
SPEED_MS="${4:-}"
SHORT_DESC="${5:-}"
MAIN_FILE="${6:-}"
NOTE_FILE="${7:-}"

if [[ -z "${AGENT_ID}" || -z "${TRY_ID}" || -z "${KERNEL_NAME}" || -z "${SPEED_MS}" || -z "${SHORT_DESC}" || -z "${MAIN_FILE}" || -z "${NOTE_FILE}" ]]; then
  echo "Usage: $(basename "$0") <agent_id> <try_id> <kernel_name> <speed_ms> <short_desc> <main_file> <note_file>"
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ATTEMPTS_DIR="${ROOT_DIR}/triton_attempts"
STATE_DIR="${ATTEMPTS_DIR}/state"
LOCK_DIR="${STATE_DIR}/git_lock"
LOGS_CSV="${ATTEMPTS_DIR}/logs.csv"
LEARNINGS_MD="${ATTEMPTS_DIR}/TRITON_LEARNINGS.md"

cd "${ROOT_DIR}"
mkdir -p "${STATE_DIR}"

if [[ "${MAIN_FILE}" != ./* || "${NOTE_FILE}" != ./* ]]; then
  echo "ERROR: main_file and note_file must be repo-relative paths under ./."
  echo "  main_file=${MAIN_FILE}"
  echo "  note_file=${NOTE_FILE}"
  exit 2
fi

if [[ ! -f "${MAIN_FILE}" ]]; then
  echo "ERROR: main_file not found: ${MAIN_FILE}"
  exit 2
fi
if [[ ! -f "${NOTE_FILE}" ]]; then
  echo "ERROR: note_file not found: ${NOTE_FILE}"
  exit 2
fi

# Attempt directory: expect .../agent_<id>_try_<try_id>/...
attempt_dir="$(python3 - "$AGENT_ID" "$TRY_ID" "$MAIN_FILE" <<'PY'
import sys
from pathlib import Path

agent_id, try_id, main_file = sys.argv[1], sys.argv[2], Path(sys.argv[3])
tag = f"agent_{agent_id}_try_{try_id}"
parts = main_file.parts
try:
    idx = parts.index(tag)
except ValueError:
    print("", end="")
    raise SystemExit(0)

attempt_dir = Path(*parts[: idx + 1])
print(str(attempt_dir))
PY
)"

if [[ -z "${attempt_dir}" || ! -d "${attempt_dir}" ]]; then
  echo "ERROR: could not infer attempt_dir from main_file (expected .../agent_${AGENT_ID}_try_${TRY_ID}/...)."
  echo "  main_file=${MAIN_FILE}"
  exit 2
fi

timestamp="$(date +"%Y-%m-%d_%H%M%S")"

acquire_lock() {
  local waited=0
  local max_wait=600
  while ! mkdir "${LOCK_DIR}" 2>/dev/null; do
    sleep 2
    waited=$((waited + 2))
    if [[ "${waited}" -ge "${max_wait}" ]]; then
      echo "ERROR: timed out waiting for git lock: ${LOCK_DIR}"
      exit 3
    fi
  done
}

release_lock() {
  rmdir "${LOCK_DIR}" 2>/dev/null || true
}

trap release_lock EXIT
acquire_lock

git_sha="$(git rev-parse --short HEAD 2>/dev/null || echo "")"

if [[ ! -f "${LOGS_CSV}" ]]; then
  echo "timestamp,agent_id,try_id,kernel_name,speed_ms,short_description,main_file,note_file,git_sha" > "${LOGS_CSV}"
fi

python3 - "$LOGS_CSV" "$timestamp" "$AGENT_ID" "$TRY_ID" "$KERNEL_NAME" "$SPEED_MS" "$SHORT_DESC" "$MAIN_FILE" "$NOTE_FILE" "$git_sha" <<'PY'
import csv
import sys
from pathlib import Path

(
    logs_csv,
    timestamp,
    agent_id,
    try_id,
    kernel_name,
    speed_ms,
    short_desc,
    main_file,
    note_file,
    git_sha,
) = sys.argv[1:]

row = {
    "timestamp": timestamp,
    "agent_id": agent_id,
    "try_id": try_id,
    "kernel_name": kernel_name,
    "speed_ms": speed_ms,
    "short_description": short_desc,
    "main_file": main_file,
    "note_file": note_file,
    "git_sha": git_sha,
}

path = Path(logs_csv)
with path.open("a", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=[
            "timestamp",
            "agent_id",
            "try_id",
            "kernel_name",
            "speed_ms",
            "short_description",
            "main_file",
            "note_file",
            "git_sha",
        ],
    )
    w.writerow(row)
PY

# If the attempt note includes a small "Global learnings" section, append it to the shared learnings doc.
# This keeps prompts lean (we only inject the head) while accumulating empirical notes over time.
if [[ -f "${LEARNINGS_MD}" ]]; then
  python3 - "$LEARNINGS_MD" "$NOTE_FILE" "$timestamp" "$AGENT_ID" "$TRY_ID" "$KERNEL_NAME" "$git_sha" <<'PY' || true
import re
import sys
from pathlib import Path

learnings_path = Path(sys.argv[1])
note_path = Path(sys.argv[2])
ts, agent_id, try_id, kernel_name, git_sha = sys.argv[3:]

note = note_path.read_text(encoding="utf-8", errors="replace").splitlines()

header_re = re.compile(r"^##\\s+global\\s+learnings\\b", re.IGNORECASE)
start = None
for i, ln in enumerate(note):
    if header_re.match(ln.strip()):
        start = i + 1
        break
if start is None:
    raise SystemExit(0)

end = len(note)
for j in range(start, len(note)):
    if note[j].startswith("## ") or note[j].startswith("# "):
        end = j
        break

raw = [ln.rstrip() for ln in note[start:end]]
bullets = []
for ln in raw:
    s = ln.strip()
    if not s:
        continue
    if s.startswith(("-", "*")):
        bullets.append("- " + s[1:].strip())
        continue
    m = re.match(r"^\\d+\\.(.*)$", s)
    if m:
        bullets.append("- " + m.group(1).strip())
        continue

if not bullets:
    raise SystemExit(0)

doc = learnings_path.read_text(encoding="utf-8", errors="replace")

attempt_hdr = f"### {ts} agent{agent_id} try{try_id} {kernel_name} ({git_sha})"
if attempt_hdr in doc:
    raise SystemExit(0)

recent_hdr = "## Recent learnings (append-only, auto-populated)"
if recent_hdr not in doc:
    doc = doc.rstrip() + "\\n\\n---\\n\\n" + recent_hdr + "\\n"

doc = doc.rstrip() + "\\n\\n" + attempt_hdr + "\\n" + "\\n".join(bullets) + "\\n"
learnings_path.write_text(doc, encoding="utf-8")
PY
fi

# Stage only allowed paths (attempt dir + note + logs).
git add "${attempt_dir}" "${NOTE_FILE}" "${LOGS_CSV}" "${LEARNINGS_MD}"

msg="triton_attempts: agent${AGENT_ID} try${TRY_ID} ${KERNEL_NAME} (${SPEED_MS} ms)"
# Commit only the attempt artifacts (ignore unrelated staged changes).
git -c commit.gpgsign=false commit --only -m "${msg}" -- "${attempt_dir}" "${NOTE_FILE}" "${LOGS_CSV}" "${LEARNINGS_MD}" >/dev/null

echo "✅ Committed: ${msg}"
