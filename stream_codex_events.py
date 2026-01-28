#!/usr/bin/env python3
"""
Stream Codex `--json` events into a compact, human-readable log.
Clean emoji+color output matching parse_claude_stream.py style.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Solarized Dark color scheme (24-bit true color)
class C:
    BLUE = "\033[38;2;38;139;210m"
    CYAN = "\033[38;2;42;161;152m"
    GREEN = "\033[38;2;133;153;0m"
    YELLOW = "\033[38;2;181;137;0m"
    ORANGE = "\033[38;2;203;75;22m"
    RED = "\033[38;2;220;50;47m"
    DIM = "\033[2m"
    RESET = "\033[0m"


def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _safe_int(x):
    try:
        return int(x)
    except Exception:
        return None


def _truncate(s: str, max_len: int = 60) -> str:
    s = " ".join((s or "").split())
    return s if len(s) <= max_len else s[: max_len - 1] + "…"


def _summarize_output(text: str, max_lines: int = 8) -> str:
    if not text:
        return ""
    lines = text.strip().splitlines()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    head = lines[: max_lines // 2]
    tail = lines[-(max_lines // 2) :]
    return "\n".join(head + ["…"] + tail)


def _cmd_emoji(cmd: str) -> str:
    s = (cmd or "").lower()
    if "modal run" in s or "modal deploy" in s:
        return "🚀"
    if "git commit" in s or "git add" in s or "git push" in s:
        return "📦"
    if "python" in s or "pytest" in s:
        return "🐍"
    if "mkdir" in s or "touch" in s or "cp " in s or "mv " in s:
        return "📁"
    if "rm " in s:
        return "🗑️"
    if "cat " in s or "ls" in s or "find " in s:
        return "👁️"
    return "💻"


def _append_jsonl(path: str, record: dict[str, Any]) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", required=True)
    p.add_argument("--try-id", required=True)
    p.add_argument("--note-path", default="")
    p.add_argument("--last-message-path", default="")
    p.add_argument("--stderr-path", default="")
    p.add_argument("--live-jsonl", default="")
    args = p.parse_args()

    live_path = args.live_jsonl or str(
        Path(__file__).resolve().parent / "state" / f"agent_{args.agent}_live.jsonl"
    )

    def emit(kind: str, **extra: Any) -> None:
        if not live_path:
            return
        rec = {"ts": _now_ts(), "agent": args.agent, "try_id": args.try_id, "kind": kind}
        rec.update(extra)
        try:
            _append_jsonl(live_path, rec)
        except Exception:
            pass

    for raw_line in sys.stdin:
        line = raw_line.rstrip("\n")
        if not line:
            continue

        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            # Non-JSON status line
            print(f"{C.DIM}{line}{C.RESET}", flush=True)
            continue

        typ = ev.get("type", "")

        if typ == "thread.started":
            print(f"🧵 {C.CYAN}thread.started{C.RESET}", flush=True)
            emit("thread_started", thread_id=ev.get("thread_id"))
            continue

        if typ == "turn.started":
            print(f"▶️  {C.CYAN}turn.started{C.RESET}", flush=True)
            emit("turn_started")
            continue

        if typ == "turn.completed":
            usage = ev.get("usage") or {}
            itok = usage.get("input_tokens")
            otok = usage.get("output_tokens")
            ctok = usage.get("cached_input_tokens")
            parts = []
            if itok:
                parts.append(f"in={itok}")
            if ctok:
                parts.append(f"cached={ctok}")
            if otok:
                parts.append(f"out={otok}")
            tok_str = f" {C.DIM}({', '.join(parts)}){C.RESET}" if parts else ""
            print(f"✅ {C.GREEN}turn.completed{C.RESET}{tok_str}", flush=True)
            emit("turn_completed", usage={"input_tokens": itok, "cached_input_tokens": ctok, "output_tokens": otok})
            continue

        if typ in ("item.started", "item.completed"):
            item = ev.get("item") or {}
            itype = item.get("type", "")

            # Command execution
            if itype == "command_execution":
                cmd = _truncate(item.get("command", "").strip(), 80)
                emoji = _cmd_emoji(cmd)
                if typ == "item.started":
                    print(f"{emoji} {C.BLUE}Bash{C.RESET} {C.YELLOW}{cmd}{C.RESET}", flush=True)
                    emit("cmd_start", cmd=cmd)
                else:
                    exit_code = _safe_int(item.get("exit_code"))
                    status = "✔" if exit_code == 0 else f"✘ exit={exit_code}"
                    color = C.GREEN if exit_code == 0 else C.RED
                    print(f"{emoji} {color}{status}{C.RESET} {C.DIM}{cmd}{C.RESET}", flush=True)
                    out = item.get("aggregated_output") or ""
                    if out and (exit_code != 0 or len(out.splitlines()) <= 6):
                        for ln in _summarize_output(out, max_lines=8).splitlines():
                            print(f"   {C.DIM}{ln}{C.RESET}", flush=True)
                    emit("cmd_end", cmd=cmd, exit_code=exit_code)
                continue

            # File changes
            if itype == "file_change":
                if typ == "item.started":
                    print(f"✏️  {C.BLUE}Edit{C.RESET} {C.DIM}starting...{C.RESET}", flush=True)
                    emit("file_change_start")
                else:
                    changes = item.get("changes") or []
                    if changes:
                        files = [os.path.basename(ch.get("path", "")) for ch in changes[:4]]
                        more = f" +{len(changes) - 4}" if len(changes) > 4 else ""
                        print(f"✏️  {C.GREEN}Edit{C.RESET} {C.YELLOW}{', '.join(files)}{more}{C.RESET}", flush=True)
                    else:
                        print(f"✏️  {C.GREEN}Edit{C.RESET} {C.DIM}done{C.RESET}", flush=True)
                    emit("file_change_end")
                continue

            # Apply patch
            if itype == "apply_patch":
                if typ == "item.started":
                    print(f"📝 {C.BLUE}Patch{C.RESET} {C.DIM}applying...{C.RESET}", flush=True)
                else:
                    print(f"📝 {C.GREEN}Patch{C.RESET} {C.DIM}applied{C.RESET}", flush=True)
                emit("apply_patch_end" if typ == "item.completed" else "apply_patch_start")
                continue

            # Agent message
            if itype == "agent_message" and typ == "item.completed":
                text = item.get("text", "").strip()
                if text:
                    print(f"💬 {C.CYAN}Message:{C.RESET}", flush=True)
                    for ln in _summarize_output(text, max_lines=12).splitlines():
                        print(f"   {C.DIM}{ln}{C.RESET}", flush=True)
                    emit("agent_message", text=text[:500])
                continue

            # Reasoning (skip unless env var set)
            if itype == "reasoning":
                if os.environ.get("RALPH_STREAM_REASONING") == "1" and typ == "item.completed":
                    text = item.get("text", "").strip()
                    if text:
                        print(f"🤔 {C.DIM}{_truncate(text, 100)}{C.RESET}", flush=True)
                continue

    # Surface errors/final message at end
    if args.stderr_path and os.path.exists(args.stderr_path):
        try:
            with open(args.stderr_path, "r", encoding="utf-8", errors="replace") as f:
                err = f.read().strip()
            if err:
                print(f"⚠️  {C.RED}stderr:{C.RESET}", flush=True)
                for ln in _summarize_output(err, max_lines=8).splitlines():
                    print(f"   {C.DIM}{ln}{C.RESET}", flush=True)
                emit("stderr", text=err[:500])
        except Exception:
            pass

    if args.last_message_path and os.path.exists(args.last_message_path):
        try:
            with open(args.last_message_path, "r", encoding="utf-8", errors="replace") as f:
                msg = f.read().strip()
            if msg:
                print(f"📨 {C.CYAN}Final message:{C.RESET}", flush=True)
                for ln in _summarize_output(msg, max_lines=12).splitlines():
                    print(f"   {C.DIM}{ln}{C.RESET}", flush=True)
                emit("last_message", text=msg[:500])
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
