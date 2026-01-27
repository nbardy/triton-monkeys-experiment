#!/usr/bin/env python3
"""
Stream Codex `--json` events into a compact, human-readable log.

This is meant to be used inside ralph_loop so you can see agents making progress
in real time without dumping giant JSON blobs to the terminal.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_int(x):
    try:
        return int(x)
    except Exception:
        return None


def _summarize_output(text: str, max_lines: int = 12, max_chars: int = 1200) -> str:
    if not text:
        return ""
    lines = text.splitlines()
    if len(lines) <= max_lines and len(text) <= max_chars:
        return "\n".join(lines)
    head = lines[: max_lines // 2]
    tail = lines[-(max_lines // 2) :]
    summary = "\n".join(head + ["… (truncated) …"] + tail)
    if len(summary) > max_chars:
        summary = summary[: max_chars - 30] + "\n… (truncated bytes) …"
    return summary


def _one_line(text: str, max_chars: int = 400) -> str:
    s = " ".join((text or "").split())
    if len(s) > max_chars:
        return s[: max_chars - 1] + "…"
    return s


_WRITE_RE = re.compile(r"(>>|[^<]>[^>])")


def _cmd_tag(cmd: str) -> str:
    s = (cmd or "").lower()
    if "modal run" in s or "modal deploy" in s or "modal shell" in s:
        return "GPU"
    if "git commit" in s or "git add" in s:
        return "GIT"
    if (
        _WRITE_RE.search(s)
        or "apply_patch" in s
        or "mkdir " in s
        or " mv " in s
        or " cp " in s
        or " rm " in s
        or "touch " in s
        or "chmod " in s
        or "./triton_attempts/commit_attempt.sh" in s
        or "./triton_attempts/new_attempt.sh" in s
    ):
        return "W"
    if " sed -n " in s or " rg " in s or " find " in s or " ls" in s or " cat " in s:
        return "R"
    return ""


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
    p.add_argument(
        "--live-jsonl",
        default="",
        help="Optional path to append a structured NDJSON feed for a TUI.",
    )
    args = p.parse_args()

    show_reasoning = os.environ.get("RALPH_STREAM_REASONING", "0") == "1"
    live_path = args.live_jsonl
    if not live_path:
        # Default to the repo's triton_attempts/state so the TUI can attach even if
        # run_agent_loop.sh wasn't updated/restarted.
        live_path = str(Path(__file__).resolve().parent / "state" / f"agent_{args.agent}_live.jsonl")

    cmd_seq = 0
    cmd_stack: list[int] = []

    def emit(kind: str, **extra: Any) -> None:
        if not live_path:
            return
        rec: dict[str, Any] = {
            "ts": _now_ts(),
            "agent": args.agent,
            "try_id": args.try_id,
            "kind": kind,
        }
        rec.update(extra)
        try:
            _append_jsonl(live_path, rec)
        except Exception:
            # Never break the stream printer because the TUI feed failed.
            pass

    def prefix() -> str:
        return f"[{_now_ts()}][agent {args.agent}][try {args.try_id}] "

    for raw_line in sys.stdin:
        line = raw_line.rstrip("\n")
        if not line:
            continue

        # Codex sometimes prints non-JSON status lines; keep them visible.
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            print(prefix() + line, flush=True)
            continue

        typ = ev.get("type", "")
        if typ == "thread.started":
            print(prefix() + f"thread.started id={ev.get('thread_id')}", flush=True)
            emit("thread_started", thread_id=ev.get("thread_id"))
            continue
        if typ == "turn.started":
            print(prefix() + "turn.started", flush=True)
            emit("turn_started")
            continue
        if typ == "turn.completed":
            usage = ev.get("usage") or {}
            itok = usage.get("input_tokens")
            otok = usage.get("output_tokens")
            ctok = usage.get("cached_input_tokens")
            extra = []
            if itok is not None:
                extra.append(f"in={itok}")
            if ctok is not None:
                extra.append(f"cached_in={ctok}")
            if otok is not None:
                extra.append(f"out={otok}")
            print(prefix() + "turn.completed" + (f" ({', '.join(extra)})" if extra else ""), flush=True)
            emit(
                "turn_completed",
                usage={
                    "input_tokens": itok,
                    "cached_input_tokens": ctok,
                    "output_tokens": otok,
                },
            )
            continue

        if typ in ("item.started", "item.completed"):
            item = ev.get("item") or {}
            itype = item.get("type", "")

            # Tool calls (shell commands)
            if itype == "command_execution":
                cmd = _one_line(item.get("command", "").strip(), max_chars=800)
                tag = _cmd_tag(cmd)
                tag_str = f"[{tag}]" if tag else ""
                if typ == "item.started":
                    cmd_seq += 1
                    cmd_stack.append(cmd_seq)
                    print(prefix() + f"cmd{tag_str} ▶ {cmd}", flush=True)
                    emit("cmd_start", seq=cmd_seq, tag=tag, cmd=cmd)
                else:
                    seq = cmd_stack.pop() if cmd_stack else None
                    exit_code = item.get("exit_code")
                    exit_code_int = _safe_int(exit_code)
                    ec_str = str(exit_code_int) if exit_code_int is not None else str(exit_code)
                    print(prefix() + f"cmd{tag_str} ✔ exit={ec_str} {cmd}", flush=True)
                    out = item.get("aggregated_output") or ""
                    if out:
                        out_lines = out.count("\n") + 1
                        out_bytes = len(out.encode("utf-8", errors="ignore"))
                        print(
                            prefix()
                            + f"cmd output: {out_lines} lines ({out_bytes} bytes) [saved in events.jsonl]",
                            flush=True,
                        )
                        # If output is small, show it inline (helps with commands like new_attempt.sh
                        # that print the created path).
                        show_inline = out_lines <= 12 and out_bytes <= 1200

                        # If command failed, show a small snippet inline so failures are debuggable
                        # without opening the JSONL file.
                        show_snippet = exit_code_int not in (None, 0)

                        if show_inline or show_snippet:
                            snippet = out.rstrip()
                            if not show_inline:
                                snippet = _summarize_output(out, max_lines=16, max_chars=1400)
                            if snippet:
                                print(prefix() + "cmd output (snippet):", flush=True)
                                for ln in snippet.splitlines():
                                    print(prefix() + "  " + ln, flush=True)
                    emit(
                        "cmd_end",
                        seq=seq,
                        tag=tag,
                        cmd=cmd,
                        exit_code=exit_code_int,
                    )
                continue

            # Patch application
            if itype == "apply_patch":
                if typ == "item.started":
                    print(prefix() + "apply_patch ▶", flush=True)
                    emit("apply_patch_start")
                else:
                    print(prefix() + "apply_patch ✔", flush=True)
                    emit("apply_patch_end")
                continue

            # Newer Codex emits file changes as structured events (instead of apply_patch).
            if itype == "file_change":
                if typ == "item.started":
                    print(prefix() + "file_change ▶", flush=True)
                    emit("file_change_start")
                else:
                    changes = item.get("changes") or []
                    if not changes:
                        print(prefix() + "file_change ✔", flush=True)
                        emit("file_change_end", summary="")
                    else:
                        rendered = []
                        for ch in changes[:8]:
                            path = (ch.get("path") or "").strip()
                            kind = (ch.get("kind") or "").strip()
                            if path.startswith(os.getcwd() + os.sep):
                                path = path[len(os.getcwd() + os.sep) :]
                            rendered.append(f"{kind}:{path}" if kind else path)
                        more = "" if len(changes) <= 8 else f" (+{len(changes) - 8} more)"
                        print(prefix() + "file_change ✔ " + ", ".join(rendered) + more, flush=True)
                        emit(
                            "file_change_end",
                            summary=", ".join(rendered) + more,
                        )
                continue

            # Agent message (final textual output for the run)
            if itype == "agent_message" and typ == "item.completed":
                text = item.get("text", "").rstrip()
                if text:
                    # Keep messages readable but not enormous.
                    msg = _summarize_output(text, max_lines=20, max_chars=2400)
                    print(prefix() + "agent_message:", flush=True)
                    for ln in msg.splitlines():
                        print(prefix() + "  " + ln, flush=True)
                    emit("agent_message", text=msg)
                continue

            # Reasoning is noisy; ignore by default.
            if itype == "reasoning":
                if show_reasoning and typ == "item.completed":
                    text = item.get("text", "").strip()
                    if text:
                        print(prefix() + "thought: " + _one_line(text, max_chars=500), flush=True)
                continue

            # Anything else: keep a minimal breadcrumb.
            if typ == "item.completed" and itype:
                print(prefix() + f"item.completed type={itype}", flush=True)
                emit("item_completed", item_type=itype)
                continue

    # After the JSONL stream ends, surface the agent's final message (written by codex exec -o)
    # so you can see what it decided without opening files.
    if args.stderr_path:
        try:
            if os.path.exists(args.stderr_path):
                with open(args.stderr_path, "r", encoding="utf-8", errors="replace") as f:
                    err = f.read().rstrip()
                if err:
                    print(prefix() + "stderr:", flush=True)
                    for ln in _summarize_output(err, max_lines=20, max_chars=2000).splitlines():
                        print(prefix() + "  " + ln, flush=True)
                    emit("stderr", text=_summarize_output(err, max_lines=20, max_chars=2000))
        except Exception:
            pass

    if args.last_message_path:
        try:
            if os.path.exists(args.last_message_path):
                with open(args.last_message_path, "r", encoding="utf-8", errors="replace") as f:
                    msg = f.read().rstrip()
                if msg:
                    print(prefix() + "last_message:", flush=True)
                    for ln in _summarize_output(msg, max_lines=28, max_chars=3200).splitlines():
                        print(prefix() + "  " + ln, flush=True)
                    emit("last_message", text=_summarize_output(msg, max_lines=28, max_chars=3200))
        except Exception:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
