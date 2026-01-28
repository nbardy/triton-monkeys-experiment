#!/usr/bin/env python3
"""
ralph_tui: N-agent dashboard for ralph_loop with Kitty graphics.

Primary data source:
  - triton_attempts/state/agent_{N}_live.jsonl (written by stream_codex_events.py)

Fallback (if live feed missing/empty):
  - triton_attempts/_sessions/agent_{N}_stdout.log (human-readable stream logs)

Navigation:
  - Cmd+Left/Right to rotate through agent pairs (1-2, 2-3, 3-4, ...)
"""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import time
from asyncio import sleep
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    from textual.app import App, ComposeResult
    from textual.containers import Horizontal, Vertical
    from textual.widgets import Footer, Header, Static
except ModuleNotFoundError:  # pragma: no cover
    print("Missing dependency: textual")
    print("Install:")
    print("  uv pip install -r triton_attempts/requirements_tui.txt")
    raise SystemExit(2)

# matplotlib + textual-image for Kitty graphics (pixel-perfect plots)
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from PIL import Image as PILImage
from textual_image.widget import Image as KittyImage


def _now_local() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _one_line(s: str, max_chars: int = 140) -> str:
    t = " ".join((s or "").split())
    if len(t) > max_chars:
        return t[: max_chars - 1] + "…"
    return t


def _tail_lines(path: Path, n: int) -> list[str]:
    try:
        data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
    return data[-n:]


def _render_scatter_plot_image(
    kernel_data: dict[str, list[tuple[int, float]]],
    width_px: int = 900,
    height_px: int = 600,
) -> PILImage.Image:
    """Render scatter plot using matplotlib, return PIL Image for Kitty graphics."""
    if not kernel_data:
        # Return a placeholder image matching expected size
        return PILImage.new('RGB', (width_px, height_px), color='#1e1e1e')

    # Collect all data and filter outliers
    all_y = []
    for data in kernel_data.values():
        all_y.extend([d[1] for d in data])

    if not all_y:
        return PILImage.new('RGB', (100, 50), color='#1e1e1e')

    # IQR outlier filtering
    all_y_sorted = sorted(all_y)
    n = len(all_y_sorted)
    q1 = all_y_sorted[n // 4] if n >= 4 else all_y_sorted[0]
    q3 = all_y_sorted[(3 * n) // 4] if n >= 4 else all_y_sorted[-1]
    iqr = q3 - q1
    y_min = max(0, q1 - 1.5 * iqr)
    y_max = q3 + 1.5 * iqr
    y_min = min(y_min, min(all_y) * 0.95)
    y_max = max(y_max, min(all_y) * 1.3)

    # Create figure with dark background - use higher DPI for crisp rendering
    dpi = 150
    fig, ax = plt.subplots(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    fig.patch.set_facecolor('#1e1e1e')
    ax.set_facecolor('#1e1e1e')

    # Color palette
    colors = ['#4ade80', '#38bdf8', '#f472b6', '#facc15', '#fb923c', '#a78bfa']

    for i, (kernel, data) in enumerate(sorted(kernel_data.items())):
        if not data:
            continue
        x = [d[0] for d in data]
        y = [d[1] for d in data]
        color = colors[i % len(colors)]
        short_name = kernel.replace('_fused', '').replace('rmsnorm_', '')[:12]
        ax.scatter(x, y, c=color, s=60, alpha=0.8, label=short_name)

    ax.set_ylim(y_min, y_max)
    ax.set_xlabel('attempt', color='#aaa', fontsize=11)
    ax.set_ylabel('ms', color='#aaa', fontsize=11)
    ax.set_title('Speed by Attempt (lower=better)', color='#eee', fontsize=13, fontweight='bold')
    ax.tick_params(colors='#888', labelsize=10)
    ax.spines['bottom'].set_color('#555')
    ax.spines['left'].set_color('#555')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.3, color='#444')
    if len(kernel_data) <= 5:  # Show legend if few kernels
        ax.legend(loc='upper right', fontsize=10, facecolor='#2a2a2a', edgecolor='#555', labelcolor='#ddd')

    # Save to PIL Image
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return PILImage.open(buf)


def _parse_csv_rows(path: Path) -> list[dict[str, str]]:
    """Parse CSV into list of dicts."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return []
    if not lines:
        return []
    header = lines[0].split(",")
    rows = []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        parts = ln.split(",")
        if len(parts) >= len(header):
            rows.append(dict(zip(header, parts)))
    return rows


@dataclass
class Action:
    ts: str
    tag: str
    status: str  # "running" | "ok" | "fail"
    summary: str
    exit_code: int | None = None
    seq: int | None = None


@dataclass
class AgentState:
    agent_id: int
    current_try: str = "NA"
    running: bool = False
    actions: deque[Action] = field(default_factory=lambda: deque(maxlen=5))
    messages: deque[str] = field(default_factory=lambda: deque(maxlen=2))
    last_error: str = ""
    _in_flight: dict[int, Action] = field(default_factory=dict)

    def add_message(self, msg: str) -> None:
        msg = (msg or "").strip()
        if not msg:
            return
        msg = msg[:2500]
        if self.messages and self.messages[0] == msg:
            return
        self.messages.appendleft(msg)

    def add_action(self, act: Action) -> None:
        self.actions.appendleft(act)

    def on_event(self, ev: dict[str, Any]) -> None:
        kind = (ev.get("kind") or "").strip()
        try_id = str(ev.get("try_id") or "NA")
        ts = str(ev.get("ts") or "")
        self.current_try = try_id

        if kind == "turn_started":
            self.running = True
            return
        if kind == "turn_completed":
            self.running = False
            return

        if kind == "cmd_start":
            seq = ev.get("seq")
            tag = (ev.get("tag") or "").strip() or "?"
            cmd = _one_line(str(ev.get("cmd") or ""), 200)
            act = Action(ts=ts, tag=tag, status="running", summary=cmd, exit_code=None, seq=seq)
            if isinstance(seq, int):
                self._in_flight[seq] = act
            self.add_action(act)
            return

        if kind == "cmd_end":
            seq = ev.get("seq")
            tag = (ev.get("tag") or "").strip() or "?"
            cmd = _one_line(str(ev.get("cmd") or ""), 200)
            exit_code = ev.get("exit_code")
            status = "ok" if exit_code in (None, 0) else "fail"

            if isinstance(seq, int) and seq in self._in_flight:
                act = self._in_flight.pop(seq)
                act.status = status
                act.exit_code = int(exit_code) if isinstance(exit_code, int) else None
                act.summary = cmd
                return

            self.add_action(
                Action(ts=ts, tag=tag, status=status, summary=cmd, exit_code=int(exit_code) if isinstance(exit_code, int) else None)
            )
            return

        if kind == "file_change_end":
            summary = _one_line(str(ev.get("summary") or ""), 220)
            if summary:
                self.add_action(Action(ts=ts, tag="W", status="ok", summary=f"file_change {summary}"))
            return

        if kind in ("agent_message", "last_message"):
            self.add_message(str(ev.get("text") or ""))
            return

        if kind == "stderr":
            self.last_error = _one_line(str(ev.get("text") or ""), 300)
            return


class FileFollower:
    def __init__(self, path: Path, *, seed_tail_bytes: int = 200_000):
        self.path = path
        self.offset = 0
        self.buf = ""
        self.seed_tail_bytes = seed_tail_bytes
        self._seeded = False

    def _seed(self) -> None:
        if self._seeded:
            return
        self._seeded = True
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return
        self.offset = max(0, size - self.seed_tail_bytes)

    def read_new_lines(self) -> list[str]:
        self._seed()
        try:
            with self.path.open("r", encoding="utf-8", errors="replace") as f:
                f.seek(self.offset)
                chunk = f.read()
                self.offset = f.tell()
        except FileNotFoundError:
            return []

        if not chunk:
            return []

        data = self.buf + chunk
        if not data.endswith("\n"):
            *lines, self.buf = data.split("\n")
        else:
            lines = data.split("\n")
            self.buf = ""
            if lines and lines[-1] == "":
                lines = lines[:-1]
        return lines


class AgentPanel(Static):
    def __init__(self, title: str, agent_state: AgentState):
        super().__init__()
        self.title = title
        self.state = agent_state

    def render_text(self) -> str:
        st = self.state
        status = "[green]RUNNING[/green]" if st.running else "[dim]IDLE[/dim]"
        lines: list[str] = []
        lines.append(f"[bold]{self.title}[/bold]  try={st.current_try}  {status}")
        lines.append("")

        lines.append("[bold]Last 5 actions[/bold]")
        if not st.actions:
            lines.append("  [dim](no events yet)[/dim]")
        for a in list(st.actions):
            if a.status == "running":
                mark = "[yellow]▶[/yellow]"
            elif a.status == "ok":
                mark = "[green]✔[/green]"
            else:
                mark = "[red]✖[/red]"
            ec = "" if a.exit_code is None else f" exit={a.exit_code}"
            lines.append(f"  [{a.tag}] {mark}{ec} {a.summary}")

        lines.append("")
        lines.append("[bold]Last 2 model outputs[/bold]")
        if not st.messages:
            lines.append("  [dim](none)[/dim]")
        for i, m in enumerate(list(st.messages)):
            head = _one_line(m, 420)
            prefix = "  1." if i == 0 else "  2."
            lines.append(f"{prefix} {head}")

        if st.last_error:
            lines.append("")
            lines.append("[bold red]Last stderr[/bold red]")
            lines.append("  " + st.last_error)

        return "\n".join(lines)

    def refresh_content(self) -> None:
        self.update(self.render_text())


class ScatterPlotWidget(Vertical):
    """Scatter plot widget using Kitty graphics via matplotlib."""

    DEFAULT_CSS = """
    ScatterPlotWidget {
        width: 100%;
        height: 100%;
        min-height: 20;
    }
    ScatterPlotWidget KittyImage {
        width: 100%;
        height: 100%;
    }
    """

    def __init__(self):
        super().__init__()
        self.kernel_scatter: dict[str, list[tuple[int, float]]] = {}
        self._kitty_widget: KittyImage | None = None
        self._cell_size: tuple[int, int] | None = None

    def compose(self) -> ComposeResult:
        # Start with a reasonable default
        placeholder = PILImage.new('RGB', (600, 400), color='#1e1e1e')
        self._kitty_widget = KittyImage(placeholder)
        yield self._kitty_widget

    def update_data(self, kernel_scatter: dict[str, list[tuple[int, float]]]) -> None:
        self.kernel_scatter = kernel_scatter
        self.refresh_plot()

    def _get_cell_size_px(self) -> tuple[int, int]:
        """Get actual cell size in pixels from terminal."""
        if self._cell_size is None:
            try:
                from textual_image.renderable.tgp import get_cell_size
                cell = get_cell_size()
                self._cell_size = (cell.width, cell.height)
            except Exception:
                self._cell_size = (10, 20)  # fallback
        return self._cell_size

    def _get_pixel_size(self) -> tuple[int, int]:
        """Get the widget size in pixels based on actual terminal cell dimensions."""
        try:
            # self.size gives (width, height) in terminal cells
            w_cells, h_cells = self.size
            cell_w, cell_h = self._get_cell_size_px()
            # Convert to pixels - use full cell dimensions
            w_px = int(w_cells * cell_w)
            h_px = int(h_cells * cell_h)
            return (w_px, h_px)
        except Exception:
            return (600, 400)  # fallback

    def refresh_plot(self) -> None:
        if self._kitty_widget is None:
            return

        # Get current size in pixels from terminal
        w_px, h_px = self._get_pixel_size()

        if not self.kernel_scatter:
            self._kitty_widget.image = PILImage.new('RGB', (w_px, h_px), color='#1e1e1e')
            return

        pil_img = _render_scatter_plot_image(self.kernel_scatter, width_px=w_px, height_px=h_px)
        self._kitty_widget.image = pil_img


class GlobalPanel(Static):
    def __init__(self, root: Path):
        super().__init__()
        self.root = root
        self.commits: list[str] = []
        self.csv_rows: list[dict[str, str]] = []
        self.kernel_speeds: dict[str, list[float]] = {}  # kernel -> list of speeds
        self.kernel_scatter: dict[str, list[tuple[int, float]]] = {}  # kernel -> [(idx, speed), ...]
        self.status: str = ""

    def poll(self) -> None:
        # Latest 2 commits
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.root), "--no-pager", "log", "-2", "--oneline"],
                text=True,
                capture_output=True,
                check=False,
            )
            out = (proc.stdout or "").strip()
            self.commits = out.splitlines()[:2] if out else []
        except Exception:
            self.commits = []

        # Parse full CSV for sparklines and last 3 rows
        logs = self.root / "triton_attempts" / "logs.csv"
        all_rows = _parse_csv_rows(logs)
        self.csv_rows = all_rows[-3:] if all_rows else []

        # Group speeds by kernel for sparklines AND scatter plot
        self.kernel_speeds = {}
        self.kernel_scatter = {}
        global_idx = 0
        for row in all_rows:
            kernel = row.get("kernel_name", "")
            try:
                speed = float(row.get("speed_ms", "0"))
                if kernel and speed > 0:
                    if kernel not in self.kernel_speeds:
                        self.kernel_speeds[kernel] = []
                        self.kernel_scatter[kernel] = []
                    self.kernel_speeds[kernel].append(speed)
                    self.kernel_scatter[kernel].append((global_idx, speed))
                    global_idx += 1
            except (ValueError, TypeError):
                global_idx += 1  # still increment for failed rows

    def render_text(self) -> str:
        lines: list[str] = []
        lines.append(f"[bold]ralph_tui[/bold]  {self.root}  [dim]{_now_local()}[/dim]")
        if self.status:
            lines.append(f"[yellow]{_one_line(self.status, 520)}[/yellow]")
        lines.append("")

        lines.append("[bold]Latest 2 commits[/bold]")
        if not self.commits:
            lines.append("  [dim](none)[/dim]")
        else:
            for c in self.commits:
                lines.append("  " + c)

        # Speed stats per kernel (plain text, no sparklines)
        lines.append("")
        lines.append("[bold]Speed by kernel[/bold]")
        if not self.kernel_speeds:
            lines.append("  [dim](no data)[/dim]")
        else:
            for kernel, speeds in sorted(self.kernel_speeds.items()):
                best = min(speeds)
                latest = speeds[-1]
                # Color: green if latest is near best, yellow if mid, red if worst
                if latest <= best * 1.05:
                    color = "green"
                elif latest <= best * 1.2:
                    color = "yellow"
                else:
                    color = "red"
                lines.append(f"  {kernel:<24} [{color}]best={best:.4f}  last={latest:.4f}[/{color}]  n={len(speeds)}")

        # Last 3 CSV rows - formatted table (wide)
        lines.append("")
        lines.append("[bold]Last 3 attempts[/bold]")
        if not self.csv_rows:
            lines.append("  [dim](none)[/dim]")
        else:
            # Header - wider columns
            lines.append(f"  {'kernel':<20} {'a':>2} {'try':>3} {'speed':>7}  description")
            lines.append(f"  {'-'*20} {'-'*2} {'-'*3} {'-'*7}  {'-'*70}")
            for row in self.csv_rows:
                kernel = row.get("kernel_name", "?")[:20]
                agent = row.get("agent_id", "?")
                try_id = row.get("try_id", "?")
                speed = row.get("speed_ms", "?")
                desc = row.get("short_description", "")[:80]  # Much wider
                lines.append(f"  {kernel:<20} {agent:>2} {try_id:>3} {speed:>7}  {desc}")

        lines.append("")
        return "\n".join(lines)

    def refresh_content(self) -> None:
        self.update(self.render_text())


class RalphTUI(App):
    BINDINGS = [
        ("q", "kill_and_quit", "Kill+Quit"),
        ("d", "detach", "Detach"),
        ("ctrl+left", "prev_agents", "← Agents"),
        ("ctrl+right", "next_agents", "→ Agents"),
    ]

    CSS = """
    Screen {
      layout: vertical;
    }
    #top-section {
      height: auto;
      min-height: 20;
    }
    #info-panel {
      border: solid gray;
      padding: 1;
      width: 3fr;
    }
    #scatter-plot {
      width: 2fr;
      min-width: 60;
      height: 100%;
      border: solid gray;
      padding: 1;
    }
    #agent-nav {
      height: 1;
      text-align: center;
      background: $surface;
    }
    #agents {
      height: 1fr;
    }
    .agent {
      border: solid gray;
      padding: 1;
      width: 1fr;
    }
    """

    def __init__(self, root: Path):
        super().__init__()
        self.root = root
        state_dir = self.root / "triton_attempts" / "state"
        sessions_dir = self.root / "triton_attempts" / "_sessions"

        # Detect N agents from files (look for agent_*_live.jsonl)
        self.num_agents = self._detect_num_agents(state_dir, sessions_dir)
        self.view_start = 1  # Currently viewing agents [view_start, view_start+1]

        # Create state for all agents
        self.agent_state: dict[int, AgentState] = {}
        self.followers: dict[int, FileFollower] = {}
        self.stdout_followers: dict[int, FileFollower] = {}
        for aid in range(1, self.num_agents + 1):
            self.agent_state[aid] = AgentState(aid)
            self.followers[aid] = FileFollower(state_dir / f"agent_{aid}_live.jsonl")
            self.stdout_followers[aid] = FileFollower(sessions_dir / f"agent_{aid}_stdout.log")

        self.global_panel = GlobalPanel(self.root)
        self.scatter_widget = ScatterPlotWidget()
        self.agent_panels: dict[int, AgentPanel] = {}
        self.nav_label: Static | None = None

    def _detect_num_agents(self, state_dir: Path, sessions_dir: Path) -> int:
        """Detect number of agents from existing files."""
        agents = set()
        # Check state dir for live jsonl files
        if state_dir.exists():
            for f in state_dir.glob("agent_*_live.jsonl"):
                try:
                    n = int(f.name.split("_")[1])
                    agents.add(n)
                except (IndexError, ValueError):
                    pass
        # Check sessions dir for stdout logs
        if sessions_dir.exists():
            for f in sessions_dir.glob("agent_*_stdout.log"):
                try:
                    n = int(f.name.split("_")[1])
                    agents.add(n)
                except (IndexError, ValueError):
                    pass
        # Default to 2 agents if none found
        return max(2, max(agents) if agents else 2)

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Vertical():
            with Horizontal(id="top-section"):
                top = self.global_panel
                top.id = "info-panel"
                yield top
                self.scatter_widget.id = "scatter-plot"
                yield self.scatter_widget
            # Navigation label
            self.nav_label = Static(self._nav_text(), id="agent-nav")
            yield self.nav_label
            with Horizontal(id="agents"):
                # Initially show agents 1 and 2
                for offset in (0, 1):
                    aid = self.view_start + offset
                    if aid <= self.num_agents:
                        panel = AgentPanel(f"AGENT {aid}", self.agent_state[aid])
                    else:
                        panel = AgentPanel(f"AGENT {aid}", AgentState(aid))
                    panel.add_class("agent")
                    panel.id = f"agent-panel-{offset}"
                    self.agent_panels[offset] = panel
                    yield panel
        yield Footer()

    def _nav_text(self) -> str:
        """Navigation text showing current view and arrows."""
        left = "←" if self.view_start > 1 else " "
        right = "→" if self.view_start < self.num_agents - 1 else " "
        return f"{left}  Agents {self.view_start}-{min(self.view_start + 1, self.num_agents)} of {self.num_agents}  {right}  [dim](Ctrl+←/→ to navigate)[/dim]"

    def _refresh_agent_panels(self) -> None:
        """Update agent panels for current view."""
        for offset in (0, 1):
            aid = self.view_start + offset
            panel = self.agent_panels.get(offset)
            if panel:
                if aid <= self.num_agents:
                    panel.title = f"AGENT {aid}"
                    panel.state = self.agent_state[aid]
                else:
                    panel.title = f"AGENT {aid} (N/A)"
                    panel.state = AgentState(aid)
                panel.refresh_content()
        if self.nav_label:
            self.nav_label.update(self._nav_text())

    def action_prev_agents(self) -> None:
        """Navigate to previous agent pair."""
        if self.view_start > 1:
            self.view_start -= 1
            self._refresh_agent_panels()

    def action_next_agents(self) -> None:
        """Navigate to next agent pair."""
        if self.view_start < self.num_agents - 1:
            self.view_start += 1
            self._refresh_agent_panels()

    def on_mount(self) -> None:
        self.set_interval(0.25, self._poll_agents)
        self.set_interval(1.0, self._poll_global)
        self._poll_global()
        self._poll_agents()

    def _read_loop_pid(self) -> int | None:
        state_dir = self.root / "triton_attempts" / "state"
        candidates = [
            state_dir / "ralph_loop_pid.txt",
            state_dir / "ralph_loop_lock" / "pid",
        ]
        for p in candidates:
            try:
                s = p.read_text(encoding="utf-8", errors="replace").strip()
            except FileNotFoundError:
                continue
            if not s.isdigit():
                continue
            pid = int(s)
            if pid <= 1:
                continue
            return pid
        return None

    def _pid_cmdline(self, pid: int) -> str:
        try:
            proc = subprocess.run(
                ["ps", "-p", str(pid), "-o", "command="],
                text=True,
                capture_output=True,
                check=False,
            )
            return (proc.stdout or "").strip()
        except Exception:
            return ""

    def _looks_like_ralph_loop(self, cmdline: str) -> bool:
        if not cmdline:
            return False
        return "ralph_loop.sh" in cmdline or "triton_attempts/ralph_loop.sh" in cmdline

    def _pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # If we can't signal it, treat as alive (but don't try to SIGKILL blindly).
            return True

    def _set_status(self, msg: str) -> None:
        self.global_panel.status = msg
        self.global_panel.refresh_content()

    def _repo_process_pids(self, *, match_any: tuple[str, ...]) -> list[int]:
        """Best-effort scan of local processes for ones clearly associated with this repo."""
        try:
            proc = subprocess.run(
                ["ps", "-ax", "-o", "pid=", "-o", "command="],
                text=True,
                capture_output=True,
                check=False,
            )
        except Exception:
            return []

        root = str(self.root)
        mine = os.getpid()
        out = proc.stdout or ""
        pids: set[int] = set()
        for ln in out.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split(maxsplit=1)
            if len(parts) != 2:
                continue
            pid_s, cmd = parts
            if not pid_s.isdigit():
                continue
            pid = int(pid_s)
            if pid <= 1 or pid == mine:
                continue
            if root not in cmd:
                continue
            if any(s in cmd for s in match_any):
                pids.add(pid)
        return sorted(pids)

    def _kill_pids(self, pids: list[int], sig: int) -> None:
        for pid in pids:
            try:
                os.kill(pid, sig)
            except Exception:
                continue

    def _kill_loop(self) -> None:
        pid = self._read_loop_pid()
        if pid is None:
            return
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except PermissionError:
            return

    async def action_kill_and_quit(self) -> None:
        pid = self._read_loop_pid()
        if pid is None:
            self._set_status("No ralph_loop PID file found; exiting.")
            await sleep(0.2)
            self.exit()
            return

        # If the pid is stale, clean it up and exit (common if the loop crashed or was killed elsewhere).
        if not self._pid_alive(pid):
            # Still proactively kill any in-repo Codex agent processes so they don't keep spending tokens.
            extra = self._repo_process_pids(match_any=("triton_attempts/run_agent_loop.sh", "codex exec"))
            if extra:
                self._set_status(f"Loop pid {pid} is stale; stopping {len(extra)} agent processes…")
                self._kill_pids(extra, signal.SIGTERM)
                await sleep(0.5)
                self._kill_pids(extra, signal.SIGKILL)

            state_dir = self.root / "triton_attempts" / "state"
            lock_dir = state_dir / "ralph_loop_lock"
            pid_file = state_dir / "ralph_loop_pid.txt"
            try:
                if lock_dir.exists():
                    import shutil

                    shutil.rmtree(lock_dir, ignore_errors=True)
            except Exception:
                pass
            try:
                if pid_file.exists() and pid_file.read_text(encoding="utf-8", errors="replace").strip() == str(pid):
                    pid_file.unlink()
            except Exception:
                pass
            self._set_status(f"ralph_loop pid {pid} already stopped; cleaned stale state.")
            await sleep(0.5)
            self.exit()
            return

        cmdline = self._pid_cmdline(pid)
        if not self._looks_like_ralph_loop(cmdline):
            shown = _one_line(cmdline or "(missing cmdline)", 120)
            self._set_status(f"Refusing to kill pid {pid} (doesn't look like ralph_loop): {shown}")
            await sleep(0.8)
            self.exit()
            return

        self._set_status(f"Killing ralph_loop pid {pid}… (and stopping agents)")
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            self._set_status(f"ralph_loop pid {pid} already stopped.")
            await sleep(0.3)
            self.exit()
            return
        except PermissionError:
            self._set_status(f"Permission error sending SIGTERM to pid {pid}.")
            await sleep(1.0)
            self.exit()
            return

        # Stop any in-repo Codex agent processes quickly to avoid token spend.
        extra = self._repo_process_pids(match_any=("triton_attempts/run_agent_loop.sh", "codex exec"))
        if extra:
            self._kill_pids(extra, signal.SIGTERM)

        # Wait for graceful shutdown.
        for _ in range(40):  # ~10s
            if not self._pid_alive(pid):
                break
            await sleep(0.25)

        if self._pid_alive(pid):
            self._set_status(f"pid {pid} still running; sending SIGKILL…")
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
            if extra:
                self._kill_pids(extra, signal.SIGKILL)
            for _ in range(20):  # ~5s
                if not self._pid_alive(pid):
                    break
                await sleep(0.25)

        # Best-effort cleanup of stale lock/pid files once the loop is gone.
        state_dir = self.root / "triton_attempts" / "state"
        lock_dir = state_dir / "ralph_loop_lock"
        pid_file = state_dir / "ralph_loop_pid.txt"
        try:
            if lock_dir.exists() and not self._pid_alive(pid):
                import shutil

                shutil.rmtree(lock_dir, ignore_errors=True)
        except Exception:
            pass
        try:
            if pid_file.exists():
                s = pid_file.read_text(encoding="utf-8", errors="replace").strip()
                if s == str(pid):
                    pid_file.unlink()
        except Exception:
            pass

        if self._pid_alive(pid):
            self._set_status(f"Failed to stop pid {pid}. You may need: ./triton_attempts/reset_state.sh --all")
            await sleep(1.2)
        else:
            self._set_status(f"Stopped ralph_loop pid {pid}.")
            await sleep(0.4)

        self.exit()

    def action_detach(self) -> None:
        self.exit()

    def _poll_global(self) -> None:
        self.global_panel.poll()
        self.global_panel.refresh_content()
        # Update scatter plot with kernel data
        self.scatter_widget.update_data(self.global_panel.kernel_scatter)

    def _poll_agents(self) -> None:
        # Poll ALL agents (not just visible ones) to keep state current
        for aid in range(1, self.num_agents + 1):
            if aid not in self.followers:
                continue
            # Prefer structured live feed; fallback to stdout logs if live feed is missing/empty.
            live = self.followers[aid]
            live_lines = live.read_new_lines()
            if live_lines:
                for ln in live_lines:
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if str(ev.get("agent")) != str(aid):
                        continue
                    self.agent_state[aid].on_event(ev)
            else:
                # Fallback: parse human-readable stream logs.
                for ln in self.stdout_followers[aid].read_new_lines():
                    # Example:
                    # [agent 1] [2026-...][agent 1][try 10] cmd[GPU] ✔ exit=0 ...
                    if "cmd[" in ln and (" ▶ " in ln or " ✔ " in ln):
                        tag = ln.split("cmd[", 1)[1].split("]", 1)[0]
                        status = "running" if " ▶ " in ln else ("ok" if " exit=0 " in ln else "fail")
                        summary = _one_line(ln.split("cmd", 1)[1], 220)
                        self.agent_state[aid].add_action(Action(ts="", tag=tag, status=status, summary=summary))
                    elif "file_change ✔" in ln:
                        self.agent_state[aid].add_action(Action(ts="", tag="W", status="ok", summary=_one_line(ln, 220)))
                    elif "agent_message:" in ln or "last_message:" in ln:
                        # Message body lines come right after; best-effort: store the header line.
                        self.agent_state[aid].add_message(_one_line(ln, 500))

        # Only refresh visible agent panels
        self._refresh_agent_panels()


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    app = RalphTUI(root)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
