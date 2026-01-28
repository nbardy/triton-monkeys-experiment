#!/usr/bin/env python3
"""
Minimal, clean parser for Claude stream-json output.
Solarized colors, zero noise, focused on actual work.

Features:
- Detects <AGENT_TERMINATE> signal for graceful loop exit
- Creates /tmp/ralph_terminate_<ppid> flag file when termination detected
"""

import json
import os
import sys

# Termination flag file (uses parent PID so run_color.sh can find it)
TERMINATE_FLAG = f"/tmp/ralph_terminate_{os.getppid()}"

# Solarized Dark color scheme (24-bit true color)
class Colors:
    BLUE = "\033[38;2;38;139;210m"     # Tool names
    CYAN = "\033[38;2;42;161;152m"     # Parameter keys
    GREEN = "\033[38;2;133;153;0m"     # Emphasis
    YELLOW = "\033[38;2;181;137;0m"    # Values (file paths, commands)
    ORANGE = "\033[38;2;203;75;22m"    # Tool icons
    BASE1 = "\033[38;2;147;161;161m"   # Dim text (descriptions)
    DIM = "\033[2m"                    # Dim
    RESET = "\033[0m"

def show_termination_box():
    """Display a nice box when agent signals completion."""
    print("")
    print(f"  {Colors.GREEN}┌─────────────────────────────────────────────────────┐{Colors.RESET}")
    print(f"  {Colors.GREEN}│                                                     │{Colors.RESET}")
    print(f"  {Colors.GREEN}│   Agent signaled completion - stopping loop         │{Colors.RESET}")
    print(f"  {Colors.GREEN}│                                                     │{Colors.RESET}")
    print(f"  {Colors.GREEN}│   Project complete! All tasks done.                 │{Colors.RESET}")
    print(f"  {Colors.GREEN}│                                                     │{Colors.RESET}")
    print(f"  {Colors.GREEN}└─────────────────────────────────────────────────────┘{Colors.RESET}")
    print("")

def check_for_termination(text):
    """Check if text contains the termination signal."""
    if "<AGENT_TERMINATE>" in text:
        # Create flag file for run_color.sh to detect
        with open(TERMINATE_FLAG, 'w') as f:
            f.write("terminated")
        show_termination_box()
        return True
    return False

def truncate(s, max_len=40):
    """Truncate string with ellipsis if too long."""
    if len(s) <= max_len:
        return s
    return s[:max_len-3] + "..."

def count_lines(s):
    """Count newlines in a string."""
    return s.count('\n') + 1 if s else 0

def show_tool(name, inputs):
    """Display a tool call on a single compact line with tool-specific emoji."""
    if not isinstance(inputs, dict):
        inputs = {}

    # Tool-specific emojis
    EMOJI = {
        "Read": "📖",
        "Edit": "✏️",
        "Write": "📝",
        "Bash": "💻",
        "Glob": "🔍",
        "Grep": "🔎",
        "TodoWrite": "📋",
        "Task": "🤖",
        "LSP": "🔗",
        "WebFetch": "🌐",
        "WebSearch": "🔍",
    }
    emoji = EMOJI.get(name, "🔧")

    # File-based tools: Read, Edit, Write
    if name == "Read":
        file_path = inputs.get("file_path", "")
        filename = os.path.basename(file_path)
        print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}Read{Colors.RESET} {Colors.YELLOW}{filename}{Colors.RESET}")
        return

    if name == "Edit":
        file_path = inputs.get("file_path", "")
        filename = os.path.basename(file_path)
        old_str = inputs.get("old_string", "")
        new_str = inputs.get("new_string", "")
        old_lines = count_lines(old_str)
        new_lines = count_lines(new_str)
        diff = new_lines - old_lines
        diff_str = f"+{diff}" if diff >= 0 else str(diff)
        print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}Edit{Colors.RESET} {Colors.YELLOW}{filename}{Colors.RESET} {Colors.DIM}({diff_str} lines){Colors.RESET}")
        return

    if name == "Write":
        file_path = inputs.get("file_path", "")
        filename = os.path.basename(file_path)
        content = inputs.get("content", "")
        lines = count_lines(content)
        print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}Write{Colors.RESET} {Colors.YELLOW}{filename}{Colors.RESET} {Colors.DIM}({lines} lines){Colors.RESET}")
        return

    # Bash: show command and optional description
    if name == "Bash":
        cmd = inputs.get("command", "")
        desc = inputs.get("description", "")
        cmd_short = truncate(cmd, 50)
        if desc:
            desc_short = truncate(desc, 30)
            print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}Bash{Colors.RESET}: {Colors.YELLOW}{cmd_short}{Colors.RESET} {Colors.DIM}({desc_short}){Colors.RESET}")
        else:
            print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}Bash{Colors.RESET}: {Colors.YELLOW}{cmd_short}{Colors.RESET}")
        return

    # Glob: show pattern
    if name == "Glob":
        pattern = inputs.get("pattern", "")
        path = inputs.get("path", "")
        if path:
            print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}Glob{Colors.RESET} {Colors.YELLOW}{pattern}{Colors.RESET} {Colors.DIM}in {truncate(path, 30)}{Colors.RESET}")
        else:
            print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}Glob{Colors.RESET} {Colors.YELLOW}{pattern}{Colors.RESET}")
        return

    # Grep: show pattern
    if name == "Grep":
        pattern = inputs.get("pattern", "")
        path = inputs.get("path", "")
        if path:
            print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}Grep{Colors.RESET} {Colors.YELLOW}{truncate(pattern, 40)}{Colors.RESET} {Colors.DIM}in {truncate(path, 30)}{Colors.RESET}")
        else:
            print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}Grep{Colors.RESET} {Colors.YELLOW}{truncate(pattern, 40)}{Colors.RESET}")
        return

    # TodoWrite: count todos
    if name == "TodoWrite":
        todos = inputs.get("todos", [])
        count = len(todos) if isinstance(todos, list) else 0
        print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}TodoWrite{Colors.RESET} {Colors.DIM}({count} items){Colors.RESET}")
        return

    # LSP: show operation and file
    if name == "LSP":
        op = inputs.get("operation", "")
        file_path = inputs.get("filePath", "")
        filename = os.path.basename(file_path) if file_path else ""
        line = inputs.get("line", "")
        print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}LSP{Colors.RESET} {Colors.CYAN}{op}{Colors.RESET} {Colors.YELLOW}{filename}:{line}{Colors.RESET}")
        return

    # WebFetch/WebSearch: show URL or query
    if name == "WebFetch":
        url = inputs.get("url", "")
        print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}WebFetch{Colors.RESET} {Colors.YELLOW}{truncate(url, 60)}{Colors.RESET}")
        return

    if name == "WebSearch":
        query = inputs.get("query", "")
        print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}WebSearch{Colors.RESET} {Colors.YELLOW}{truncate(query, 50)}{Colors.RESET}")
        return

    # Fallback: just show tool name and first key parameter
    if inputs:
        first_key = next(iter(inputs))
        first_val = inputs[first_key]
        if isinstance(first_val, str):
            print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}{name}{Colors.RESET} {Colors.DIM}{first_key}:{Colors.RESET} {Colors.YELLOW}{truncate(first_val, 50)}{Colors.RESET}")
        else:
            print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}{name}{Colors.RESET}")
    else:
        print(f"{Colors.ORANGE}{emoji}{Colors.RESET} {Colors.BLUE}{name}{Colors.RESET}")

def parse_stream(file_obj):
    """Parse stream-json and output minimally."""
    current_block_type = None
    accumulated_text = ""  # Track text output to prevent duplicates

    for line in file_obj:
        line = line.strip()
        if not line:
            continue

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        # Unwrap stream_event wrapper
        if obj.get("type") == "stream_event":
            obj = obj.get("event", {})

        msg_type = obj.get("type")

        # Skip noise
        if msg_type in ("system", "result", "message_start", "message_stop"):
            continue

        # Full assistant messages with tool blocks
        if msg_type == "assistant":
            message = obj.get("message", {})
            content = message.get("content", [])

            for block in content:
                if block.get("type") == "text":
                    text = block.get("text", "")
                    # Only print if not already streamed (check against accumulated)
                    if text and text != accumulated_text:
                        print(f"{Colors.BASE1}{text}{Colors.RESET}")
                        check_for_termination(text)
                elif block.get("type") == "tool_use":
                    tool_name = block.get("name")
                    tool_input = block.get("input", {})
                    show_tool(tool_name, tool_input)

            continue

        # Streaming content blocks
        if msg_type == "content_block_start":
            block = obj.get("content_block", {})
            current_block_type = block.get("type")

        elif msg_type == "content_block_delta":
            delta = obj.get("delta", {})
            delta_type = delta.get("type")

            if delta_type == "thinking_delta":
                text = delta.get("thinking", "")
                sys.stdout.write(f"{Colors.DIM}{text}{Colors.RESET}")
                sys.stdout.flush()
            elif delta_type == "text_delta":
                text = delta.get("text", "")
                # Skip if this text is a duplicate (complete text re-sent after streaming)
                # Check if we already have this exact text or if it's contained in what we accumulated
                if text and accumulated_text and (text in accumulated_text or accumulated_text.endswith(text)):
                    continue
                sys.stdout.write(f"{Colors.BASE1}{text}{Colors.RESET}")
                sys.stdout.flush()
                accumulated_text += text

        elif msg_type == "content_block_stop":
            if current_block_type in ("thinking", "text"):
                print(f"{Colors.RESET}")
            # Check for termination signal in the accumulated text
            if current_block_type == "text" and accumulated_text:
                check_for_termination(accumulated_text)
            current_block_type = None
            accumulated_text = ""  # Reset for next block

if __name__ == "__main__":
    try:
        parse_stream(sys.stdin)
    except KeyboardInterrupt:
        print(f"\n{Colors.RESET}")
        sys.exit(1)
