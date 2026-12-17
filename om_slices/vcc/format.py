"""Summary formatting helpers and section rendering for VCC."""
from __future__ import annotations

import re
from typing import Any

FILES_PER_CATEGORY = 10
BRIEF_MAX_LINES = 120
TUI_SAFE_LINE_CHARS = 120

RECALL_NOTE = (
    "Use `recall` to search for prior work, decisions, and context from before this summary "
    "(query, range:[from, to], expand:[N], mode:'touched', or a memory id). Do not redo work already completed."
)


def cap_items(items: list[str], limit: int, join_with: str) -> str:
    if len(items) <= limit:
        return join_with.join(items)
    return f"(+{len(items) - limit} earlier) " + join_with.join(items[-limit:])


def strip_cap_marker(text: str) -> str:
    text = re.sub(r"^\s*\(\+\d+ earlier\)\s*", "", text)
    return re.sub(r"\s*\(\+\d+ (?:more|earlier)\)\s*$", "", text)


def _wrap_line(line: str, max_chars: int) -> list[str]:
    if len(line) <= max_chars:
        return [line]
    match = re.match(r"^\s*(?:[-*]\s+|\d+\.\s+)?", line)
    indent = match.group(0) if match else ""
    continuation = " " * min(len(indent), 8) if indent else ""
    wrapped: list[str] = []
    remaining = line
    prefix = ""
    while len(prefix) + len(remaining) > max_chars:
        available = max(20, max_chars - len(prefix))
        split_at = remaining.rfind(" ", 0, available)
        if split_at < int(available * 0.5):
            split_at = available
        wrapped.append(prefix + remaining[:split_at].rstrip())
        remaining = remaining[split_at:].lstrip()
        prefix = continuation
    if remaining:
        wrapped.append(prefix + remaining)
    return wrapped


def wrap_long_lines(text: str, max_chars: int = TUI_SAFE_LINE_CHARS) -> str:
    return "\n".join(line for source in text.split("\n") for line in _wrap_line(source, max_chars))


def cap_brief(text: str) -> str:
    lines = text.split("\n")
    if len(lines) <= BRIEF_MAX_LINES:
        return text
    omitted = len(lines) - BRIEF_MAX_LINES
    kept = lines[-BRIEF_MAX_LINES:]
    first_header = next((i for i, line in enumerate(kept) if re.match(r"^\[.+\]$", line)), -1)
    clean = kept[first_header:] if first_header > 0 else kept
    return f"...({omitted} earlier lines omitted)\n\n" + "\n".join(clean)


def _section(title: str, items: list[str]) -> str:
    if not items:
        return ""
    return f"[{title}]\n" + "\n".join(f"- {item}" for item in items)


def format_summary(data: dict[str, Any], *, cap_brief_transcript: bool = True) -> str:
    header_parts = [
        _section("Files And Changes", data.get("filesAndChanges") or []),
        _section("Commits", data.get("commits") or []),
        _section("Tracked Commands", data.get("trackedCommands") or []),
        _section("User Messages", data.get("userMessages") or []),
    ]
    header_parts = [part for part in header_parts if part]
    parts: list[str] = []
    if header_parts:
        parts.append("\n\n".join(header_parts))
    brief = data.get("briefTranscript") or ""
    if brief:
        parts.append(cap_brief(brief) if cap_brief_transcript else brief)
    if not parts:
        return ""
    return wrap_long_lines("\n\n---\n\n".join(parts))
