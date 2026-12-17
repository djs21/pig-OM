"""Extract git commits from bash tool calls for the [Commits] section."""
from __future__ import annotations

import re
from typing import Any

from .content import with_nested_calls
from .shell import in_heredoc_data

COMMIT_MSG_RE = re.compile(
    r"""git\s+commit[^\n]*?\s-[A-Za-z]*m\s+(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'|\$?'((?:[^'\\]|\\.)*)')"""
)
STDIN_HEREDOC_COMMIT_RE = re.compile(
    r"""git\s+commit[^\n]*?(?:\s-[A-Za-z]*F|\s--file)(?:\s+|=)-(?=\s)[^\n]*?<<-?\s*(?:'([^']+)'|"([^"]+)"|([A-Za-z_]\w*))[^\n]*(?:\r?\n|\\n)"""
)
HEREDOC_COMMIT_CMD_RE = re.compile(
    r"""^git\s+commit[^\n"'&;|]*?\s-[A-Za-z]*m\s+"\$\(cat\s+<<-?\s*(?:'([^']+)'|"([^"]+)"|([A-Za-z_]\w*))(?:\r?\n|\\n)"""
)
HASH_SUBJECT_LINE_RE = re.compile(
    r"(?:\[\S+\s+([0-9a-f]{7,12})\]|^\s*(?:ok\s+(?:✓\s+)?)?([0-9a-f]{7,12})(?:\s+\([^)]*\))?)\s+(.*)"
)
BRACKET_HASH_RE = re.compile(r"\[(?:detached HEAD|\S+)(?: \(root-commit\))? ([0-9a-f]{7,12})\]")
HASH_RANGE_RE = re.compile(r"\b([0-9a-f]{7,12})\.\.([0-9a-f]{7,12})\b")
BARE_HASH_LINE_RE = re.compile(r"^\s*(?:ok\s+)?([0-9a-f]{7,12})\s*$", re.MULTILINE)
COMMIT_START_RE = re.compile(r"\bgit\s+commit\b")


def _clean_message(message: str) -> str:
    return message.replace('\\"', '"').replace("\\'", "'").strip()


def _lines_of(text: str) -> list[str]:
    return re.split(r"\\n|\n", text)


def _first_line_of(text: str) -> str:
    lines = _lines_of(text)
    return (lines[0] if lines else "").strip()


def _first_heredoc_body_line(rest: str, delimiter: str) -> str:
    for line in _lines_of(rest):
        trimmed = line.lstrip("\t").strip()
        if trimmed == delimiter:
            break
        if trimmed:
            return trimmed
    return ""


def _subject_from_heredoc_cmd(command: str) -> str | None:
    match = HEREDOC_COMMIT_CMD_RE.search(command)
    if not match:
        return None
    delimiter = match.group(1) or match.group(2) or match.group(3) or ""
    return _clean_message(_first_heredoc_body_line(command[match.end():], delimiter))


def _subject_from_stdin_heredoc(command: str) -> str | None:
    match = STDIN_HEREDOC_COMMIT_RE.search(command)
    if not match:
        return None
    delimiter = match.group(1) or match.group(2) or match.group(3) or ""
    return _clean_message(_first_heredoc_body_line(command[match.end():], delimiter))


def _commit_segments(command: str) -> list[str]:
    starts: list[int] = []
    is_data = in_heredoc_data(command)
    for match in COMMIT_START_RE.finditer(command):
        pos = match.start()
        if is_data(pos):
            continue
        prefix = command[:pos]
        if not starts or re.search(r"(?:^|[;&|(\n])\s*$", prefix):
            starts.append(pos)
    return [command[at : starts[i + 1]] if i + 1 < len(starts) else command[at:] for i, at in enumerate(starts)]


def _subject_of(segment: str) -> str:
    is_data = in_heredoc_data(segment)
    match = next((m for m in COMMIT_MSG_RE.finditer(segment) if not is_data(m.start())), None)
    if not match:
        return _subject_from_stdin_heredoc(segment) or ""
    group = match.group(1) if match.group(1) is not None else (match.group(2) if match.group(2) is not None else match.group(3) or "")
    heredoc = _subject_from_heredoc_cmd(segment[match.start():]) if match.group(1) is not None and group.startswith("$(cat <<") else None
    message = heredoc if heredoc is not None else _first_line_of(_clean_message(group))
    if heredoc is None and message.startswith("$(cat <<"):
        return ""
    return message


def _hash_for_subject(results: list[str], message: str, cut_short: bool = False) -> str | None:
    for text in results:
        for line in text.split("\n"):
            match = HASH_SUBJECT_LINE_RE.search(line)
            if not match:
                continue
            shown = (match.group(3) or "").strip()
            if shown == message:
                return match.group(1) or match.group(2)
            start = re.sub(r"(?:\.\.\.|…)$", "", shown).strip()
            if cut_short and start and message.startswith(start):
                return match.group(1) or match.group(2)
    return None


def _hash_from_results(results: list[str], message: str) -> str | None:
    for text in results:
        hash_value = _hash_for_subject([text], message, cut_short=True)
        if hash_value:
            return hash_value
        match = BRACKET_HASH_RE.search(text)
        if match:
            return match.group(1)
        match = HASH_RANGE_RE.search(text)
        if match:
            return match.group(2)
        match = BARE_HASH_LINE_RE.search(text)
        if match:
            return match.group(1)
    return None


def extract_commits(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    commits: list[dict[str, Any]] = []
    expanded = with_nested_calls(blocks)
    for index, block in enumerate(expanded):
        if block.get("kind") != "tool_call" or str(block.get("name") or "").lower() != "bash":
            continue
        command = (block.get("args") or {}).get("command")
        if not isinstance(command, str):
            command = ""
        segments = _commit_segments(command)
        if not segments:
            continue
        results: list[str] = []
        for later in range(index + 1, min(len(expanded), index + 3)):
            if expanded[later].get("kind") == "tool_result":
                results.append(expanded[later].get("text") or "")
        for segment in segments:
            message = _subject_of(segment)
            if not message:
                continue
            hash_value = _hash_from_results(results, message) if len(segments) == 1 else _hash_for_subject(results, message)
            duplicate = next(
                (c for c in commits if c["message"] == message and (not c.get("hash") or not hash_value or c["hash"] == hash_value)),
                None,
            )
            if duplicate is None:
                commits.append({"hash": hash_value, "message": message})
            elif hash_value and not duplicate.get("hash"):
                duplicate["hash"] = hash_value
    return commits


def format_commits(commits: list[dict[str, Any]], limit: int = 8) -> list[str]:
    lines: list[str] = []
    for commit in commits[-limit:]:
        prefix = f"{commit['hash']}: " if commit.get("hash") else ""
        lines.append(f"{prefix}{commit['message']}")
    return lines
