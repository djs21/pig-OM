"""Extract files and user messages from normalized VCC blocks."""
from __future__ import annotations

import re
from typing import Any

from om_kernel.text import clip, word_count

from .content import SKILL_BLOCK_RE, extract_paths, with_nested_calls

FILE_READ_TOOLS = {"read", "read_file", "view"}
FILE_WRITE_TOOLS = {"edit", "write", "edit_file", "write_file", "multiedit", "quick_edit", "target_edit", "apply_patch"}
FILE_CREATE_TOOLS = {"write", "write_file"}

USER_MESSAGE_CHARS = 300
USER_MESSAGES_KEPT = 15


def _longest_common_dir_prefix(paths: list[str]) -> str:
    absolute = [path for path in paths if path.startswith("/")]
    if len(absolute) < 2:
        return ""
    split = [path.split("/") for path in absolute]
    minimum = min(len(parts) for parts in split)
    index = 0
    while index < minimum - 1:
        segment = split[0][index]
        if not all(parts[index] == segment for parts in split):
            break
        index += 1
    if index < 2:
        return ""
    return "/".join(split[0][:index]) + "/"


def _trim_paths(values: set[str], prefix: str) -> set[str]:
    if not prefix:
        return values
    return {path[len(prefix):] if path.startswith(prefix) else path for path in values}


def extract_files(blocks: list[dict[str, Any]], file_ops: dict[str, Any] | None = None) -> dict[str, set[str]]:
    ops = file_ops or {}
    activity = {
        "read": set(ops.get("readFiles") or []),
        "modified": set(ops.get("modifiedFiles") or []),
        "created": set(ops.get("createdFiles") or []),
    }
    for block in with_nested_calls(blocks):
        if block.get("kind") != "tool_call":
            continue
        name = (block.get("name") or "").lower()
        for path in extract_paths(block.get("args") or {}):
            if name in FILE_READ_TOOLS:
                activity["read"].add(path)
            if name in FILE_WRITE_TOOLS:
                activity["modified"].add(path)
            if name in FILE_CREATE_TOOLS:
                activity["created"].add(path)
    all_paths = list(activity["read"]) + list(activity["modified"]) + list(activity["created"])
    prefix = _longest_common_dir_prefix(all_paths)
    if prefix:
        for key in ("read", "modified", "created"):
            activity[key] = _trim_paths(activity[key], prefix)
    return activity


def _user_line(text: str) -> str:
    skills: list[str] = []

    def replace_skill(match: re.Match[str]) -> str:
        skills.append(match.group(1))
        return " "

    rest = SKILL_BLOCK_RE.sub(replace_skill, text)
    rest = re.sub(r"\s+", " ", rest).strip()
    if rest.startswith("<") or word_count(rest) < 2:
        return ""
    line = f"[skill: {', '.join(skills)}] {rest}" if skills else rest
    return clip(line, USER_MESSAGE_CHARS)


def keep_newest_user_messages(lines: list[str]) -> list[str]:
    seq: list[str] = []
    for line in lines:
        if line in seq:
            seq.remove(line)
        seq.append(line)
    return seq[-USER_MESSAGES_KEPT:]


def extract_user_messages(blocks: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for block in blocks:
        if block.get("kind") != "user" or block.get("injected"):
            continue
        line = _user_line(block.get("text") or "")
        if line:
            lines.append(line)
    return lines
