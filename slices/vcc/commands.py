"""Extract invocations of user-tracked commands for [Tracked Commands]."""
from __future__ import annotations

import re
from typing import Any

from .content import with_nested_calls

MAX_ENTRY_CHARS = 80
COMMAND_SEPARATOR = " | "
COMMANDS_PER_NAME = 10
WRAPPERS = {"sudo", "env", "nohup", "time", "command"}
WRAPPER_VALUE_FLAGS = {
    "sudo": re.compile(r"^-[ugpCDRT]$"),
    "env": re.compile(r"^-[uS]$"),
}
SSH_BOOL_FLAG = re.compile(r"^-[46ACfGgKkMNTtVvXxYynaq]+$")


def unquoted_separators(command: str) -> list[int]:
    seps: list[int] = []
    quote: str | None = None
    index = 0
    while index < len(command):
        char = command[index]
        if quote:
            if char == "\\" and quote == '"':
                index += 1
            elif char == quote:
                quote = None
            index += 1
            continue
        if char == "\\":
            index += 2
            continue
        if char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or re.search(r"[\s;&|(]", command[index - 1])):
            while index + 1 < len(command) and command[index + 1] != "\n":
                index += 1
        elif char == "&" and (index > 0 and command[index - 1] in "><" or (index + 1 < len(command) and command[index + 1] == ">")):
            pass
        elif char in (";", "&", "|", "\n"):
            seps.append(index)
        index += 1
    return seps


def capture_entry(text: str) -> str:
    seps = unquoted_separators(text)
    return (text[: seps[0]] if seps else text).strip()


def _token_at(command: str, pos: int) -> tuple[str, int]:
    while pos < len(command) and command[pos] in (" ", "\t"):
        pos += 1
    match = re.match(r"^\S+", command[pos:])
    return (match.group(0), pos) if match else ("", pos)


def _skip_to_command(command: str, pos: int) -> int:
    while True:
        token, at = _token_at(command, pos)
        if not token:
            return at
        if re.match(r"^[A-Za-z_]\w*=", token):
            pos = at + len(token)
            continue
        if token not in WRAPPERS:
            return at
        pos = at + len(token)
        while True:
            flag, fat = _token_at(command, pos)
            if not flag.startswith("-"):
                break
            pos = fat + len(flag)
            if token in WRAPPER_VALUE_FLAGS and WRAPPER_VALUE_FLAGS[token].match(flag):
                value, vat = _token_at(command, pos)
                pos = vat + len(value)


def find_top_level_invocations(command: str, name: str) -> list[int]:
    bounds = [0] + [index + 1 for index in unquoted_separators(command)]
    starts: list[int] = []
    for bound in bounds:
        pos = _skip_to_command(command, bound)
        if not command.startswith(name, pos):
            continue
        after = command[pos + len(name) : pos + len(name) + 1]
        if after == "" or after.isspace():
            starts.append(bound)
    return starts


def _ssh_remote_command(after_ssh: str) -> str | None:
    tokens = list(re.finditer(r"\S+", after_ssh))
    index = 0
    while index < len(tokens) and tokens[index].group(0).startswith("-"):
        index += 1 if SSH_BOOL_FLAG.match(tokens[index].group(0)) else 2
    if index >= len(tokens):
        return None
    target = tokens[index]
    rest = after_ssh[target.end():].strip()
    return rest or None


def extract_tracked_commands(blocks: list[dict[str, Any]], track_commands: list[str]) -> dict[str, set[str]]:
    tracked: dict[str, set[str]] = {}
    if not track_commands:
        return tracked
    for name in track_commands:
        tracked[name] = set()
    track_ssh = "ssh" in track_commands
    for block in with_nested_calls(blocks):
        if block.get("kind") != "tool_call" or str(block.get("name") or "").lower() != "bash":
            continue
        command = (block.get("args") or {}).get("command")
        if not isinstance(command, str) or not command:
            continue
        for name in track_commands:
            for start_at in find_top_level_invocations(command, name):
                item = capture_entry(command[start_at:].strip())
                if not item:
                    continue
                values = tracked[name]
                if item in values:
                    values.remove(item)
                values.add(item)
        if track_ssh:
            for bound in find_top_level_invocations(command, "ssh"):
                segment = command[bound:]
                remote = _ssh_remote_command(segment[_skip_to_command(segment, 0) + 3:])
                if not remote:
                    continue
                unquoted = re.sub(r"['\"]", "", remote)
                for name in track_commands:
                    if name == "ssh":
                        continue
                    for start_at in find_top_level_invocations(unquoted, name):
                        item = capture_entry(unquoted[start_at:].strip())
                        if not item:
                            continue
                        values = tracked[name]
                        if item in values:
                            values.remove(item)
                        values.add(item)
    return tracked


def _render_entry(entry: str) -> str:
    line = re.sub(r"\s+", " ", entry).replace(COMMAND_SEPARATOR, " \\| ")
    return line[:MAX_ENTRY_CHARS] + "…" if len(line) > MAX_ENTRY_CHARS else line


def _cap_items(items: list[str], limit: int, join_with: str) -> str:
    if len(items) <= limit:
        return join_with.join(items)
    return f"(+{len(items) - limit} earlier) " + join_with.join(items[-limit:])


def format_tracked_commands(activity: dict[str, set[str]]) -> list[str]:
    lines: list[str] = []
    for name, entries in activity.items():
        if entries:
            lines.append(f"{name}: {_cap_items([_render_entry(item) for item in entries], COMMANDS_PER_NAME, COMMAND_SEPARATOR)}")
    return lines
