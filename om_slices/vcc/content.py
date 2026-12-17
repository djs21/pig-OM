"""Content extraction helpers shared by VCC extractors, brief and recall."""
from __future__ import annotations

import re
from typing import Any

from om_kernel.text import safe_json

PATH_KEYS = ("path", "file_path", "filePath", "file")
TOOL_ARG_CHARS = 300
TEXT_ARG_KEYS = ("command", "query", "code")
SKILL_BLOCK_RE = re.compile(r'<skill\s+name="([^"]+)"[^>]*>[\s\S]*?(?:</skill>|$)')


def collapse_skill_text(text: str) -> str:
    return SKILL_BLOCK_RE.sub(lambda m: f"[skill: {m.group(1)}]", text)


def is_record(value: Any) -> bool:
    return isinstance(value, dict)


def extract_path(args: Any) -> str | None:
    if not isinstance(args, dict):
        return None
    for key in PATH_KEYS:
        value = args.get(key)
        if isinstance(value, str):
            return value
    return None


def extract_paths(args: Any) -> list[str]:
    if not isinstance(args, dict):
        return []
    one = extract_path(args)
    if one:
        return [one]
    paths = args.get("paths")
    if isinstance(paths, list):
        return [path for path in paths if isinstance(path, str) and path]
    return []


def summarize_tool_args(args: Any, full: bool = False) -> str:
    if not isinstance(args, dict):
        return ""
    paths = extract_paths(args)
    if paths:
        path, more = paths[0], paths[1:]
        return f"path={path}{f' +{len(more)}' if more else ''}"
    for key in TEXT_ARG_KEYS:
        value = args.get(key)
        if isinstance(value, str):
            shown = value if full or len(value) <= TOOL_ARG_CHARS else value[:TOOL_ARG_CHARS] + "…"
            return f"{key}={shown}"
    return ", ".join(str(key) for key in args.keys())


def nested_calls_of(message: Any) -> list[dict[str, Any]]:
    if not isinstance(message, dict) or message.get("role") != "toolResult":
        return []
    nested = message.get("nestedCalls")
    calls = nested.get("calls") if isinstance(nested, dict) else None
    if not isinstance(calls, list):
        return []
    result: list[dict[str, Any]] = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str) or not call["name"]:
            continue
        item: dict[str, Any] = {
            "name": call["name"],
            "args": call["arguments"] if isinstance(call.get("arguments"), dict) else {},
        }
        if call.get("status") in ("error", "unfinished"):
            item["status"] = call["status"]
        if isinstance(call.get("error"), str) and call["error"]:
            item["error"] = call["error"]
        result.append(item)
    return result


def nested_record_incomplete(message: Any) -> bool:
    if not isinstance(message, dict):
        return False
    nested = message.get("nestedCalls")
    return isinstance(nested, dict) and nested.get("complete") is False


def tool_calls_of(message: Any) -> list[dict[str, Any]]:
    if not isinstance(message, dict):
        return []
    if message.get("role") == "toolResult":
        return [{"name": call["name"], "arguments": call["args"]} for call in nested_calls_of(message)]
    content = message.get("content")
    if not isinstance(content, list):
        return []
    result = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "toolCall":
            result.append({
                "name": part.get("name") if isinstance(part.get("name"), str) else "",
                "arguments": part.get("arguments") if isinstance(part.get("arguments"), dict) else {},
            })
    return result


def with_nested_calls(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for block in blocks:
        if block.get("kind") == "tool_call" and block.get("nested"):
            result.append(block)
            for nested in block["nested"]:
                result.append({
                    "kind": "tool_call",
                    "name": nested["name"],
                    "args": nested.get("args", {}),
                    "sourceIndex": block.get("sourceIndex"),
                })
        else:
            result.append(block)
    return result


def is_content_bearing(args: Any) -> bool:
    if not isinstance(args, dict):
        return False
    if not any(isinstance(args.get(key), str) for key in PATH_KEYS):
        return False
    if isinstance(args.get("content"), str) and args["content"]:
        return True
    edits = args.get("edits")
    if isinstance(edits, list) and edits and all(isinstance(item, dict) for item in edits):
        return True
    if "edits" not in args:
        if isinstance(args.get("oldText"), str) and args["oldText"]:
            return True
        if isinstance(args.get("newText"), str) and args["newText"]:
            return True
    return False


def extract_tool_call_text(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    text = ""
    if isinstance(args.get("content"), str):
        text += args["content"] + "\n"
    edits = args.get("edits")
    if isinstance(edits, list):
        for edit in edits:
            if isinstance(edit, dict):
                if isinstance(edit.get("oldText"), str):
                    text += edit["oldText"] + "\n"
                if isinstance(edit.get("newText"), str):
                    text += edit["newText"] + "\n"
    if not isinstance(edits, list):
        if isinstance(args.get("oldText"), str):
            text += args["oldText"] + "\n"
        if isinstance(args.get("newText"), str):
            text += args["newText"] + "\n"
    return text


def extract_tool_call_args_text(args: Any) -> str:
    if not isinstance(args, dict):
        return ""
    parts: list[str] = []
    for value in args.values():
        if isinstance(value, str):
            parts.append(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    for inner in item.values():
                        if isinstance(inner, str):
                            parts.append(inner)
    return "\n".join(parts)


def snippet(text: str, term: str, radius: int = 60) -> str | None:
    idx = text.lower().find(term.lower())
    if idx == -1:
        return None
    start = max(0, idx - radius)
    end = min(len(text), idx + len(term) + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end]}{suffix}"


def json_len(value: Any) -> int:
    return len(safe_json(value))
