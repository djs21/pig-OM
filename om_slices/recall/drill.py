"""Drill-down #N:path recall into content-bearing tool-call arguments."""
from __future__ import annotations

import re
from typing import Any

from om_slices.vcc.content import extract_path, is_content_bearing, tool_calls_of

from .index import load_view

DRILLDOWN_PATTERN = re.compile(r"^#(\d+):(.+?)(?::(full|\d+(?::\d+)?))?$")
PREVIEW_LIMIT = 30


def parse_drill_down(query: str) -> dict[str, Any] | None:
    match = DRILLDOWN_PATTERN.match(query)
    if not match:
        return None
    index = int(match.group(1))
    path_pattern = match.group(2)
    suffix = match.group(3)
    if suffix == "full":
        return {"index": index, "pathPattern": path_pattern, "full": True, "offset": None, "limit": None}
    if suffix is not None:
        parts = suffix.split(":")
        offset = int(parts[0])
        limit = int(parts[1]) if len(parts) > 1 else None
        return {"index": index, "pathPattern": path_pattern, "full": False, "offset": offset, "limit": limit}
    return {"index": index, "pathPattern": path_pattern, "full": False, "offset": None, "limit": None}


def find_content_bearing_calls(message: dict[str, Any]) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for part in tool_calls_of(message):
        args = part.get("arguments") if isinstance(part.get("arguments"), dict) else {}
        if not is_content_bearing(args):
            continue
        path = extract_path(args)
        if not path:
            continue
        call: dict[str, Any] = {"name": part.get("name") or "", "path": path}
        if isinstance(args.get("content"), str):
            call["content"] = args["content"]
        if isinstance(args.get("edits"), list):
            call["edits"] = [edit for edit in args["edits"] if isinstance(edit, dict)]
        if isinstance(args.get("oldText"), str) and not isinstance(args.get("edits"), list):
            call["oldText"] = args["oldText"]
        if isinstance(args.get("newText"), str) and not isinstance(args.get("edits"), list):
            call["newText"] = args["newText"]
        results.append(call)
    return results


def _call_body(call: dict[str, Any]) -> str:
    if call.get("content"):
        return call["content"]
    if call.get("edits"):
        return "\n\n".join(
            f"--- edit {index + 1} ---\n{edit.get('oldText', '')}\n--- becomes ---\n{edit.get('newText', '')}"
            for index, edit in enumerate(call["edits"])
        )
    if call.get("oldText") and call.get("newText"):
        return f"--- old ---\n{call['oldText']}\n--- new ---\n{call['newText']}"
    return "(no file content found in tool call arguments)"


def format_tool_call_content(
    call: dict[str, Any],
    entry_index: int,
    *,
    full: bool = False,
    offset: int | None = None,
    limit: int | None = None,
) -> str:
    body = _call_body(call)
    path = call["path"]
    tool = call["name"]
    lines = body.split("\n")
    total = len(lines)
    if full:
        return f"File: {path}\nTool: {tool}\n\n{body}"
    if offset is not None:
        start = max(0, offset)
        max_lines = limit if limit is not None else PREVIEW_LIMIT
        end = min(start + max_lines, total)
        visible = lines[start:end]
        if not visible:
            return (
                f"Offset {start} is beyond file length {total}. "
                f"Use #{entry_index}:{path} for the first {PREVIEW_LIMIT} lines."
            )
        result = (
            f"File: {path}\nTool: {tool}\nLines {start + 1}-{end} (of {total}):\n\n"
            + "\n".join(visible)
        )
        if end < total:
            result += (
                f"\n\n--- Use #{entry_index}:{path}:{end} or #{entry_index}:{path}:{end}:{max_lines} "
                f"for next {max_lines} lines, #{entry_index}:{path}:full for complete ---"
            )
        elif offset > 0:
            result += "\n\n(End of file)"
        return result
    if total > PREVIEW_LIMIT:
        preview = "\n".join(lines[:PREVIEW_LIMIT])
        return (
            f"File: {path}\nTool: {tool}\n\n{preview}\n\n"
            f"...({total - PREVIEW_LIMIT} more lines — use #{entry_index}:{path}:full for complete content, "
            f"or #{entry_index}:{path}:{PREVIEW_LIMIT} for next {PREVIEW_LIMIT} lines)"
        )
    return f"File: {path}\nTool: {tool}\n\n{body}"


def expand_entry_file(
    loaded: dict[str, Any],
    entry_index: int,
    path_pattern: str,
    full: bool = False,
    offset: int | None = None,
    limit: int | None = None,
) -> str:
    rendered = loaded.get("rendered") or []
    messages = loaded.get("messages") or []
    position = next(
        (i for i, item in enumerate(rendered) if item.get("index") == entry_index and not item.get("attached")),
        -1,
    )
    if position < 0:
        return f"Entry #{entry_index} not found in session history."
    message = messages[position] if position < len(messages) else {}
    calls = find_content_bearing_calls(message)

    if path_pattern == "file":
        if not calls:
            return f"No file content found in entry #{entry_index}."
        if len(calls) == 1:
            return format_tool_call_content(calls[0], entry_index, full=full, offset=offset, limit=limit)
        items = "\n".join(f"  [#{entry_index}:{call['path']}] {call['name']}({call['path']})" for call in calls)
        return (
            f"Entry #{entry_index} has {len(calls)} file operations:\n{items}\n\n"
            f"Use #{entry_index}:path to drill into a specific file."
        )

    matched = [call for call in calls if path_pattern in call["path"]]
    if not matched:
        return f'No file content found in entry #{entry_index} for "{path_pattern}".'
    if len(matched) > 1:
        items = "\n".join(f"  [#{entry_index}:{call['path']}] {call['name']}({call['path']})" for call in matched)
        return (
            f'Entry #{entry_index} has {len(matched)} file operations matching "{path_pattern}":\n'
            f"{items}\n\nUse #{entry_index}:<more-specific-path> to drill into a specific file."
        )
    return format_tool_call_content(matched[0], entry_index, full=full, offset=offset, limit=limit)


def expand_entry_file_from_ctx(
    ctx: Any,
    entry_index: int,
    path_pattern: str,
    *,
    full: bool = False,
    offset: int | None = None,
    limit: int | None = None,
    skip_custom_types: list[str] | None = None,
) -> str:
    loaded = load_view(ctx, scope="all", full=True, skip_custom_types=skip_custom_types or ())
    return expand_entry_file(loaded, entry_index, path_pattern, full=full, offset=offset, limit=limit)
