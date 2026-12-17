"""Recall output formatting: paths, touched files, entry lists, 50 KB cap."""
from __future__ import annotations

import math
import os
from typing import Any

TOUCHED_PAGE_SIZE = 5
RECALL_OUTPUT_BYTES = 50 * 1024


def short_path(full_path: str, cwd: str | None = None) -> str:
    normalized = full_path.replace("\\", "/")
    base = (cwd if cwd is not None else os.getcwd()).replace("\\", "/")
    if base and normalized.startswith(base + "/"):
        return "." + normalized[len(base):]
    parts = normalized.split("/")
    if len(parts) > 3:
        return ".../" + "/".join(parts[-3:])
    return normalized


def format_touched_output(
    touched: list[dict[str, Any]],
    page: int | None = None,
    page_size: int | None = None,
    cwd: str | None = None,
) -> str:
    if not touched:
        return "No file operations found in session history."
    size = page_size or TOUCHED_PAGE_SIZE
    total_pages = math.ceil(len(touched) / size)
    current_page = max(1, page or 1)
    start = (current_page - 1) * size
    page_files = touched[start : start + size]
    if total_pages > 1:
        header = f"Page {current_page}/{total_pages} ({len(touched)} total files)"
    else:
        header = f"{len(touched)} files touched"
    lines = []
    for item in page_files:
        indices = ", ".join(f"#{entry['index']} ({entry.get('toolName', '')})" for entry in item.get("entries", []))
        lines.append(f"  {short_path(item['path'], cwd)}    {indices}")
    result = f"{header}:\n\n" + "\n".join(lines)
    if current_page < total_pages:
        result += f"\n\n--- Use page:{current_page + 1} for more results ---"
    return result


def format_recall_output(
    entries: list[dict[str, Any]],
    query: str | None = None,
    header_override: str | None = None,
) -> str:
    if not entries:
        return (
            f'No matches for "{query}" in session history.'
            if query
            else "No entries in session history."
        )
    if header_override:
        header = f"{header_override}" + (f' for "{query}"' if query else "") + ":"
    elif query:
        header = f'Found {len(entries)} matches for "{query}":'
    else:
        header = f"Session history ({len(entries)} entries):"
    lines = []
    for entry in entries:
        files = entry.get("files") or []
        file_suffix = f" files:[{', '.join(files)}]" if files else ""
        body = entry.get("snippet") if query and entry.get("snippet") else entry.get("summary", "")
        lines.append(f"#{entry['index']} [{entry['role']}]{file_suffix} {body}")
    return header + "\n\n" + "\n\n".join(lines)


def cap_output(text: str, limit_bytes: int = RECALL_OUTPUT_BYTES) -> str:
    encoded = text.encode("utf-8")
    total = len(encoded)
    if total <= limit_bytes:
        return text
    clipped = encoded[:limit_bytes].decode("utf-8", errors="ignore")
    written = len(clipped.encode("utf-8"))
    warning = (
        f"Warning: output clipped at {written} of {total} bytes (one recall result is capped at 50 KB). "
        "Ask for less at once: fewer expand indices, a narrower query, or a line range for file content "
        "('#N:path:offset:limit').\n\n"
    )
    return warning + clipped + "\n...[clipped at 50 KB]"
