"""Compile VCC summary sections and merge them across compactions."""
from __future__ import annotations

import re
from typing import Any

from .brief import build_brief_sections, stringify_brief
from .commands import COMMAND_SEPARATOR, COMMANDS_PER_NAME, extract_tracked_commands, format_tracked_commands
from .commits import extract_commits, format_commits
from .extract import extract_files, extract_user_messages, keep_newest_user_messages
from .format import (
    BRIEF_MAX_LINES,
    FILES_PER_CATEGORY,
    RECALL_NOTE,
    cap_brief,
    cap_items,
    format_summary,
    strip_cap_marker,
    wrap_long_lines,
)
from .normalize import filter_noise, normalize
from .rank import select_ranked_brief_blocks

HEADER_NAMES = ("Files And Changes", "Commits", "Tracked Commands", "User Messages")
SEPARATOR = "\n\n---\n\n"
HEADER_LINE_RE = re.compile(r"^\[[A-Z][^\]\n]*\]$")
COMMITS_CAP = 8
COMMIT_HASH_RE = re.compile(r"^- [0-9a-f]{7,12}: ")
FILE_CATEGORIES = ("Modified", "Created", "Read")


def build_sections(
    blocks: list[dict[str, Any]],
    *,
    brief_blocks: list[dict[str, Any]] | None = None,
    file_ops: dict[str, Any] | None = None,
    track_commands: list[str] | None = None,
) -> dict[str, Any]:
    activity = extract_files(blocks, file_ops)
    for path in activity["modified"]:
        activity["created"].discard(path)
    lines: list[str] = []
    if activity["modified"]:
        lines.append(f"Modified: {cap_items(sorted(activity['modified']), FILES_PER_CATEGORY, ', ')}")
    if activity["created"]:
        lines.append(f"Created: {cap_items(sorted(activity['created']), FILES_PER_CATEGORY, ', ')}")
    if activity["read"]:
        lines.append(f"Read: {cap_items(sorted(activity['read']), FILES_PER_CATEGORY, ', ')}")
    brief_sections = build_brief_sections(brief_blocks if brief_blocks is not None else blocks)
    return {
        "filesAndChanges": lines,
        "commits": format_commits(extract_commits(blocks)),
        "userMessages": keep_newest_user_messages(extract_user_messages(blocks)),
        "trackedCommands": format_tracked_commands(extract_tracked_commands(blocks, track_commands or [])),
        "briefTranscript": stringify_brief(brief_sections),
    }


def _split_summary(text: str) -> tuple[str, str]:
    first_line = text.split("\n", 1)[0]
    if not HEADER_LINE_RE.match(first_line):
        return "", text.strip()
    index = text.find(SEPARATOR)
    if index < 0:
        return text, ""
    return text[:index], text[index + len(SEPARATOR):].strip()


def section_of(text: str, header: str) -> str:
    head, _ = _split_summary(text)
    lines = head.split("\n")
    try:
        start = lines.index(f"[{header}]")
    except ValueError:
        return ""
    end = start + 1
    while end < len(lines) and lines[end].strip() != "":
        end += 1
    return "\n".join(lines[start:end]).strip()


def brief_of(text: str) -> str:
    return _split_summary(text)[1]


def _unwrap_section(text: str, header: str) -> str:
    return re.sub(r"\n[ \t]+(?=\S)", " ", section_of(text, header))


def _is_clean(line: str) -> bool:
    return line.startswith("- ") and "<skill" not in line and "</skill" not in line


def _bare_commit(line: str) -> str:
    return COMMIT_HASH_RE.sub("- ", line)


def _dedup_commit_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    for line in lines:
        if line in out:
            continue
        bare = _bare_commit(line)
        if COMMIT_HASH_RE.match(line):
            hashless = next((i for i, existing in enumerate(out) if existing == bare), -1)
            if hashless >= 0:
                out[hashless] = line
            else:
                out.append(line)
        elif not any(_bare_commit(existing) == bare for existing in out):
            out.append(line)
    return out


def _merge_categorized(categories: list[str], prev: str, fresh: str, split_on: str, touch_on_dup: bool) -> dict[str, set[str]]:
    merged: dict[str, set[str]] = {category: set() for category in categories}
    for text in (prev, fresh):
        for line in text.split("\n"):
            for category in categories:
                prefix = f"- {category}: "
                if not line.startswith(prefix):
                    continue
                rest = strip_cap_marker(line[len(prefix):])
                for part in rest.split(split_on):
                    trimmed = part.strip()
                    if not trimmed:
                        continue
                    if touch_on_dup and trimmed in merged[category]:
                        merged[category].discard(trimmed)
                    merged[category].add(trimmed)
    return merged


def _format_categorized(header: str, merged: dict[str, set[str]], categories: list[str], join_with: str, limit: int) -> str:
    lines: list[str] = []
    for category in categories:
        if merged[category]:
            lines.append(f"- {category}: {cap_items(list(merged[category]), limit, join_with)}")
    if not lines:
        return ""
    return f"[{header}]\n" + "\n".join(lines)


def _merge_file_lines(prev: str, fresh: str) -> str:
    merged = _merge_categorized(list(FILE_CATEGORIES), prev, fresh, ",", True)
    for path in merged["Modified"]:
        merged["Created"].discard(path)
    return _format_categorized("Files And Changes", merged, list(FILE_CATEGORIES), ", ", FILES_PER_CATEGORY)


def _discover_categories(text: str) -> list[str]:
    names: list[str] = []
    for line in text.split("\n"):
        match = re.match(r"^- ([^:]+): ", line)
        if match and match.group(1) not in names:
            names.append(match.group(1))
    return names


def _merge_tracked_lines(prev: str, fresh: str) -> str:
    categories = list(dict.fromkeys(_discover_categories(prev) + _discover_categories(fresh)))
    merged = _merge_categorized(categories, prev, fresh, COMMAND_SEPARATOR, True)
    return _format_categorized("Tracked Commands", merged, categories, COMMAND_SEPARATOR, COMMANDS_PER_NAME)


def _merge_header_section(header: str, prev: str, fresh: str) -> str:
    if not prev:
        return fresh
    if not fresh:
        return prev
    if header == "Files And Changes":
        return _merge_file_lines(prev, fresh)
    if header == "Tracked Commands":
        return _merge_tracked_lines(prev, fresh)
    prev_lines = [line for line in prev.split("\n") if _is_clean(line)]
    fresh_lines = [line for line in fresh.split("\n") if _is_clean(line)]
    if header == "User Messages":
        return f"[{header}]\n" + "\n".join(keep_newest_user_messages([*prev_lines, *fresh_lines]))
    capped = _dedup_commit_lines([*prev_lines, *fresh_lines])[-COMMITS_CAP:]
    if not capped:
        return ""
    return f"[{header}]\n" + "\n".join(capped)


def _brief_line_count(text: str) -> int:
    return len(text.split("\n")) if text else 0


def _cap_brief_to_budget(text: str, max_lines: int) -> str:
    if not text or max_lines <= 0:
        return ""
    lines = text.split("\n")
    if len(lines) <= max_lines:
        return text
    kept = lines[-max_lines:]
    first_header = next((i for i, line in enumerate(kept) if re.match(r"^\[.+\]$", line)), -1)
    clean = kept[first_header:] if first_header > 0 else kept
    omitted = len(lines) - len(clean)
    return f"...({omitted} earlier lines omitted)\n\n" + "\n".join(clean)


def _merge_brief_with_budget(prev: str, fresh: str) -> str:
    if not prev:
        return fresh
    if not fresh:
        return cap_brief(prev)
    remaining = max(0, BRIEF_MAX_LINES - _brief_line_count(fresh))
    prev_tail = _cap_brief_to_budget(prev, remaining)
    return f"{prev_tail}\n\n{fresh}" if prev_tail else fresh


def _merge_previous(prev: str, fresh: str, *, preserve_fresh_brief: bool = False) -> str:
    headers = [
        _merge_header_section(header, _unwrap_section(prev, header), _unwrap_section(fresh, header))
        for header in HEADER_NAMES
    ]
    headers = [header for header in headers if header]
    prev_brief = brief_of(prev)
    fresh_brief = brief_of(fresh)
    merged_brief = _merge_brief_with_budget(prev_brief, fresh_brief) if preserve_fresh_brief else (prev_brief + "\n\n" + fresh_brief if prev_brief and fresh_brief else (prev_brief or fresh_brief))
    parts: list[str] = []
    if headers:
        parts.append("\n\n".join(headers))
    if merged_brief:
        parts.append(merged_brief if preserve_fresh_brief else cap_brief(merged_brief))
    return SEPARATOR.join(parts)


def strip_recall_note(text: str) -> str:
    words = re.split(r"\s+", RECALL_NOTE.strip())
    pattern = re.compile(r"\n*(?:---\n+)?" + r"\s+".join(re.escape(word) for word in words) + r"\n*")
    return pattern.sub("\n\n", text).rstrip()


RECALL_NOTE_RE = re.compile(r"\n*(?:---\n+)?" + r"\s+".join(re.escape(word) for word in re.split(r"\s+", RECALL_NOTE.strip())) + r"\n*")


def compile_ranked(
    messages: list[dict[str, Any]],
    *,
    source_indices: list[int | None] | None = None,
    previous_summary: str | None = None,
    file_ops: dict[str, Any] | None = None,
    track_commands: list[str] | None = None,
    ranking: dict[str, Any] | None = None,
) -> str:
    blocks = filter_noise(normalize(messages, source_indices))
    brief_blocks = select_ranked_brief_blocks(blocks, {**(ranking or {}), "fileOps": (ranking or {}).get("fileOps") or file_ops})
    prev = RECALL_NOTE_RE.sub("\n\n", previous_summary).rstrip() if previous_summary else None
    data = build_sections(blocks, brief_blocks=brief_blocks, file_ops=file_ops, track_commands=track_commands)
    fresh = format_summary(data, cap_brief_transcript=False)
    merged = _merge_previous(prev, fresh, preserve_fresh_brief=True) if prev else fresh
    if not merged:
        return ""
    return wrap_long_lines(merged + SEPARATOR + RECALL_NOTE)
