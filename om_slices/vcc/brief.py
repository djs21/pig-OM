"""Brief transcript rendering for VCC compaction summaries."""
from __future__ import annotations

import re
from typing import Any

from om_kernel.text import clip

from .content import collapse_skill_text
from .shell import compress_bash

TRUNCATE_USER = 256
ASSISTANT_HEAD_WORDS = 80
ASSISTANT_TAIL_WORDS = 120
SEGMENT_CLOSING_HEAD = 120
SEGMENT_CLOSING_TAIL = 120
TOOL_CALLS_PER_TURN = 8
BASH_CAP = 240
NESTED_CAP = 2 * BASH_CAP
HEREDOC_BODY_CAP = 80
GOAL_CAP = 120

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "must",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as",
    "into", "through", "during", "before", "after", "above", "below",
    "between", "under", "over", "and", "but", "or", "nor", "not", "so",
    "yet", "both", "either", "neither", "each", "every", "all", "any",
    "few", "more", "most", "other", "some", "such", "no", "that", "this",
    "these", "those", "it", "its", "i", "me", "my", "we", "our", "you",
    "your", "he", "him", "his", "she", "her", "they", "them", "their",
    "who", "which", "what", "if", "then", "than", "when", "where", "how",
    "just", "also",
}

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0e00-\u0e7f]|[^\s]")
SELF_TALK_RE = re.compile(r"^\s*(?:hmm|wait|actually|oh|okay|ok|well|so)[,.!\s-]+", re.I)
GOAL_RE = re.compile(r"^//\s*@goal:\s*(\S.*)$")
TOOL_SUMMARY_FIELDS = {
    "Read": "file_path", "Edit": "file_path", "Write": "file_path",
    "read": "file_path", "edit": "file_path", "write": "file_path",
    "Glob": "pattern", "Grep": "pattern",
}
FILEWRITER_HEREDOC_RE = re.compile(r"(?:^|[|&;]\s*)(?:cat|tee|dd)\b")
BODY_NOISE_RE = re.compile(
    r"^(?:import\s|from\s+\S+\s+import|require\(|const\s+\w+\s*=\s*require|#|//|\"\"\"|'''|\"use strict\"|use\s+strict|<\?php)"
)


def _normalize_for_tokens(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _spans(flat: str) -> list[tuple[int, int, str]]:
    return [(match.start(), match.end(), match.group(0)) for match in TOKEN_RE.finditer(flat)]


def _is_word(token: str) -> bool:
    return bool(re.search(r"[A-Za-z0-9_\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u0e00-\u0e7f]", token))


def truncate_tokens(text: str, limit: int) -> str:
    flat = _normalize_for_tokens(text)
    count = 0
    last_end = 0
    for match in TOKEN_RE.finditer(flat):
        token = match.group(0)
        if _is_word(token) and token.lower() not in STOP_WORDS:
            count += 1
            if count > limit:
                return flat[:last_end].rstrip() + "...(truncated)"
        last_end = match.end()
    return flat


def truncate_tokens_head_tail(text: str, head_limit: int, tail_limit: int) -> str:
    flat = _normalize_for_tokens(text)
    if head_limit <= 0 or tail_limit <= 0:
        return flat
    words = [(start, end) for start, end, token in _spans(flat) if _is_word(token) and token.lower() not in STOP_WORDS]
    if len(words) <= head_limit + tail_limit:
        return flat
    head = flat[: words[head_limit - 1][1]].rstrip()
    tail = flat[words[len(words) - tail_limit][0]:].lstrip()
    return f"{head}\n...(middle truncated)...\n{tail}"


def _next_renderable(blocks: list[dict[str, Any]], index: int) -> dict[str, Any] | None:
    for later in range(index + 1, len(blocks)):
        if blocks[later].get("kind") != "tool_result":
            return blocks[later]
    return None


def _is_closing_assistant(blocks: list[dict[str, Any]], index: int) -> bool:
    if blocks[index].get("kind") != "assistant":
        return False
    next_block = _next_renderable(blocks, index)
    return next_block is None or next_block.get("kind") == "user"


def _script_preview(code: str) -> str:
    for raw in code.split("\n"):
        line = raw.strip()
        if line and not BODY_NOISE_RE.search(line):
            return line if len(line) <= HEREDOC_BODY_CAP else line[: HEREDOC_BODY_CAP - 1] + "…"
    return ""


def _script_goal(code: str) -> str:
    for raw in code.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if not line.startswith("//"):
            break
        match = GOAL_RE.match(line)
        if match:
            goal = match.group(1).strip()
            return goal if len(goal) <= GOAL_CAP else goal[: GOAL_CAP - 1] + "…"
    return ""


def tool_label(name: str, args: dict[str, Any], script_head: bool = True) -> str:
    field = TOOL_SUMMARY_FIELDS.get(name)
    if field and isinstance(args.get(field), str):
        return f'{name} "{args[field]}"'
    paths = _paths(args)
    if paths:
        more = f" +{len(paths) - 1}" if len(paths) > 1 else ""
        return f'{name} "{paths[0]}"{more}'
    if name in ("bash", "Bash"):
        raw = args.get("command") or args.get("description") or ""
        return f'{name} "{compress_bash(str(raw))}"'
    if isinstance(args.get("query"), str):
        return f'{name} "{clip(args["query"], 60)}"'
    if script_head and isinstance(args.get("code"), str):
        head = _script_preview(args["code"])
        if head:
            return f'{name} "{head}"'
    return name


def _paths(args: dict[str, Any]) -> list[str]:
    for key in ("path", "file_path", "filePath", "file"):
        value = args.get(key)
        if isinstance(value, str):
            return [value]
    paths = args.get("paths")
    if isinstance(paths, list):
        return [p for p in paths if isinstance(p, str) and p]
    return []


def _nested_labels(nested: list[dict[str, Any]]) -> str:
    groups: list[list[Any]] = []
    for call in nested:
        label = tool_label(call.get("name") or "", call.get("args") or {})
        if groups and groups[-1][0] == label:
            groups[-1][1] += 1
        else:
            groups.append([label, 1])
    shown: list[str] = []
    used = 0
    hidden = 0
    for index, (label, count) in enumerate(groups):
        text = f"{label} x{count}" if count > 1 else label
        if hidden == 0 and (index == 0 or used + len(text) <= NESTED_CAP):
            shown.append(text)
            used += len(text) + 2
        else:
            hidden += count
    if hidden > 0:
        shown.append(f"+{hidden} more")
    return ", ".join(shown)


def _tool_one_liner(block: dict[str, Any]) -> str:
    nested = block.get("nested") or []
    calls = _nested_labels(nested) if nested else ""
    args = block.get("args") or {}
    goal = _script_goal(args["code"]) if isinstance(args.get("code"), str) else ""
    line = f"* {tool_label(block.get('name') or '', args, not calls and not goal)}"
    if calls:
        line += f": {calls}"
    if goal:
        line += f" | goal: {goal}"
    return line


def _truncate_brief_text(blocks: list[dict[str, Any]], text: str, ref: str = "") -> str:
    if ref:
        lines = text.split("\n")
        lines[-1] = lines[-1] + ref
        return "\n".join(lines)
    return text


def build_brief_sections(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sections: list[dict[str, Any]] = []
    last_header = ""

    def push(header: str, line: str) -> None:
        nonlocal last_header
        if header == last_header and sections:
            sections[-1]["lines"].append(line)
            return
        sections.append({"header": header, "lines": [line]})
        last_header = header

    for index, block in enumerate(blocks):
        kind = block.get("kind")
        source_index = block.get("sourceIndex")
        ref = f" (#{source_index})" if source_index is not None else ""
        if kind == "user":
            text = block.get("text") or ""
            if not text.strip():
                continue
            truncated = truncate_tokens(collapse_skill_text(text), TRUNCATE_USER)
            if truncated:
                for line in _truncate_brief_text(blocks, truncated, ref).split("\n"):
                    push("[user]", line)
            last_header = "[user]"
        elif kind == "bash":
            command = compress_bash(block.get("command") or "")
            if command:
                push("[user]", f"$ {command}{ref}")
            last_header = "[user]"
        elif kind == "assistant":
            raw = block.get("text") or ""
            for _ in range(2):
                stripped = SELF_TALK_RE.sub("", raw, count=1)
                if stripped == raw:
                    break
                raw = stripped
            if _is_closing_assistant(blocks, index):
                text = truncate_tokens_head_tail(raw, SEGMENT_CLOSING_HEAD, SEGMENT_CLOSING_TAIL)
            else:
                text = truncate_tokens_head_tail(raw, ASSISTANT_HEAD_WORDS, ASSISTANT_TAIL_WORDS)
            if text:
                for line in _truncate_brief_text(blocks, text, ref).split("\n"):
                    push("[assistant]", line)
        elif kind == "tool_call":
            name = block.get("name") or ""
            if not name.strip():
                continue
            push("[assistant]", _tool_one_liner(block) + ref)
        elif kind == "tool_result":
            continue

    for section in sections:
        if section["header"] != "[assistant]":
            continue
        out: list[str] = []
        for line in section["lines"]:
            if not line.startswith("* "):
                out.append(line)
                continue
            match = re.search(r"\(#(\d+)\)$", line)
            ref_value = match.group(1) if match else ""
            if not ref_value:
                out.append(line)
                continue
            base = line[: -(len(ref_value) + 3)].rstrip()
            last = out[-1] if out else ""
            merged = re.match(r"^(.*) \((#[\d, #]+)\) x(\d+)$", last)
            if merged and merged.group(1) == base:
                out[-1] = f"{base} ({merged.group(2)}, #{ref_value}) x{int(merged.group(3)) + 1}"
            elif re.search(r"\(#\d+\)$", last) and re.sub(r"\s*\(#\d+\)$", "", last) == base:
                prev_ref = re.search(r"\(#(\d+)\)$", last).group(1)
                out[-1] = f"{base} (#{prev_ref}, #{ref_value}) x2"
            else:
                out.append(line)
        section["lines"] = out

    for section in sections:
        if section["header"] != "[assistant]":
            continue
        tool_indexes = [i for i, line in enumerate(section["lines"]) if line.startswith("* ")]
        if len(tool_indexes) <= TOOL_CALLS_PER_TURN:
            continue
        drop_count = len(tool_indexes) - TOOL_CALLS_PER_TURN
        drop_set = set(tool_indexes[:drop_count])
        first_kept = tool_indexes[drop_count]
        next_lines: list[str] = []
        inserted = False
        for i, line in enumerate(section["lines"]):
            if i in drop_set:
                continue
            if not inserted and i == first_kept:
                next_lines.append(f"* ({drop_count} earlier tool-call entries omitted)")
                inserted = True
            next_lines.append(line)
        section["lines"] = next_lines
    return sections


def stringify_brief(sections: list[dict[str, Any]]) -> str:
    out: list[str] = []
    for index, section in enumerate(sections):
        if index > 0:
            previous = sections[index - 1]
            prev_tools = previous["header"] == "[assistant]" and all(line.startswith("* ") for line in previous["lines"])
            cur_tools = section["header"] == "[assistant]" and all(line.startswith("* ") for line in section["lines"])
            if not (prev_tools and cur_tools):
                out.append("")
        out.append(section["header"])
        out.extend(section["lines"])
    return "\n".join(out)


def compile_brief(blocks: list[dict[str, Any]]) -> str:
    return stringify_brief(build_brief_sections(blocks))
