"""Rank normalized VCC blocks and select the highest-signal brief blocks."""
from __future__ import annotations

import re
from typing import Any

from .brief import compile_brief
from .content import extract_path
from .shell import is_trivial_only_bash

DEFAULT_MAX_BLOCKS = 80
DEFAULT_RECENT_BLOCKS = 16

EDIT_TOOL_RE = re.compile(r"^(edit|write|multiedit|quick_edit|target_edit|apply_patch)$", re.I)
READ_TOOL_RE = re.compile(r"^(read|glob|grep|ls|find|semantic_query|semantic_grep|semantic_show)$", re.I)
TEST_COMMAND_RE = re.compile(r"\b(?:bun|npm|pnpm|yarn|node|pytest|cargo|go|mvn|gradle)\b[^\n]*(?:test|spec|check|lint|build|tsc)", re.I)
GH_PR_POLL_RE = re.compile(r"(?:^|\s)gh\s+pr\s+(?:view|checks)\s+(\d+)\b", re.I)
WORKFLOW_COMMAND_RE = re.compile(
    r"(?:^|\s)(?:gh\s+(?:pr|issue)\s+[a-z-]+|git\s+(?:commit|push|merge|rebase|revert|cherry-pick|tag|reset|checkout|branch)\b)",
    re.I,
)
MIN_SEGMENT_CLOSING_ASSISTANT_CHARS = 120
TRIVIAL_BASH_PENALTY = 16


def _as_path_set(paths: list[str] | None) -> set[str]:
    return {path for path in (paths or []) if path}


def _bash_command_from_block(block: dict[str, Any]) -> str | None:
    if block.get("kind") == "bash":
        return block.get("command") or ""
    if block.get("kind") == "tool_call" and str(block.get("name") or "").lower() == "bash":
        command = (block.get("args") or {}).get("command")
        if isinstance(command, str):
            return command
    return None


def _path_from_block(block: dict[str, Any]) -> str | None:
    if block.get("kind") == "tool_call":
        return extract_path(block.get("args") or {})
    if block.get("kind") == "bash":
        match = re.search(r"(?:^|\s)([\w./-]+\.[\w-]+)(?:\s|$)", block.get("command") or "")
        return match.group(1) if match else None
    return None


def _tool_call_points(name: str, args: dict[str, Any], modified: set[str], read: set[str]) -> list[tuple[int, str]]:
    points: list[tuple[int, str]] = []
    command = args.get("command") if name.lower() == "bash" and isinstance(args.get("command"), str) else None
    if EDIT_TOOL_RE.search(name):
        points.append((34, "edit-tool"))
    elif command and TEST_COMMAND_RE.search(command):
        points.append((26, "test-command"))
    elif READ_TOOL_RE.search(name):
        points.append((6, "read-tool"))
    else:
        points.append((12, "tool-call"))
    if command and WORKFLOW_COMMAND_RE.search(command):
        points.append((14, "workflow-command"))
    if command and is_trivial_only_bash(command):
        points.append((-TRIVIAL_BASH_PENALTY, "trivial-bash"))
    path = extract_path(args)
    if path and path in modified:
        points.append((18, "hook-modified-file"))
    if path and path in read:
        points.append((6, "hook-read-file"))
    return points


def _score_block(block: dict[str, Any], index: int, total: int, modified: set[str], read: set[str]) -> dict[str, Any]:
    score = 0
    reasons: list[str] = []

    def add(points: int, reason: str) -> None:
        nonlocal score
        score += points
        reasons.append(reason)

    recency = 0 if total <= 1 else round((index / (total - 1)) * 12)
    add(recency, "recency")
    kind = block.get("kind")
    if kind == "user":
        add(18, "user-turn")
    if kind == "assistant":
        add(10, "assistant-context")
    if kind == "tool_result":
        add(1, "tool-result-low-value")
    if kind == "tool_call":
        name = block.get("name") or ""
        args = block.get("args") or {}
        best = _tool_call_points(name, args, modified, read)
        for nested in block.get("nested") or []:
            candidate = _tool_call_points(nested.get("name") or "", nested.get("args") or {}, modified, read)
            if sum(p for p, _ in candidate) > sum(p for p, _ in best):
                best = candidate
        for points, reason in best:
            add(points, reason)
    if kind == "bash":
        add(8, "bash")
        exit_code = block.get("exitCode")
        if exit_code is not None and exit_code != 0:
            add(24, "nonzero-exit")
        command = block.get("command") or ""
        if TEST_COMMAND_RE.search(command):
            add(22, "test-command")
        if WORKFLOW_COMMAND_RE.search(command):
            add(14, "workflow-command")
        if is_trivial_only_bash(command) and not (exit_code is not None and exit_code != 0):
            add(-TRIVIAL_BASH_PENALTY, "trivial-bash")
    path = None if kind == "tool_call" else _path_from_block(block)
    if path:
        if path in modified:
            add(18, "hook-modified-file")
        if path in read:
            add(6, "hook-read-file")
    if kind == "tool_result" and len(block.get("text") or "") > 1000:
        add(-8, "long-tool-result")
    return {"block": block, "index": index, "score": score, "reasons": reasons}


def _boost_adjacency(ranked: list[dict[str, Any]]) -> None:
    important = [
        item["index"] for item in ranked
        if item["score"] >= 34 or "edit-tool" in item["reasons"] or "test-command" in item["reasons"] or "nonzero-exit" in item["reasons"]
    ]
    for idx in important:
        for i in range(idx - 1, max(-1, idx - 9), -1):
            if ranked[i]["block"].get("kind") == "user":
                ranked[i]["score"] += 10
                ranked[i]["reasons"].append("near-important-event")
                break
        for i in range(idx - 1, max(-1, idx - 5), -1):
            if ranked[i]["block"].get("kind") == "assistant":
                ranked[i]["score"] += 7
                ranked[i]["reasons"].append("near-important-event")
                break
        for i in range(idx + 1, min(len(ranked), idx + 5)):
            if ranked[i]["block"].get("kind") in ("assistant", "bash"):
                ranked[i]["score"] += 5
                ranked[i]["reasons"].append("after-important-event")
                break


def _next_non_tool_result(ranked: list[dict[str, Any]], index: int) -> dict[str, Any] | None:
    for i in range(index + 1, len(ranked)):
        if ranked[i]["block"].get("kind") != "tool_result":
            return ranked[i]["block"]
    return None


def _boost_segment_closing(ranked: list[dict[str, Any]]) -> None:
    for index, item in enumerate(ranked):
        block = item["block"]
        if block.get("kind") != "assistant":
            continue
        if len((block.get("text") or "").strip()) < MIN_SEGMENT_CLOSING_ASSISTANT_CHARS:
            continue
        next_block = _next_non_tool_result(ranked, index)
        if next_block is None or next_block.get("kind") == "user":
            item["score"] += 14
            item["reasons"].append("segment-closing-assistant")


def _dedup_key(block: dict[str, Any]) -> str | None:
    command = _bash_command_from_block(block)
    if command:
        poll = GH_PR_POLL_RE.search(command)
        if poll:
            return f"gh-pr-poll:{poll.group(1)}"
        normalized = re.sub(r"\s+", " ", command).strip()
        return f"bash:{normalized}" if normalized else None
    if block.get("kind") == "tool_call":
        path = _path_from_block(block)
        return f"tool:{str(block.get('name') or '').lower()}:{path}" if path else None
    return None


def rank_brief_blocks(blocks: list[dict[str, Any]], options: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    opts = options or {}
    file_ops = opts.get("fileOps") or {}
    modified = _as_path_set(file_ops.get("modifiedFiles"))
    read = _as_path_set(file_ops.get("readFiles"))
    ranked = [_score_block(block, index, len(blocks), modified, read) for index, block in enumerate(blocks)]
    _boost_adjacency(ranked)
    _boost_segment_closing(ranked)
    return ranked


def select_ranked_brief_blocks(blocks: list[dict[str, Any]], options: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    opts = options or {}
    max_blocks = opts.get("maxBlocks") or DEFAULT_MAX_BLOCKS
    floor = opts.get("maxBriefChars")
    ceiling = opts.get("maxBriefCharsCeiling")
    slope = opts.get("briefCharsPerBlock")
    if floor is not None and ceiling is not None and slope is not None:
        max_brief_chars = round(min(ceiling, max(floor, slope * len(blocks))))
    else:
        max_brief_chars = floor
    if len(blocks) <= max_blocks and max_brief_chars is None:
        return blocks
    preserve_recent = min(opts.get("preserveRecentBlocks") or DEFAULT_RECENT_BLOCKS, max_blocks)
    ranked = rank_brief_blocks(blocks, opts)
    selected: set[int] = set()
    seen_keys: set[str] = set()
    costs = None if max_brief_chars is None else [
        0 if block.get("kind") == "tool_result" else len(compile_brief([block])) + 1 for block in blocks
    ]
    used_chars = 0
    for i in range(len(blocks) - 1, max(-1, len(blocks) - preserve_recent - 1), -1):
        if blocks[i].get("kind") == "tool_result" or i in selected:
            continue
        if costs is not None and used_chars + costs[i] > max_brief_chars:
            continue
        selected.add(i)
        if costs is not None:
            used_chars += costs[i]
        key = _dedup_key(blocks[i])
        if key:
            seen_keys.add(key)
    ordered = sorted(ranked, key=lambda item: (-item["score"], -item["index"]))
    for item in ordered:
        if len(selected) >= max_blocks:
            break
        index = item["index"]
        if index in selected or item["block"].get("kind") == "tool_result":
            continue
        key = _dedup_key(item["block"])
        if key and key in seen_keys:
            continue
        if costs is not None:
            if used_chars + costs[index] > max_brief_chars:
                continue
            used_chars += costs[index]
        selected.add(index)
        if key:
            seen_keys.add(key)
    return [blocks[i] for i in sorted(selected)]
