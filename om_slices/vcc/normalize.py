"""Normalize Pi messages into VCC blocks, and filter low-signal noise."""
from __future__ import annotations

import re
from typing import Any

from om_kernel.entries import text_of
from om_kernel.text import sanitize

from .content import nested_calls_of


def _nested_by_part(messages: list[dict[str, Any]]) -> dict[tuple[int, int], list[dict[str, Any]]]:
    by_part: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for index, message in enumerate(messages):
        if message.get("role") != "assistant" or not isinstance(message.get("content"), list):
            continue
        open_calls: dict[str, tuple[int, int]] = {}
        for part_index, part in enumerate(message["content"]):
            if isinstance(part, dict) and part.get("type") == "toolCall" and isinstance(part.get("id"), str):
                open_calls[part["id"]] = (index, part_index)
        if not open_calls:
            continue
        for later_index in range(index + 1, len(messages)):
            if not open_calls:
                break
            result = messages[later_index]
            if result.get("role") == "assistant":
                break
            if result.get("role") != "toolResult":
                continue
            call_id = result.get("toolCallId")
            if call_id not in open_calls:
                continue
            nested = nested_calls_of(result)
            if nested:
                by_part[open_calls[call_id]] = nested
            del open_calls[call_id]
    return by_part


def _normalize_one(message: dict[str, Any], msg_index: int | None, nested_by_part: dict[tuple[int, int], list[dict[str, Any]]], position: int) -> list[dict[str, Any]]:
    role = message.get("role")
    if role == "user":
        blocks: list[dict[str, Any]] = []
        text = sanitize(text_of(message.get("content")))
        injected = message.get("injected") is True
        if text:
            block: dict[str, Any] = {"kind": "user", "text": text, "sourceIndex": msg_index}
            if injected:
                block["injected"] = True
            blocks.append(block)
        content = message.get("content")
        if content is not None and not isinstance(content, str) and isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image":
                    blocks.append({"kind": "user", "text": f"[image: {part.get('mimeType')}]", "sourceIndex": msg_index})
        return blocks if blocks else [{"kind": "user", "text": "", "sourceIndex": msg_index}]

    if role == "bashExecution":
        return [{
            "kind": "bash",
            "command": message.get("command") or "",
            "output": message.get("output") or "",
            "exitCode": message.get("exitCode"),
            "sourceIndex": msg_index,
        }]

    if role == "toolResult":
        return [{
            "kind": "tool_result",
            "name": message.get("toolName") or "",
            "text": sanitize(text_of(message.get("content"))),
            "sourceIndex": msg_index,
        }]

    if role == "assistant":
        content = message.get("content")
        if not content:
            return []
        if isinstance(content, str):
            return [{"kind": "assistant", "text": sanitize(content), "sourceIndex": msg_index}]
        blocks = []
        if isinstance(content, list):
            for part_index, part in enumerate(content):
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text" and isinstance(part.get("text"), str):
                    blocks.append({"kind": "assistant", "text": sanitize(part["text"]), "sourceIndex": msg_index})
                elif part.get("type") == "toolCall":
                    block = {
                        "kind": "tool_call",
                        "name": part.get("name") or "",
                        "args": part.get("arguments") if isinstance(part.get("arguments"), dict) else {},
                        "sourceIndex": msg_index,
                    }
                    nested = nested_by_part.get((position, part_index))
                    if nested:
                        block["nested"] = nested
                    blocks.append(block)
        return blocks

    return []


def normalize(messages: list[dict[str, Any]], source_indices: list[int | None] | None = None) -> list[dict[str, Any]]:
    nested = _nested_by_part(messages)
    blocks: list[dict[str, Any]] = []
    for position, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        msg_index = source_indices[position] if source_indices is not None else position
        blocks.extend(_normalize_one(message, msg_index, nested, position))
    return blocks


NOISE_TOOLS = {
    "TodoWrite", "TodoRead", "ToolSearch", "WebSearch",
    "AskUser", "ExitSpecMode", "GenerateDroid",
}

NOISE_STRINGS = (
    "Continue from where you left off.",
    "No response requested.",
    "IMPORTANT: TodoWrite was not called yet.",
)

XML_WRAPPER_RE = re.compile(r"<(system-reminder|ide_opened_file|command-message|context-window-usage)[^>]*>[\s\S]*?</\1>")


def _is_noise_user(text: str) -> bool:
    trimmed = text.strip()
    if any(needle in trimmed for needle in NOISE_STRINGS):
        return True
    stripped = XML_WRAPPER_RE.sub("", trimmed).strip()
    return stripped == ""


def _clean_user_text(text: str) -> str:
    return XML_WRAPPER_RE.sub("", text).strip()


def filter_noise(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for block in blocks:
        kind = block.get("kind")
        if kind in ("tool_call", "tool_result") and block.get("name") in NOISE_TOOLS:
            continue
        if kind == "user":
            text = block.get("text") or ""
            if _is_noise_user(text):
                continue
            cleaned = _clean_user_text(text)
            if not cleaned:
                continue
            copy = dict(block)
            copy["text"] = cleaned
            out.append(copy)
            continue
        out.append(block)
    return out
