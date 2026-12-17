"""Session entry and message helpers shared across slices.

PiG persists an append-only JSONL entry tree. A branch is a root-to-leaf list of
entries (message, custom, custom_message, branch_summary, compaction, ...).
These helpers render and convert those entries without depending on any slice.
"""
from __future__ import annotations

import math
from typing import Any

from .text import estimate_entry_tokens, estimate_string_tokens, format_recall_timestamp, format_timestamp, sanitize

SOURCE_ENTRY_TYPES = ("message", "custom_message", "branch_summary")
CUT_POINT_ROLES = ("user", "assistant", "bashExecution", "custom", "branchSummary", "compactionSummary")

SOURCE_OMISSION_MARKER = (
    "\n\n[… middle omitted: source exceeds observer input budget; "
    "original source remains in the session ledger …]\n\n"
)


def is_source_entry(entry: dict[str, Any]) -> bool:
    return entry.get("type") in SOURCE_ENTRY_TYPES


def is_cut_point_entry(entry: dict[str, Any]) -> bool:
    if entry.get("type") == "compaction":
        return False
    role = None
    if entry.get("type") == "message" and isinstance(entry.get("message"), dict):
        role = entry["message"].get("role")
    elif entry.get("type") == "custom_message":
        role = "custom"
    elif entry.get("type") == "branch_summary":
        role = "branchSummary"
    return role in CUT_POINT_ROLES


def text_parts(content: Any) -> list[str]:
    if not content:
        return []
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)]
    return []


def text_of(content: Any) -> str:
    return "\n".join(text_parts(content))


def text_only(content: Any) -> str:
    return text_of(content)


def text_and_placeholders(
    content: Any,
    *,
    include_thinking: bool = False,
    omit_redacted_thinking: bool = True,
) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "[non-text content omitted]"
    parts: list[str] = []
    for block in content:
        if not isinstance(block, dict):
            parts.append("[non-text content omitted]")
            continue
        kind = block.get("type")
        if kind == "text" and isinstance(block.get("text"), str):
            parts.append(block["text"])
        elif kind == "thinking":
            if omit_redacted_thinking and block.get("redacted") is True:
                continue
            if include_thinking and isinstance(block.get("thinking"), str):
                parts.append(f"[thinking: {block['thinking']}]")
            else:
                parts.append("[non-text content omitted]")
        elif kind == "toolCall" and isinstance(block.get("name"), str):
            import json

            args = block.get("arguments", {})
            try:
                args_text = json.dumps(args if args is not None else {}, ensure_ascii=False)
            except Exception:
                args_text = "{}"
            parts.append(f"[{block['name']}({args_text})]")
        else:
            parts.append("[non-text content omitted]")
    return "\n".join(parts)


def serialize_conversation(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        time = format_timestamp(msg.get("timestamp"))
        role = msg.get("role")
        if role == "user":
            lines.append(f"[User @ {time}]: {text_only(msg.get('content'))}")
        elif role == "assistant":
            body = "\n".join(
                line for line in text_and_placeholders(msg.get("content"), include_thinking=True).split("\n") if line
            )
            if not body:
                continue
            lines.append(f"[Assistant @ {time}]: {body}")
        else:
            tool_name = msg.get("toolName") or "unknown"
            lines.append(f"[Tool result for {tool_name} @ {time}]: {text_only(msg.get('content'))}")
    return "\n\n".join(lines)


def render_custom_message(entry: dict[str, Any], *, recall_format: bool) -> str:
    time = format_recall_timestamp(entry.get("timestamp")) if recall_format else format_timestamp(entry.get("timestamp"))
    content = entry.get("content")
    if recall_format:
        text = text_and_placeholders(content)
    elif isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(text_parts(content))
    else:
        text = ""
    custom_type = entry.get("customType")
    if recall_format:
        origin = f"Custom message ({custom_type})" if custom_type else "Custom message"
        return f"[{origin} @ {time}]: {text}"
    tag = f"Custom ({custom_type})" if custom_type else "Custom"
    return f"[{tag} @ {time}]: {text}"


def serialize_branch_entries(entries: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for entry in entries:
        kind = entry.get("type")
        if kind == "message" and isinstance(entry.get("message"), dict):
            rendered = serialize_conversation([entry["message"]])
            if rendered:
                blocks.append(rendered)
        elif kind == "custom_message":
            blocks.append(render_custom_message(entry, recall_format=False))
        elif kind == "branch_summary" and isinstance(entry.get("summary"), str):
            time = format_timestamp(entry.get("timestamp"))
            blocks.append(f"[Branch summary @ {time}]: {entry['summary']}")
    return "\n\n".join(blocks)


def _truncate_source_block(label: str, rendered: str, max_tokens: int) -> str | None:
    required = f"{label}\n{SOURCE_OMISSION_MARKER}"
    if estimate_string_tokens(required) > max_tokens:
        return None
    full = f"{label}\n{rendered}"
    if estimate_string_tokens(full) <= max_tokens:
        return full
    max_chars = max(1, max_tokens * 4)
    fixed = f"{label}\n{SOURCE_OMISSION_MARKER}"
    retained = max_chars - len(fixed)
    head = math.ceil(retained / 2)
    tail = retained - head
    return f"{label}\n{rendered[:head]}{SOURCE_OMISSION_MARKER}{rendered[-tail:] if tail > 0 else ''}"


def serialize_source_addressed_branch_entries(
    entries: list[dict[str, Any]],
    *,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    blocks: list[str] = []
    source_ids: list[str] = []
    truncated_ids: list[str] = []
    estimated = 0

    for entry in entries:
        entry_id = entry.get("id")
        if not entry_id or not is_source_entry(entry):
            continue
        rendered = serialize_branch_entries([entry])
        if not rendered.strip():
            continue
        label = f"[Source entry id: {entry_id}]"
        block = f"{label}\n{rendered}"
        separator = "\n\n" if blocks else ""
        block_tokens = estimate_string_tokens(f"{separator}{block}")
        if max_tokens is not None and estimated + block_tokens > max_tokens:
            if blocks:
                break
            excerpt = _truncate_source_block(label, rendered, max_tokens)
            if excerpt is None:
                break
            blocks.append(excerpt)
            source_ids.append(entry_id)
            truncated_ids.append(entry_id)
            estimated = estimate_string_tokens(excerpt)
            break
        blocks.append(block)
        source_ids.append(entry_id)
        estimated += block_tokens

    text = "\n\n".join(blocks)
    return {
        "text": text,
        "sourceEntryIds": source_ids,
        "estimatedTokens": estimate_string_tokens(text),
        "truncatedSourceEntryIds": truncated_ids,
    }


def render_recall_source_entry(entry: dict[str, Any]) -> str | None:
    kind = entry.get("type")
    if kind == "message":
        msg = entry.get("message")
        if not isinstance(msg, dict):
            return None
        time = format_recall_timestamp(msg.get("timestamp"), entry.get("timestamp"))
        role = msg.get("role")
        if role == "user":
            return f"[User @ {time}]: {text_and_placeholders(msg.get('content'))}"
        if role == "assistant":
            body = "\n".join(line for line in text_and_placeholders(msg.get("content"), include_thinking=True).split("\n") if line)
            return f"[Assistant @ {time}]: {body}" if body else None
        tool_name = msg.get("toolName") or "unknown"
        return f"[Tool result: {tool_name} @ {time}]: {text_and_placeholders(msg.get('content'))}"
    if kind == "custom_message":
        return render_custom_message(entry, recall_format=True)
    if kind == "branch_summary" and isinstance(entry.get("summary"), str):
        time = format_recall_timestamp(entry.get("timestamp"))
        return f"[Branch summary @ {time}]: {entry['summary']}"
    return None


def render_recall_source_entries(entries: list[dict[str, Any]]) -> str:
    blocks = []
    for entry in entries:
        rendered = render_recall_source_entry(entry)
        if rendered is not None and rendered.strip():
            blocks.append(rendered)
    return "\n\n".join(blocks)


def source_origin_and_qualifiers(entry: dict[str, Any]) -> dict[str, Any]:
    kind = entry.get("type")
    if kind == "message" and isinstance(entry.get("message"), dict):
        msg = entry["message"]
        time = format_recall_timestamp(msg.get("timestamp"), entry.get("timestamp"))
        role = msg.get("role")
        if role == "user":
            return {"origin": "User", "timestamp": time, "qualifiers": []}
        if role == "assistant":
            names: list[str] = []
            content = msg.get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "toolCall" and isinstance(block.get("name"), str):
                        if block["name"] not in names:
                            names.append(block["name"])
            return {
                "origin": "Assistant",
                "timestamp": time,
                "qualifiers": [f"tool calls: {', '.join(names)}"] if names else [],
            }
        tool_name = msg.get("toolName") or "unknown"
        return {"origin": f"Tool result: {tool_name}", "timestamp": time, "qualifiers": []}
    if kind == "custom_message":
        custom_type = entry.get("customType")
        return {
            "origin": "Custom message",
            "timestamp": format_recall_timestamp(entry.get("timestamp")),
            "qualifiers": [f"custom: {custom_type}"] if isinstance(custom_type, str) and custom_type else [],
        }
    if kind == "branch_summary":
        return {"origin": "Branch summary", "timestamp": format_recall_timestamp(entry.get("timestamp")), "qualifiers": []}
    return {"origin": entry.get("type") or "Entry", "timestamp": format_recall_timestamp(entry.get("timestamp")), "qualifiers": []}


def source_entry_details(entry: dict[str, Any], include_content: bool) -> dict[str, Any]:
    meta = source_origin_and_qualifiers(entry)
    rendered = render_recall_source_entry(entry)
    content = None
    if rendered:
        if rendered.startswith("[") and "]:" in rendered:
            content = rendered.split("]:", 1)[1].lstrip()
        else:
            content = rendered
    result: dict[str, Any] = {
        "id": entry.get("id", ""),
        "origin": meta["origin"],
        "timestamp": meta["timestamp"],
        "tokens": estimate_entry_tokens(entry),
        "qualifiers": meta["qualifiers"],
    }
    if include_content and content:
        result["content"] = content
    return result


# -- message conversion (Pi convertToLlm subset) --------------------------------------------


def to_llm_safe(message: Any) -> list[dict[str, Any]]:
    if not isinstance(message, dict):
        return []
    role = message.get("role")
    if role in ("user", "assistant", "toolResult", "system", "bashExecution"):
        return [message]
    if role == "custom":
        content = message.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        return [{"role": "user", "content": content or [], "timestamp": message.get("timestamp")}]
    if role == "branchSummary":
        summary = message.get("summary") or ""
        return [{
            "role": "user",
            "content": [{"type": "text", "text": f"The following is a summary of a branch in the conversation:\n\n{summary}"}],
            "timestamp": message.get("timestamp"),
        }]
    if role == "compactionSummary":
        summary = message.get("summary") or ""
        return [{
            "role": "user",
            "content": [{"type": "text", "text": f"The conversation history before this point was compacted into the following summary:\n\n{summary}"}],
            "timestamp": message.get("timestamp"),
        }]
    return []


def to_summary_message(message: Any) -> dict[str, Any] | None:
    if not isinstance(message, dict):
        return None
    if message.get("role") == "bashExecution":
        return message
    converted = to_llm_safe(message)
    if not converted:
        return None
    first = dict(converted[0])
    if message.get("role") in ("custom", "branchSummary", "compactionSummary"):
        first["injected"] = True
    return first


def live_message_from_entry(entry: dict[str, Any]) -> dict[str, Any] | None:
    kind = entry.get("type")
    if kind == "message" and isinstance(entry.get("message"), dict):
        return entry["message"]
    if kind == "custom_message":
        return {
            "role": "custom",
            "customType": entry.get("customType"),
            "content": entry.get("content"),
            "display": entry.get("display"),
            "details": entry.get("details"),
            "timestamp": entry.get("timestamp"),
        }
    if kind == "branch_summary":
        return {
            "role": "branchSummary",
            "summary": entry.get("summary"),
            "fromId": entry.get("fromId"),
            "content": None,
            "timestamp": entry.get("timestamp"),
        }
    return None


def message_text_for_search(message: Any) -> str:
    """Sanitized text content for search/rendering (string content joined)."""
    if not isinstance(message, dict):
        return ""
    return sanitize(text_of(message.get("content")))
