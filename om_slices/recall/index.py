"""VCC recall index: session-global #N numbering and entry rendering."""
from __future__ import annotations

from typing import Any

from om_kernel.entries import text_of
from om_kernel.text import clip

from om_slices.vcc.content import (
    TOOL_ARG_CHARS,
    extract_paths,
    nested_calls_of,
    nested_record_incomplete,
    summarize_tool_args,
)

RECALL_COMMAND_TYPE = "vcc-recall"
RECALL_TOOL_NAMES = ("recall", "vcc_recall")
NESTED_ERROR_CHARS = 100


def is_counted_message_entry(entry: Any) -> bool:
    return isinstance(entry, dict) and entry.get("type") == "message" and entry.get("message") is not None


def is_extension_message_entry(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and entry.get("type") == "custom_message"
        and entry.get("customType") != RECALL_COMMAND_TYPE
    )


class GlobalIndexBuilder:
    """One-entry-at-a-time builder for the global #N index space.

    Mirrors pi-vcc's createGlobalIndexBuilder: counted message entries consume
    an index (including system entries), non-counted extension messages attach
    to the entry they followed / the first shown entry after them.
    """

    def __init__(self) -> None:
        self.by_id: dict[str, int] = {}
        self.ambiguous: set[str] = set()
        self.shown_at: dict[str, int] = {}
        self.seen: set[str] = set()
        self.waiting: dict[str, list[str]] = {}
        self.placed: set[str] = set()
        self.message_index = 0

    @staticmethod
    def _usable_id(entry: Any) -> str | None:
        value = entry.get("id") if isinstance(entry, dict) else None
        return value if isinstance(value, str) and value else None

    def _set_ref(self, entry_id: str, index: int) -> None:
        if entry_id in self.by_id or entry_id in self.ambiguous:
            self.by_id.pop(entry_id, None)
            self.ambiguous.add(entry_id)
        else:
            self.by_id[entry_id] = index

    def _set_shown_at(self, entry_id: str | None, index: int | None) -> None:
        if not entry_id:
            return
        if entry_id in self.seen:
            self.shown_at.pop(entry_id, None)
            return
        self.seen.add(entry_id)
        if index is not None:
            self.shown_at[entry_id] = index

    def _wait(self, entry_id: str | None, repeated: bool, ids: list[str]) -> None:
        if not entry_id:
            return
        if repeated:
            self.waiting.pop(entry_id, None)
        elif ids:
            self.waiting[entry_id] = ids

    def add(self, entry: Any) -> dict[str, Any]:
        entry = entry if isinstance(entry, dict) else {}
        entry_id = self._usable_id(entry)
        parent_id = entry.get("parentId") if isinstance(entry.get("parentId"), str) else None
        parent_at = self.shown_at.get(parent_id) if parent_id is not None else None
        carried = list(self.waiting.get(parent_id, [])) if parent_id is not None else []
        repeated = entry_id is not None and entry_id in self.seen

        if not is_counted_message_entry(entry):
            self._set_shown_at(entry_id, parent_at)
            own = entry_id if entry_id and is_extension_message_entry(entry) else None
            if parent_at is not None:
                if own:
                    self._set_ref(own, parent_at)
                return {"after": parent_at}
            if own and repeated:
                self.by_id.pop(own, None)
                self.ambiguous.add(own)
            self._wait(entry_id, repeated, [*carried, *( [own] if own else [])])
            return {}

        index = self.message_index
        self.message_index += 1
        if entry_id:
            self._set_ref(entry_id, index)
        message = entry.get("message")
        if isinstance(message, dict) and message.get("role") == "system":
            self._set_shown_at(entry_id, parent_at)
            if parent_at is None:
                self._wait(entry_id, repeated, carried)
            return {"index": index}
        self._set_shown_at(entry_id, index)
        before = [item for item in carried if item not in self.placed and item not in self.ambiguous]
        for item in before:
            self.placed.add(item)
            self._set_ref(item, index)
        place: dict[str, Any] = {"index": index}
        if before:
            place["before"] = before
        return place

    def mapping(self) -> dict[str, int]:
        return dict(self.by_id)


def build_global_index_by_id(entries: list[dict[str, Any]]) -> dict[str, int]:
    builder = GlobalIndexBuilder()
    for entry in entries:
        builder.add(entry)
    return builder.mapping()


def get_session_global_index_by_id(source: Any) -> dict[str, int]:
    """Canonical #N map from the active session entries."""
    entries: list[Any] | None = None
    manager = getattr(source, "session_manager", None)
    candidates = []
    if manager is not None:
        candidates.append(lambda: manager.get_entries())
    if hasattr(source, "get_entries"):
        candidates.append(lambda: source.get_entries())
    for read in candidates:
        try:
            value = read()
            if isinstance(value, list):
                entries = [entry for entry in value if isinstance(entry, dict)]
                break
        except Exception:
            continue
    if entries is None:
        return {}
    return build_global_index_by_id(entries)


def _nested_calls_line(message: dict[str, Any], full: bool) -> str:
    calls = nested_calls_of(message)
    if not calls:
        return ""
    items: list[str] = []
    for call in calls:
        error = call.get("error")
        if isinstance(error, str) and not full and len(error) > NESTED_ERROR_CHARS:
            error = error[:NESTED_ERROR_CHARS] + "…"
        status_text = ""
        if call.get("status") == "error":
            status_text = f" [error{': ' + error if error else ''}]"
        elif call.get("status"):
            status_text = f" [{call['status']}]"
        items.append(f"{call['name']}({summarize_tool_args(call.get('args') or {}, full)}){status_text}")
    text = ", ".join(items)
    line = text if full or len(text) <= TOOL_ARG_CHARS else text[:TOOL_ARG_CHARS] + "…"
    incomplete = " [record incomplete]" if nested_record_incomplete(message) else ""
    return f"calls: {line}{incomplete}"


def _tool_calls_text(content: Any, full: bool) -> str:
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "toolCall":
            args = part.get("arguments") if isinstance(part.get("arguments"), dict) else {}
            parts.append(f"{part.get('name') or ''}({summarize_tool_args(args, full)})")
    return ", ".join(parts)


def _files_from_content(content: Any) -> list[str]:
    if not isinstance(content, list):
        return []
    result: list[str] = []
    for part in content:
        if isinstance(part, dict) and part.get("type") == "toolCall":
            args = part.get("arguments") if isinstance(part.get("arguments"), dict) else {}
            result.extend(extract_paths(args))
    return result


def render_message(message: dict[str, Any], index: int, full: bool = False) -> dict[str, Any]:
    role = message.get("role")
    content = message.get("content")
    if role == "user":
        text = text_of(content)
        return {"index": index, "role": "user", "summary": text if full else clip(text, 300)}
    if role == "toolResult":
        text = text_of(content)
        text = text if full else clip(text, 200)
        calls = _nested_calls_line(message, full)
        tool_name = message.get("toolName") or "unknown"
        summary = f"[{tool_name}] " + (f"{calls}\n" if calls else "") + text
        return {"index": index, "role": "tool_result", "summary": summary}
    if role == "bashExecution":
        command = message.get("command") or ""
        output = message.get("output") or ""
        combined = f"$ {command}\n{output}"
        return {"index": index, "role": "bash", "summary": combined if full else clip(combined, 300)}
    text = text_of(content)
    text = text if full else clip(text, 300)
    tools = _tool_calls_text(content, full)
    files = _files_from_content(content)
    summary = f"{tools}\n{text}" if tools else text
    rendered: dict[str, Any] = {"index": index, "role": "assistant", "summary": summary}
    if files:
        rendered["files"] = files
    return rendered


def render_extension_message(entry: dict[str, Any], index: int, full: bool = False) -> dict[str, Any] | None:
    text = text_of(entry.get("content"))
    if not text.strip():
        return None
    custom_type = entry.get("customType")
    role = f"ext:{custom_type if isinstance(custom_type, str) and custom_type else 'unknown'}"
    return {
        "index": index,
        "role": role,
        "summary": text if full else clip(text, 300),
        "attached": True,
    }


def extension_raw_message(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "role": "custom",
        "customType": entry.get("customType"),
        "content": entry.get("content"),
    }


def load_messages_from_entries(
    entries: list[dict[str, Any]],
    *,
    full: bool = False,
    allowed_entry_ids: set[str] | None = None,
    skip_custom_types: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    rendered: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []
    builder = GlobalIndexBuilder()
    waiting: dict[str, dict[str, Any]] = {}
    skip_types = set(skip_custom_types or ())

    def push_extension(entry: dict[str, Any], index: int) -> None:
        shown = render_extension_message(entry, index, full)
        if shown is None:
            return
        rendered.append(shown)
        messages.append(extension_raw_message(entry))

    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            continue
        place = builder.add(raw_entry)
        entry_id = raw_entry.get("id")
        on_path = allowed_entry_ids is None or entry_id in allowed_entry_ids
        if place.get("index") is None:
            if not on_path or not is_extension_message_entry(raw_entry):
                continue
            if raw_entry.get("customType") in skip_types:
                continue
            if place.get("after") is not None:
                push_extension(raw_entry, place["after"])
            elif isinstance(entry_id, str):
                waiting[entry_id] = raw_entry
            continue
        index = place["index"]
        for held_id in place.get("before", []):
            held = waiting.pop(held_id, None)
            if held is not None:
                push_extension(held, index)
        if not on_path:
            continue
        message = raw_entry.get("message")
        if not isinstance(message, dict) or message.get("role") == "system":
            continue
        rendered.append(render_message(message, index, full))
        messages.append(message)
    return {"rendered": rendered, "messages": messages}


def session_entries(ctx: Any) -> list[dict[str, Any]]:
    try:
        entries = ctx.get_entries()
        if isinstance(entries, list):
            return [entry for entry in entries if isinstance(entry, dict)]
    except Exception:
        pass
    try:
        entries = ctx.session_manager.get_entries()
        if isinstance(entries, list):
            return [entry for entry in entries if isinstance(entry, dict)]
    except Exception:
        pass
    return []


def active_lineage_ids(ctx: Any) -> set[str] | None:
    try:
        branch = ctx.get_branch()
    except Exception:
        branch = None
    if isinstance(branch, list) and branch:
        return {entry.get("id") for entry in branch if isinstance(entry, dict) and isinstance(entry.get("id"), str)}
    return None


def load_view(
    ctx: Any,
    *,
    scope: str = "lineage",
    full: bool = False,
    skip_custom_types: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    entries = session_entries(ctx)
    allowed = active_lineage_ids(ctx) if scope != "all" else None
    return load_messages_from_entries(
        entries, full=full, allowed_entry_ids=allowed, skip_custom_types=skip_custom_types
    )


def current_turn_indices(ctx: Any, skip_custom_types: list[str] | tuple[str, ...] | None = None) -> set[int]:
    try:
        branch = ctx.get_branch()
    except Exception:
        branch = []
    if isinstance(branch, list):
        for entry in reversed(branch):
            if not isinstance(entry, dict):
                continue
            if entry.get("type") == "compaction":
                return set()
            if entry.get("type") == "message" and isinstance(entry.get("message"), dict) and entry["message"].get("role") == "user":
                break
    loaded = load_view(ctx, scope="lineage", full=False, skip_custom_types=skip_custom_types or ())
    rendered = loaded["rendered"]
    for index in range(len(rendered) - 1, -1, -1):
        if rendered[index].get("role") != "user":
            continue
        if index < len(rendered) - 1:
            return {item["index"] for item in rendered[index:]}
        return set()
    return set()
