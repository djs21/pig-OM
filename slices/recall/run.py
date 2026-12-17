"""Execute a parsed recall request against session history."""
from __future__ import annotations

import json
import math
import re
from typing import Any

from .drill import expand_entry_file
from .format import TOUCHED_PAGE_SIZE, cap_output, format_recall_output, format_touched_output
from .index import current_turn_indices, load_view
from .search import get_touched_files, search_entries_detailed

SEARCH_PAGE_SIZE = 5
RANGE_PAGE_SIZE = 20
RECENT_COUNT = 25
PAIRED_RESULT_CHARS = 4000
OFF_PATH_NOTE = "Nothing on the current conversation path; showing edited or retried branches (scope:'all').\n\n"

IGNORED_REASON = {
    "drill": "a #N:path query runs alone",
    "touched": "mode:'touched' runs alone",
    "expand": "expand runs alone; send the rest in a separate call",
    "range": "range runs alone; send the rest in a separate call",
    "search": "",
    "recent": "page applies to query or range results",
}
WRITES_FILE_RE = re.compile(r"write|edit|patch", re.IGNORECASE)


class RecallView:
    def __init__(self, ctx: Any, scope: str, skip_custom_types: list[str] | tuple[str, ...] | None = None):
        self.ctx = ctx
        self.scope = scope
        self.skip_custom_types = list(skip_custom_types or ())
        self._cache: dict[bool, dict[str, Any]] = {}
        self._wide: RecallView | None = None
        self._turn: set[int] | None = None

    def load(self, full: bool = False) -> dict[str, Any]:
        if full not in self._cache:
            self._cache[full] = load_view(
                self.ctx, scope=self.scope, full=full, skip_custom_types=self.skip_custom_types
            )
        return self._cache[full]

    def widen(self) -> RecallView:
        if self.scope == "all":
            return self
        if self._wide is None:
            self._wide = RecallView(self.ctx, "all", self.skip_custom_types)
        return self._wide

    def current_turn(self) -> set[int]:
        if self._turn is None:
            self._turn = current_turn_indices(self.ctx, self.skip_custom_types)
        return self._turn


def ignored_note(request: dict[str, Any]) -> str:
    dropped = request.get("dropped") or []
    ignored = request.get("ignored") or []
    reason = IGNORED_REASON.get(request["action"]["kind"], "")
    text = ""
    if dropped:
        text += f"Ignored: {', '.join(dropped)}.\n\n"
    if ignored:
        text += f"Ignored: {', '.join(ignored)} ({reason}).\n\n"
    return text


def _scope_prefix(view: RecallView) -> str:
    return "Scope: all\n\n" if view.scope == "all" else ""


def _tool_call_ids(message: dict[str, Any] | None) -> list[str]:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return []
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [
        part["id"]
        for part in content
        if isinstance(part, dict) and part.get("type") == "toolCall" and isinstance(part.get("id"), str)
    ]


def _run_expand(indices: list[int], view: RecallView) -> str:
    pools = [view] if view.scope == "all" else [view, view.widen()]

    def lookup(index: int) -> dict[str, Any] | None:
        for candidate in pools:
            loaded = candidate.load(True)
            rendered = loaded["rendered"]
            messages = loaded["messages"]
            position = next(
                (i for i, item in enumerate(rendered) if item.get("index") == index and not item.get("attached")),
                -1,
            )
            if position >= 0:
                return {"entry": rendered[position], "raw": messages[position] if position < len(messages) else None, "view": candidate, "pos": position}
        return None

    found = [
        {"i": index, "hit": lookup(index) if isinstance(index, int) and not isinstance(index, bool) else None}
        for index in indices
    ]
    invalid = [item["i"] for item in found if item["hit"] is None]
    if invalid:
        return f"Cannot expand indices outside session history: {', '.join(str(i) for i in invalid)}"
    off_path = [f"#{item['i']}" for item in found if item["hit"]["view"] is not view]
    requested = set(indices)
    out: list[dict[str, Any]] = []
    for item in found:
        hit = item["hit"]
        entry = hit["entry"]
        raw = hit["raw"]
        candidate = hit["view"]
        pos = hit["pos"]
        loaded = candidate.load(True)
        rendered = loaded["rendered"]
        messages = loaded["messages"]
        under = [j for j, item_rendered in enumerate(rendered) if item_rendered.get("attached") and item_rendered.get("index") == entry["index"]]
        out.extend(rendered[j] for j in under if j < pos)
        out.append(entry)
        ids = set(_tool_call_ids(raw))
        j = pos + 1
        while j < len(rendered) and ids:
            raw_result = messages[j] if j < len(messages) else None
            if isinstance(raw_result, dict) and raw_result.get("role") == "assistant":
                break
            if not isinstance(raw_result, dict) or raw_result.get("role") != "toolResult":
                j += 1
                continue
            call_id = raw_result.get("toolCallId")
            if call_id not in ids:
                j += 1
                continue
            ids.discard(call_id)
            result_entry = dict(rendered[j])
            if result_entry.get("index") not in requested:
                summary = result_entry.get("summary", "")
                if len(summary) > PAIRED_RESULT_CHARS:
                    result_entry["summary"] = (
                        f"{summary[:PAIRED_RESULT_CHARS]}\n...[result of #{entry['index']} clipped at "
                        f"{PAIRED_RESULT_CHARS} of {len(summary)} chars; expand:[{result_entry['index']}] for all of it]"
                    )
                out.append(result_entry)
            j += 1
        out.extend(rendered[j] for j in under if j > pos)
    header = f"Expanded {', '.join(f'#{index}' for index in indices)}"
    note = ""
    if off_path:
        joined = ", ".join(off_path)
        verb = "is" if len(off_path) == 1 else "are"
        note = f"{joined} {verb} not on the current conversation path (edited or retried branch).\n\n"
    return _scope_prefix(view) + note + format_recall_output(out, None, header)


def _run_range(range_value: list[Any], page: int, view: RecallView) -> str:
    if (
        len(range_value) != 2
        or not all(isinstance(value, int) and not isinstance(value, bool) for value in range_value)
        or range_value[0] < 0
        or range_value[0] > range_value[1]
    ):
        shown = json.dumps(range_value, separators=(",", ":"))
        return f"Invalid range {shown}: use range:[from, to] with two #N indices, from <= to."
    lo, hi = range_value
    scope_all = view.scope == "all"
    rendered = view.load(False)["rendered"]
    entries = [item for item in rendered if lo <= item.get("index", -1) <= hi]
    if not entries:
        if not scope_all:
            wide = view.widen()
            if any(lo <= item.get("index", -1) <= hi for item in wide.load(False)["rendered"]):
                return OFF_PATH_NOTE + _run_range(range_value, page, wide)
        last = rendered[-1] if rendered else None
        suffix = f" (last entry is #{last['index']})" if last else ""
        return f"No messages #{lo}..#{hi} in session history{suffix}."
    last_index = rendered[-1]["index"]
    clamped = hi > last_index
    if clamped:
        hi = last_index
    total_pages = math.ceil(len(entries) / RANGE_PAGE_SIZE)
    counts = f"{len(entries)} messages" + (", scope: all" if scope_all else "")
    if clamped:
        counts += f", #{hi} is the last entry"
    if page > total_pages:
        return (
            f"Page {page} is outside the available range 1-{total_pages} (#{lo}..#{hi}: {counts}). "
            f"Use a page between 1 and {total_pages}."
        )
    start = (page - 1) * RANGE_PAGE_SIZE
    header = (
        f"Range #{lo}..#{hi}, page {page}/{total_pages} ({counts})"
        if total_pages > 1
        else f"Range #{lo}..#{hi} ({counts})"
    )
    footer = ""
    if page < total_pages:
        footer = (
            f"\n--- Use range:[{lo}, {hi}] page:{page + 1}"
            f"{' scope:\'all\'' if scope_all else ''} for the next {RANGE_PAGE_SIZE} ---"
        )
    return format_recall_output(entries[start : start + RANGE_PAGE_SIZE], None, header) + footer


def _search_before(view: RecallView, query: str, skip: set[int] | None) -> dict[str, Any]:
    loaded = view.load(False)
    rendered = loaded["rendered"]
    messages = loaded["messages"]
    if not skip:
        return search_entries_detailed(rendered, messages, query)
    keep = [not (item.get("index") in skip) for item in rendered]
    kept_rendered = [item for item, include in zip(rendered, keep) if include]
    kept_messages = [item for item, include in zip(messages, keep) if include]
    return search_entries_detailed(kept_rendered, kept_messages, query)


def _run_search(query: str, page: int, view: RecallView, skip: set[int] | None) -> str:
    result = _search_before(view, query, skip)
    hits, total_before_cap, truncated = result["hits"], result["total_before_cap"], result["truncated"]
    if not hits and view.scope == "lineage":
        wide = view.widen()
        if _search_before(wide, query, skip)["hits"]:
            return OFF_PATH_NOTE + _run_search(query, page, wide, skip)
    if not hits and skip:
        loaded = view.load(False)
        in_turn = len(
            [
                hit
                for hit in search_entries_detailed(loaded["rendered"], loaded["messages"], query)["hits"]
                if hit.get("index") in skip
            ]
        )
        if in_turn > 0:
            verb = "is" if in_turn == 1 else "es are"
            return (
                f'No earlier matches for "{query}"; its {in_turn} match{verb} in the current turn, '
                "which is already in your context."
            )
    total_pages = math.ceil(len(hits) / SEARCH_PAGE_SIZE)
    scope_suffix = " (scope: all)" if view.scope == "all" else ""
    truncation_note = (
        f" — showing {len(hits)} of {total_before_cap} matches, refine your query for more precise results"
        if truncated
        else ""
    )
    if hits and page > total_pages:
        hint = (
            f"Use a page between 1 and {total_pages}."
            if truncated
            else f"Use a page between 1 and {total_pages}, or refine your query."
        )
        return (
            f"Page {page} is outside the available range 1-{total_pages} "
            f"({len(hits)} matches{scope_suffix}{truncation_note}). {hint}"
        )
    start = (page - 1) * SEARCH_PAGE_SIZE
    page_hits = hits[start : start + SEARCH_PAGE_SIZE]
    header = (
        f"Page {page}/{total_pages} ({len(hits)} total matches{scope_suffix}{truncation_note})"
        if total_pages > 1
        else f"{len(hits)} matches{scope_suffix}{truncation_note}"
    )
    around = ""
    if page_hits:
        first = page_hits[0]["index"]
        scope_note = " (with scope:'all')" if view.scope == "all" else ""
        around = (
            f"\n--- Read around a hit: range:[{max(0, first - 3)}, {first + 3}]; "
            f"full text: expand:[{first}]{scope_note} ---"
        )
    footer = ""
    if page < total_pages:
        scope_note = " with scope:'all'" if view.scope == "all" else ""
        footer = f"\n--- Use page:{page + 1}{scope_note} for more results ---"
    return format_recall_output(page_hits, query, header) + around + footer


def _run_touched(page: int | None, view: RecallView, cwd: str | None) -> str:
    loaded = view.load(False)
    rendered, messages = loaded["rendered"], loaded["messages"]
    touched = get_touched_files(messages, rendered)
    text = format_touched_output(touched, page, cwd=cwd)
    start = (max(1, page or 1) - 1) * TOUCHED_PAGE_SIZE
    for item in touched[start : start + TOUCHED_PAGE_SIZE]:
        write = next(
            (
                entry
                for entry in reversed(item.get("entries", []))
                if entry.get("drillable") is not False and WRITES_FILE_RE.search(entry.get("toolName", ""))
            ),
            None,
        )
        if write is None:
            continue
        name = item["path"].replace("\\", "/").rstrip("/").split("/")[-1]
        return f"{text}\n--- File content at an entry: query:'#{write['index']}:{name}' ---"
    return text


def _run_drill(target: dict[str, Any], view: RecallView) -> str:
    scope_all = view.scope == "all"
    off_path = not scope_all and not any(
        item.get("index") == target["index"] for item in view.load(False)["rendered"]
    )
    loaded = load_view(view.ctx, scope="all", full=True, skip_custom_types=None)
    text = expand_entry_file(
        loaded,
        target["index"],
        target["pathPattern"],
        full=bool(target.get("full")),
        offset=target.get("offset"),
        limit=target.get("limit"),
    )
    return (OFF_PATH_NOTE if off_path else "") + text


def _run_action(request: dict[str, Any], view: RecallView, cwd: str | None) -> str:
    action = request["action"]
    kind = action["kind"]
    if kind == "drill":
        return _run_drill(action["target"], view)
    if kind == "touched":
        return _run_touched(action.get("page"), view, cwd)
    if kind == "expand":
        return _run_expand(action["indices"], view)
    if kind == "range":
        return _run_range(action["range"], action["page"], view)
    if kind == "search":
        return _run_search(action["query"], action["page"], view, view.current_turn())
    rendered = view.load(False)["rendered"]
    query = action.get("query")
    return (
        _scope_prefix(view)
        + format_recall_output(rendered[-RECENT_COUNT:], query if query and query.strip() else None)
    )


def run_recall(
    ctx: Any,
    request: dict[str, Any],
    *,
    skip_custom_types: list[str] | tuple[str, ...] | None = None,
    cwd: str | None = None,
) -> str:
    view = RecallView(ctx, request.get("scope", "lineage"), skip_custom_types)
    try:
        if cwd is None:
            manager = getattr(ctx, "session_manager", None)
            cwd = manager.get_cwd() if manager is not None and hasattr(manager, "get_cwd") else getattr(ctx, "cwd", None)
    except Exception:
        cwd = getattr(ctx, "cwd", None)
    return cap_output(ignored_note(request) + _run_action(request, view, cwd))
