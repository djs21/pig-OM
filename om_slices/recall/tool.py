"""Unified `recall` tool: OM memory ids + VCC session recall."""
from __future__ import annotations

from typing import Any

from om_slices.memory.records import is_memory_id

from .memory import lookup_memory_id
from .request import DROPPED_KEY, normalize_tool_params, parse_tool_request
from .run import run_recall

TOOL_NAME = "recall"

DESCRIPTION = "\n".join([
    "Recall exact evidence for compacted memory or earlier parts of this session.",
    "Use it before saying the context is gone.",
    "",
    "Two ways to call:",
    "- id: 12-character lowercase hex observation/reflection id from compacted memory,",
    "  /om:view, or a previous recall result. Returns the memory text and its source entries.",
    "- Session recall, one action per call:",
    "  * query: keyword search (regex works), 5 results per page.",
    "  * range: [from, to]: entries #from..#to in order, 20 per page.",
    "  * expand: [N, ...]: full text of those entries.",
    "  * mode: 'touched': files worked on, with entry indices.",
    "  * query '#N:path': file content from entry N ('#N:path:full' for all lines).",
    "",
    "Add to session recall:",
    "- page: next page of query, range or touched results.",
    "- scope: 'lineage' (default) reads the current conversation path; 'all' also",
    "  reads edited or retried branches.",
    "",
    "#N is the number shown in summary refs like (#12) and in recall results.",
    "A result marked [ext:<type>] is an extension-added message shown under a",
    "neighbouring entry's #N; expand:[N] shows that entry and the message.",
    "Only the current session is searchable. One result is capped at 50 KB.",
])

PROMPT_SNIPPET = (
    "Recall exact evidence for compacted memory ids (12-hex), or earlier session context: "
    "query (search), range:[from, to], expand:[N], mode:'touched', query '#N:path'."
)

PROMPT_GUIDELINES = [
    "Use recall id when compacted memory shows an observation/reflection id and exact source context matters.",
    "For session recall pick one action per call: query, range, expand, mode:'touched', or '#N:path' drill-down.",
    "Prefer a narrow query or a small range before expanding many entries; one result is capped at 50 KB.",
]

PARAMETERS = {
    "type": "object",
    "properties": {
        "id": {
            "type": "string",
            "description": "12-character lowercase hex observation or reflection id from compacted memory.",
        },
        "query": {
            "type": "string",
            "description": (
                "Session recall search, in plain keywords (regex works). Multi-word queries are ranked. "
                "'#N:path' instead shows a file's content from entry N."
            ),
        },
        "range": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 2,
            "maxItems": 2,
            "description": "[from, to]: every entry from #from to #to inclusive, 20 per page.",
        },
        "expand": {
            "type": "array",
            "items": {"type": "number"},
            "description": "#N indices to return full content for.",
        },
        "page": {
            "type": "number",
            "description": "Page number (1-based) for query, range or touched results. Default: 1.",
        },
        "scope": {
            "type": "string",
            "enum": ["lineage", "all"],
            "description": "Default 'lineage' covers the active path; 'all' also reads edited/retried branches.",
        },
        "mode": {
            "type": "string",
            "enum": ["hybrid", "touched"],
            "description": "hybrid (default) = normal recall; touched = files worked on with entry indices.",
        },
    },
}


def _cwd_of(ctx: Any) -> str | None:
    try:
        manager = getattr(ctx, "session_manager", None)
        if manager is not None:
            cwd = manager.get_cwd()
            if isinstance(cwd, str):
                return cwd
    except Exception:
        pass
    try:
        cwd = getattr(ctx, "cwd", None)
        return cwd if isinstance(cwd, str) else None
    except Exception:
        return None


def _tool_result(text: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "details": details or {}}


def execute_recall(ctx: Any, raw_args: Any, runtime: Any = None) -> dict[str, Any]:
    cwd = _cwd_of(ctx)
    if runtime is not None:
        cfg = runtime.ensure_config(cwd)
    else:
        from om_kernel.settings import load_config
        cfg = load_config(cwd)
    params = normalize_tool_params(raw_args)

    memory_id = params.get("id")
    if isinstance(memory_id, str) and memory_id.strip():
        trimmed = memory_id.strip()
        if is_memory_id(trimmed):
            found = lookup_memory_id(ctx, trimmed)
            return _tool_result(found["text"], found["details"])
        has_vcc_action = any(
            params.get(key) not in (None, "", [])
            for key in ("query", "range", "expand", "mode")
        )
        if not has_vcc_action:
            found = lookup_memory_id(ctx, trimmed)
            return _tool_result(found["text"], found["details"])
        params = dict(params)
        params.pop("id", None)
        dropped = list(params.get(DROPPED_KEY) or [])
        dropped.append(f'id "{trimmed}" (not a 12-hex memory id)')
        params[DROPPED_KEY] = dropped

    request = parse_tool_request(params)
    text = run_recall(ctx, request, skip_custom_types=cfg.skip_custom_types, cwd=cwd)
    details = {
        "kind": "vcc_recall",
        "scope": request["scope"],
        "action": request["action"]["kind"],
    }
    if request.get("dropped"):
        details["dropped"] = request["dropped"]
    if request.get("ignored"):
        details["ignored"] = request["ignored"]
    return _tool_result(text, details)


def register(ext: Any, runtime: Any = None) -> None:
    def handler(ctx: Any, args: dict[str, Any]) -> dict[str, Any]:
        try:
            return execute_recall(ctx, args, runtime)
        except Exception as exc:
            message = f"Recall failed: {exc}"
            return _tool_result(message, {"kind": "vcc_recall", "error": str(exc)})

    ext.tool(
        TOOL_NAME,
        DESCRIPTION,
        PARAMETERS,
        handler,
        prompt_snippet=PROMPT_SNIPPET,
        prompt_guidelines=PROMPT_GUIDELINES,
        prepare_arguments=normalize_tool_params,
    )
