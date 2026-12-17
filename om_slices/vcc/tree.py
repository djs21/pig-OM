"""VCC branch summaries for the PiG ``session_before_tree`` event."""
from __future__ import annotations

from typing import Any

import pig_sdk

from om_kernel.entries import live_message_from_entry, to_summary_message
from om_kernel.runtime import Runtime, debug_log

from .compile import _session_global_index
from .cut import (
    DEFAULT_CHARS_PER_TOKEN,
    apply_context_edits,
    collect_live_messages,
    is_skipped_custom,
)
from .summary import compile_ranked


def _cwd_of(ctx: Any) -> str:
    try:
        value = ctx.cwd
        if isinstance(value, str) and value:
            return value
    except Exception:
        pass
    try:
        return ctx.session_manager.get_cwd()
    except Exception:
        return ""


def _cancelled(ctx: Any) -> bool:
    try:
        return bool(ctx.is_cancelled())
    except Exception:
        return False


def _prep_value(preparation: dict[str, Any], camel: str, snake: str) -> Any:
    return preparation[camel] if camel in preparation else preparation.get(snake)


def _compaction_previous_summary(entry: dict[str, Any]) -> str | None:
    details = entry.get("details")
    if not isinstance(details, dict):
        return None
    compactor = details.get("compactor")
    if compactor == "pi-vcc":
        summary = entry.get("summary")
        return summary if isinstance(summary, str) else None
    if compactor == "observational-memory":
        vcc_summary = details.get("omVccSummary")
        if isinstance(vcc_summary, str):
            return vcc_summary
        if details.get("mode") in ("vcc", "hybrid"):
            summary = entry.get("summary")
            return summary if isinstance(summary, str) else None
    return None


def _project_entries(entries_to_summarize: list[dict[str, Any]], previous_summary: str | None) -> list[dict[str, Any]]:
    if previous_summary is not None:
        return [
            {"sourceEntry": item["entry"], "messages": [item["message"]]}
            for item in collect_live_messages(entries_to_summarize)
        ]
    if any(entry.get("type") == "context_edit" for entry in entries_to_summarize):
        projected = apply_context_edits(entries_to_summarize)
        result: list[dict[str, Any]] = []
        for entry in projected:
            message = live_message_from_entry(entry)
            if message:
                result.append({"sourceEntry": entry, "messages": [message]})
        return result
    result = []
    for entry in entries_to_summarize:
        if entry.get("type") == "compaction":
            summary = entry.get("summary")
            message = {
                "role": "compactionSummary",
                "summary": summary if isinstance(summary, str) else "",
                "tokensBefore": entry.get("tokensBefore"),
                "timestamp": entry.get("timestamp"),
            }
        else:
            message = live_message_from_entry(entry)
        if message:
            result.append({"sourceEntry": entry, "messages": [message]})
    return result


def handle_before_tree(ctx: Any, runtime: Runtime, data: Any) -> dict[str, Any] | None:
    payload = data if isinstance(data, dict) else {}
    prep = payload.get("preparation")
    if not isinstance(prep, dict):
        return None
    entries_to_summarize = _prep_value(prep, "entriesToSummarize", "entries_to_summarize")
    if not isinstance(entries_to_summarize, list):
        return None
    entries_to_summarize = [entry for entry in entries_to_summarize if isinstance(entry, dict)]
    user_wants = bool(_prep_value(prep, "userWantsSummary", "user_wants_summary"))
    custom_instructions = _prep_value(prep, "customInstructions", "custom_instructions")
    replace_instructions = _prep_value(prep, "replaceInstructions", "replace_instructions")
    if not user_wants or custom_instructions is not None or replace_instructions or not entries_to_summarize:
        return None
    cfg = runtime.config
    if not cfg.summarize_branches:
        return None
    if _cancelled(ctx):
        return {"cancel": True}

    previous_summary: str | None = None
    for entry in reversed(entries_to_summarize):
        if entry.get("type") != "compaction":
            continue
        previous_summary = _compaction_previous_summary(entry)
        break

    projected = _project_entries(entries_to_summarize, previous_summary)
    global_index = _session_global_index(ctx)
    messages: list[dict[str, Any]] = []
    source_indices: list[int | None] = []
    for group in projected:
        source_entry = group.get("sourceEntry") or {}
        for message in group.get("messages") or []:
            if is_skipped_custom(message, cfg.skip_custom_types):
                continue
            converted = to_summary_message(message)
            if not converted:
                continue
            messages.append(converted)
            source_indices.append(global_index.get(source_entry.get("id")))

    summary = compile_ranked(
        messages,
        source_indices=source_indices,
        previous_summary=previous_summary,
        track_commands=cfg.track_commands,
        ranking={"maxBriefChars": round(cfg.vcc_brief_budget_tokens * DEFAULT_CHARS_PER_TOKEN)},
    )
    debug_log(cfg, "tree.summary", {
        "entries": len(entries_to_summarize),
        "messages": len(messages),
        "previousSummaryUsed": previous_summary is not None,
        "summaryLength": len(summary),
    })
    return {"summary": {"summary": summary or "No content to summarize."}}


def register(ext: Any, runtime: Runtime) -> None:
    def on_before_tree(ctx: Any, data: Any) -> dict[str, Any] | None:
        try:
            runtime.ensure_config(_cwd_of(ctx))
            return handle_before_tree(ctx, runtime, data if isinstance(data, dict) else {})
        except Exception as error:
            debug_log(runtime.config, "tree.before_tree_error", {"error": str(error)})
            return None

    ext.on_event(pig_sdk.EVENT_SESSION_BEFORE_TREE, on_before_tree)
