"""Event payload normalization and small helpers for compaction hooks."""
from __future__ import annotations

from typing import Any


def cwd_of(ctx: Any) -> str:
    try:
        value = ctx.cwd
        if isinstance(value, str) and value:
            return value
    except Exception:
        pass
    try:
        value = ctx.session_manager.get_cwd()
        if isinstance(value, str):
            return value
    except Exception:
        pass
    return ""


def _prep_alias(prep: dict[str, Any], camel: str, snake: str) -> Any:
    if camel in prep:
        return prep[camel]
    return prep.get(snake)


def normalize_preparation(preparation: Any) -> dict[str, Any]:
    prep = dict(preparation) if isinstance(preparation, dict) else {}
    aliases = (
        ("firstKeptEntryId", "first_kept_entry_id"),
        ("tokensBefore", "tokens_before"),
        ("previousSummary", "previous_summary"),
        ("fileOps", "file_ops"),
    )
    for camel, snake in aliases:
        if camel not in prep and snake in prep:
            prep[camel] = prep[snake]
    file_ops = prep.get("fileOps")
    if isinstance(file_ops, dict):
        normalized_ops = dict(file_ops)
        for camel, snake in (
            ("readFiles", "read"),
            ("modifiedFiles", "modified"),
            ("createdFiles", "created"),
        ):
            if camel not in normalized_ops and snake in file_ops:
                normalized_ops[camel] = file_ops[snake]
        prep["fileOps"] = normalized_ops
    return prep


def tokens_before_from(prep: dict[str, Any]) -> int:
    value = prep.get("tokensBefore")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return max(0, int(value))
    return 0


def first_kept_from(prep: dict[str, Any]) -> str:
    value = prep.get("firstKeptEntryId")
    return value if isinstance(value, str) else ""


def context_window_of(ctx: Any, runtime: Any) -> int | None:
    try:
        window = runtime.context_window(ctx)
        if isinstance(window, int) and window > 0:
            return window
    except Exception:
        pass
    try:
        info = ctx.get_model_info()
        if isinstance(info, dict):
            window = info.get("contextWindow")
            if isinstance(window, int) and window > 0:
                return window
    except Exception:
        pass
    try:
        info = ctx.model
        if isinstance(info, dict):
            window = info.get("contextWindow")
            if isinstance(window, int) and window > 0:
                return window
    except Exception:
        pass
    return None


def is_cancelled(ctx: Any) -> bool:
    try:
        return bool(ctx.is_cancelled())
    except Exception:
        return False


def gap_label(gap: Any) -> str:
    if not isinstance(gap, dict):
        return "unobserved source entries"
    count = gap.get("entryCount", 0)
    tokens = gap.get("tokens", 0)
    return f"{count} source entr{'y' if count == 1 else 'ies'} (~{int(tokens):,} tokens)"


def build_event(ctx: Any, runtime: Any, data: Any) -> dict[str, Any]:
    payload = data if isinstance(data, dict) else {}
    prep = normalize_preparation(payload.get("preparation"))
    branch = payload.get("branchEntries")
    if not isinstance(branch, list):
        branch = payload.get("branch_entries")
    if not isinstance(branch, list):
        try:
            branch = ctx.get_branch()
        except Exception:
            branch = []
    custom = payload.get("customInstructions", payload.get("custom_instructions"))
    reason = payload.get("reason")
    will_retry = payload.get("willRetry", payload.get("will_retry"))
    return {
        "preparation": prep,
        "preparation_raw": payload.get("preparation") if isinstance(payload.get("preparation"), dict) else prep,
        "branch_entries": [entry for entry in (branch or []) if isinstance(entry, dict)],
        "custom_instructions": custom if isinstance(custom, str) else None,
        "reason": reason if isinstance(reason, str) else None,
        "will_retry": bool(will_retry),
        "tokens_before": tokens_before_from(prep),
        "first_kept_entry_id": first_kept_from(prep),
        "context_window": context_window_of(ctx, runtime),
    }
