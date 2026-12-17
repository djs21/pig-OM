"""VCC-mode compaction flow (deterministic, zero worker LLM calls)."""
from __future__ import annotations

from typing import Any

from om_kernel.runtime import Runtime, debug_log, notify
from om_kernel.text import estimate_string_tokens

from om_slices.vcc.compile import compile_vcc_compaction, format_compaction_stats

from .event import is_cancelled

CANCEL_MESSAGES = {
    "no_live_messages": "Nothing to compact (no live messages)",
    "too_few_live_messages": "Too few messages to compact",
}


def run_vcc_flow(ctx: Any, runtime: Runtime, event: dict[str, Any]) -> dict[str, Any] | None:
    cfg = runtime.config
    entries = list(event.get("branch_entries") or [])
    result = compile_vcc_compaction(
        ctx,
        cfg,
        entries,
        event.get("preparation") or {},
        event.get("custom_instructions"),
        reason=event.get("reason"),
        will_retry=bool(event.get("will_retry")),
        provider=runtime.provider_id(ctx),
    )
    if result.get("delegate"):
        debug_log(cfg, "compaction.vcc.delegate", {
            "reason": result.get("reason"),
            "reasonKind": result.get("reasonKind"),
            "willRetry": result.get("willRetry"),
        })
        return None
    if not result.get("ok"):
        reason = result.get("reason", "no_live_messages")
        message = CANCEL_MESSAGES.get(reason, f"Compaction cancelled ({reason})")
        notify(ctx, f"Observational memory: {message}", "warning")
        debug_log(cfg, "compaction.vcc.cancel", {"reason": reason, "cancelled": is_cancelled(ctx)})
        return {"cancel": True}

    summary = result.get("summary") or ""
    if not summary.strip():
        debug_log(cfg, "compaction.vcc.empty_summary", {})
        return None
    first_kept = result.get("firstKeptEntryId", "")
    if first_kept and not any(entry.get("id") == first_kept for entry in entries):
        debug_log(cfg, "compaction.vcc.invalid_cut", {"firstKeptEntryId": first_kept})
        return None

    summary_tokens = estimate_string_tokens(summary)
    runtime.last_compaction_stats = {
        **(result.get("stats") or {}),
        "mode": "vcc",
        "summaryTokens": summary_tokens,
    }
    runtime.pending_followup_prompt = result.get("followUpPrompt")
    debug_log(cfg, "compaction.vcc.result", {
        "stats": result.get("stats"),
        "summaryTokens": summary_tokens,
        "firstKeptEntryId": first_kept,
        "detail": format_compaction_stats(result.get("stats") or {}),
    })
    return {
        "compaction": {
            "summary": summary,
            "firstKeptEntryId": first_kept,
            "tokensBefore": result.get("tokensBefore", event.get("tokens_before", 0)),
            "details": result.get("details"),
        }
    }
