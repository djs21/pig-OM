"""Hybrid compaction flow: memory ledger summary + VCC deterministic transcript."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

from om_kernel.runtime import Runtime, debug_log
from om_kernel.settings import resolve_compaction_summary_max_tokens
from om_kernel.text import estimate_string_tokens

from om_slices.memory.ledger import build_compaction_projection, entry_index_by_id
from om_slices.memory.render import render_summary_with_budget
from om_slices.vcc.compile import compile_vcc_compaction

from .memory_flow import run_memory_flow

VCC_SEPARATOR = "\n\n---\n\n"
SEPARATOR_RESERVE_TOKENS = 20
MIN_MEMORY_BUDGET_TOKENS = 32


def _vcc_cfg_for_budget(cfg: Any, total_summary_budget: int) -> Any:
    vcc_budget = max(1, int(total_summary_budget * cfg.vcc_budget_ratio))
    brief = min(cfg.vcc_brief_budget_tokens, max(64, int(vcc_budget * 0.8)))
    ceiling = min(cfg.vcc_brief_ceiling_tokens, max(brief, int(vcc_budget * 0.95)))
    if brief == cfg.vcc_brief_budget_tokens and ceiling == cfg.vcc_brief_ceiling_tokens:
        return cfg
    return replace(cfg, vcc_brief_budget_tokens=brief, vcc_brief_ceiling_tokens=ceiling)


def _empty_details(fold_through: str) -> dict[str, Any]:
    return {
        "type": "om.folded",
        "version": 1,
        "fullFold": False,
        "observations": [],
        "reflections": [],
        "foldThroughEntryId": fold_through,
    }


def run_hybrid_flow(ctx: Any, runtime: Runtime, event: dict[str, Any]) -> dict[str, Any] | None:
    cfg = runtime.config
    entries = list(event.get("branch_entries") or [])
    prep = event.get("preparation") or {}
    context_window = event.get("context_window")
    total_summary_budget = resolve_compaction_summary_max_tokens(cfg, context_window)

    vcc_result = compile_vcc_compaction(
        ctx,
        _vcc_cfg_for_budget(cfg, total_summary_budget),
        entries,
        prep,
        event.get("custom_instructions"),
        reason=event.get("reason"),
        will_retry=bool(event.get("will_retry")),
        provider=runtime.provider_id(ctx),
    )

    if not vcc_result.get("ok"):
        if vcc_result.get("reason") == "skipped_provider":
            debug_log(cfg, "compaction.hybrid.delegate_provider", {})
            return None
        debug_log(cfg, "compaction.hybrid.vcc_fallback_memory", {"reason": vcc_result.get("reason")})
        return run_memory_flow(ctx, runtime, event)

    vcc_summary = vcc_result.get("summary") or ""
    if not vcc_summary.strip():
        debug_log(cfg, "compaction.hybrid.vcc_empty_fallback_memory", {})
        return run_memory_flow(ctx, runtime, event)

    first_kept = vcc_result.get("firstKeptEntryId", "")
    fold_boundary = first_kept
    if not fold_boundary and entries:
        fold_boundary = entries[-1].get("id", "")
    if fold_boundary and fold_boundary not in entry_index_by_id(entries):
        debug_log(cfg, "compaction.hybrid.invalid_fold_boundary", {"foldBoundary": fold_boundary})
        fold_boundary = first_kept

    vcc_tokens = estimate_string_tokens(vcc_summary)
    memory_budget = max(0, total_summary_budget - vcc_tokens - SEPARATOR_RESERVE_TOKENS)
    projection: dict[str, Any] | None = None
    memory_text = ""
    memory_tokens = 0
    kept_memory = 0
    if fold_boundary:
        projection = build_compaction_projection(
            entries,
            fold_boundary,
            observations_pool_max_tokens=cfg.observations_pool_max_tokens,
        )
        had_records = len(projection["reflections"]) + len(projection["observations"]) > 0
        if had_records and memory_budget >= MIN_MEMORY_BUDGET_TOKENS:
            rendered = render_summary_with_budget(
                projection["reflections"],
                projection["observations"],
                max_tokens=memory_budget,
            )
            kept_memory = len(rendered["reflections"]) + len(rendered["observations"])
            if kept_memory > 0:
                memory_text = rendered["text"]
                memory_tokens = estimate_string_tokens(memory_text)

    combined = f"{memory_text}{VCC_SEPARATOR}{vcc_summary}" if memory_text else vcc_summary
    if not combined.strip():
        return None

    details = dict(projection["details"]) if projection else _empty_details(fold_boundary)
    details["compactor"] = "observational-memory"
    details["mode"] = "hybrid"
    details["omVccSummary"] = vcc_summary
    details["summaryTokens"] = {
        "total": estimate_string_tokens(combined),
        "memory": memory_tokens,
        "vcc": vcc_tokens,
    }
    runtime.last_compaction_stats = {
        **(vcc_result.get("stats") or {}),
        "mode": "hybrid",
        "summaryTokens": details["summaryTokens"],
        "memoryRecordsKept": kept_memory,
    }
    runtime.pending_followup_prompt = vcc_result.get("followUpPrompt")
    debug_log(cfg, "compaction.hybrid.result", {
        "firstKeptEntryId": first_kept,
        "foldThroughEntryId": details.get("foldThroughEntryId"),
        "memoryBudget": memory_budget,
        "memoryTokens": memory_tokens,
        "vccTokens": vcc_tokens,
        "keptMemory": kept_memory,
        "summaryTokens": details["summaryTokens"],
    })
    return {
        "compaction": {
            "summary": combined,
            "firstKeptEntryId": first_kept,
            "tokensBefore": vcc_result.get("tokensBefore", event.get("tokens_before", 0)),
            "details": details,
        }
    }
