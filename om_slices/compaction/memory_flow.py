"""Memory-mode compaction flow (pi-observational-memory ownership)."""
from __future__ import annotations

import threading
from typing import Any

from om_kernel.runtime import Runtime, debug_log, notify
from om_kernel.settings import (
    resolve_compaction_max_retained_tokens,
    resolve_compaction_summary_max_tokens,
)
from om_kernel.text import estimate_string_tokens

from om_slices.memory.compaction import catch_up_observer, resolve_compaction_cut
from om_slices.memory.ledger import build_compaction_projection
from om_slices.memory.progress import OM_OBSERVATIONS_RECORDED, latest_coverage_marker_id
from om_slices.memory.render import render_summary_with_budget

from .event import gap_label


def run_memory_flow(ctx: Any, runtime: Runtime, event: dict[str, Any]) -> dict[str, Any] | None:
    cfg = runtime.config
    entries = list(event.get("branch_entries") or [])
    prep = event.get("preparation") or {}
    first_kept_entry_id = event.get("first_kept_entry_id") or ""
    reason = event.get("reason")
    tokens_before = event.get("tokens_before", 0)
    context_window = event.get("context_window")

    max_retained = resolve_compaction_max_retained_tokens(cfg, context_window)
    summary_max = resolve_compaction_summary_max_tokens(cfg, context_window)
    resolution = resolve_compaction_cut(
        entries,
        first_kept_entry_id,
        max_retained_tokens=max_retained,
        reason=reason,
    )

    if (
        resolution.get("gap")
        and cfg.compaction_catch_up_max_chunks > 0
        and not runtime.consolidation_in_flight
        and not cfg.passive
        and latest_coverage_marker_id(entries, OM_OBSERVATIONS_RECORDED) is not None
    ):
        cancel_event = threading.Event()
        catch_up = catch_up_observer(
            ctx,
            runtime,
            entries,
            resolution["gap"],
            cfg.compaction_catch_up_max_chunks,
            cancel_event,
        )
        debug_log(cfg, "compaction.catch_up", {
            **catch_up,
            "gapEntries": resolution["gap"].get("entryCount"),
            "gapTokens": resolution["gap"].get("tokens"),
        })
        if catch_up.get("chunksRecorded", 0) > 0:
            try:
                entries = [entry for entry in ctx.get_branch() if isinstance(entry, dict)]
            except Exception:
                pass
            resolution = resolve_compaction_cut(
                entries,
                first_kept_entry_id,
                max_retained_tokens=max_retained,
                reason=reason,
            )

    projection: dict[str, Any] | None = None
    summary = ""
    if resolution.get("kind") == "cut":
        cut = resolution.get("cut") or {}
        fold_through = cut.get("foldThroughEntryId", first_kept_entry_id)
        projection = build_compaction_projection(
            entries,
            fold_through,
            observations_pool_max_tokens=cfg.observations_pool_max_tokens,
        )
        rendered = render_summary_with_budget(
            projection["reflections"],
            projection["observations"],
            max_tokens=summary_max,
        )
        summary = rendered["text"]
        had_records = len(projection["reflections"]) + len(projection["observations"]) > 0
        if had_records and len(rendered["reflections"]) + len(rendered["observations"]) == 0:
            debug_log(cfg, "compaction.summary_budget_empty", {
                "summaryMaxTokens": summary_max,
                "reflections": len(projection["reflections"]),
                "observations": len(projection["observations"]),
            })
            notify(
                ctx,
                f"Observational memory: no memory record fits the ~{summary_max:,}-token summary budget; "
                "delegating to PiG's native summarizer",
                "warning",
            )
            summary = ""

        if resolution.get("gap") and resolution.get("retainedTokens") is not None:
            summary_tokens = estimate_string_tokens(summary)
            after_tokens = int(resolution["retainedTokens"]) + summary_tokens
            if after_tokens > max_retained:
                resolution = {
                    "kind": "delegate",
                    "gap": resolution["gap"],
                    "reason": (
                        f"retaining ~{int(resolution['retainedTokens']):,} tokens plus a "
                        f"~{summary_tokens:,}-token memory summary exceeds the ~{max_retained:,}-token budget"
                    ),
                }

    if resolution.get("gap"):
        debug_log(cfg, "compaction.observer_behind", {
            "proposedFirstKeptEntryId": first_kept_entry_id,
            "unobservedEntries": resolution["gap"].get("entryCount"),
            "unobservedTokens": resolution["gap"].get("tokens"),
            "outcome": resolution.get("kind"),
            **(
                {
                    "firstKeptEntryId": (resolution.get("cut") or {}).get("firstKeptEntryId"),
                    "foldThroughEntryId": (resolution.get("cut") or {}).get("foldThroughEntryId"),
                    "retainedTokens": resolution.get("retainedTokens"),
                    "summaryTokens": estimate_string_tokens(summary),
                    "maxRetainedTokens": max_retained,
                }
                if resolution.get("kind") == "cut"
                else {"reason": resolution.get("reason")}
            ),
        })

    if resolution.get("kind") == "delegate":
        notify(
            ctx,
            f"Observational memory: observer has not reached {gap_label(resolution.get('gap'))} before the "
            f"compaction cut and they cannot be retained ({resolution.get('reason')}); "
            "delegating to PiG's native summarizer",
            "warning",
        )
        return None

    if projection is None or not summary:
        return None

    if resolution.get("gap"):
        notify(
            ctx,
            f"Observational memory: observer has not reached {gap_label(resolution.get('gap'))} before the "
            "compaction cut; keeping them in context until they are observed",
            "info",
        )

    cut = resolution.get("cut") or {}
    details = dict(projection["details"])
    details["compactor"] = "observational-memory"
    details["mode"] = "memory"
    runtime.last_compaction_stats = {
        "mode": "memory",
        "summaryTokens": estimate_string_tokens(summary),
        "reflections": len(projection["reflections"]),
        "observations": len(projection["observations"]),
    }
    runtime.pending_followup_prompt = None
    return {
        "compaction": {
            "summary": summary,
            "firstKeptEntryId": cut.get("firstKeptEntryId", first_kept_entry_id),
            "tokensBefore": tokens_before,
            "details": details,
        }
    }
