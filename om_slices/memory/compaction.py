"""Memory-mode compaction ownership: cut resolution, catch-up and rendering."""
from __future__ import annotations

import threading
from typing import Any

from om_kernel.entries import is_cut_point_entry, is_source_entry, serialize_source_addressed_branch_entries
from om_kernel.runtime import Runtime, debug_log
from om_kernel.settings import (
    resolve_observer_chunk_max_tokens,
    resolve_worker_memory_max_tokens,
)
from om_kernel.workers import WorkerError

from .agents import run_observer
from .ledger import build_compaction_projection, full_projection
from .progress import (
    OM_OBSERVATIONS_RECORDED,
    compaction_range_start_index,
    entry_index_for_id,
    latest_coverage_index,
    latest_coverage_marker_id,
    raw_tokens_after_index,
    unobserved_source_span_before,
)
from .records import build_observations_recorded_data
from .render import (
    bound_worker_memory,
    observation_to_summary_line,
    reflection_to_summary_line,
    render_summary_with_budget,
)


def find_cut_point_at_or_before(entries: list[dict[str, Any]], index: int, start_index: int) -> int:
    i = min(index, len(entries) - 1)
    while i >= start_index and i >= 0:
        if is_cut_point_entry(entries[i]):
            return i
        i -= 1
    return -1


def resolve_compaction_cut(
    entries: list[dict[str, Any]],
    first_kept_entry_id: str,
    *,
    max_retained_tokens: int,
    reason: str | None,
) -> dict[str, Any]:
    cut_index = entry_index_for_id(entries, first_kept_entry_id)
    if cut_index == -1:
        return {"kind": "cut", "cut": {"firstKeptEntryId": first_kept_entry_id, "foldThroughEntryId": first_kept_entry_id}}
    gap = unobserved_source_span_before(entries, cut_index)
    if gap is None:
        return {"kind": "cut", "cut": {"firstKeptEntryId": first_kept_entry_id, "foldThroughEntryId": first_kept_entry_id}}
    if reason == "overflow":
        return {"kind": "delegate", "reason": "overflow recovery", "gap": gap}

    coverage_marker = latest_coverage_marker_id(entries, OM_OBSERVATIONS_RECORDED)
    if not coverage_marker:
        return {"kind": "delegate", "reason": "no observation coverage", "gap": gap}

    range_start = compaction_range_start_index(entries)
    coverage_index = latest_coverage_index(entries, OM_OBSERVATIONS_RECORDED)
    if coverage_index < range_start:
        return {"kind": "delegate", "reason": "nothing observed can be compacted", "gap": gap}

    safe_cut_index = find_cut_point_at_or_before(entries, gap["firstIndex"], range_start)
    if safe_cut_index <= range_start:
        return {"kind": "delegate", "reason": "nothing observed can be compacted", "gap": gap}
    freed = raw_tokens_after_index(entries, range_start - 1) - raw_tokens_after_index(entries, safe_cut_index - 1)
    if freed <= 0:
        return {"kind": "delegate", "reason": "nothing observed can be compacted", "gap": gap}

    retained_tokens = raw_tokens_after_index(entries, safe_cut_index - 1)
    if retained_tokens > max_retained_tokens:
        return {
            "kind": "delegate",
            "gap": gap,
            "reason": f"retaining ~{retained_tokens:,} tokens exceeds the ~{max_retained_tokens:,}-token budget",
        }
    return {
        "kind": "cut",
        "cut": {"firstKeptEntryId": entries[safe_cut_index]["id"], "foldThroughEntryId": coverage_marker},
        "gap": gap,
        "retainedTokens": retained_tokens,
    }


def catch_up_observer(
    ctx: Any,
    runtime: Runtime,
    entries: list[dict[str, Any]],
    gap: dict[str, int],
    max_chunks: int,
    cancel_event: threading.Event,
) -> dict[str, Any]:
    """Observe unobserved entries before the proposed cut inside the hook."""
    result: dict[str, Any] = {"chunksRecorded": 0}
    if max_chunks <= 0:
        return result
    cfg = runtime.config
    resolved, reason = runtime.resolve_role_model(ctx, "observer")
    if resolved is None:
        debug_log(cfg, "compaction.catch_up.model_unavailable", {"reason": reason})
        result["stoppedBecause"] = "model_unavailable"
        return result

    context_window = resolved.model.get("contextWindow") if isinstance(resolved.model.get("contextWindow"), int) else None
    max_chunk_tokens = resolve_observer_chunk_max_tokens(cfg, context_window)
    frontier = latest_coverage_index(entries, OM_OBSERVATIONS_RECORDED)
    remaining = [entry for entry in entries[frontier + 1 : gap["lastIndex"] + 1] if is_source_entry(entry)]
    branch = entries

    for chunk_index in range(max_chunks):
        if not remaining or cancel_event.is_set():
            if cancel_event.is_set():
                result["stoppedBecause"] = "aborted"
            break
        serialized = serialize_source_addressed_branch_entries(remaining, max_tokens=max_chunk_tokens)
        chunk = serialized["text"]
        source_ids = serialized["sourceEntryIds"]
        if not chunk.strip() or not source_ids:
            break
        covers_up_to_id = source_ids[-1]

        full_memory = full_projection(branch)
        memory = bound_worker_memory(
            full_memory["reflections"], full_memory["observations"], resolve_worker_memory_max_tokens(cfg, context_window)
        )
        runtime.notify_worker(
            ctx,
            f"Observational memory: observing {len(source_ids)} unobserved source entr{'y' if len(source_ids) == 1 else 'ies'} "
            f"(~{serialized['estimatedTokens']:,} tokens) before compacting",
        )
        debug_log(cfg, "compaction.catch_up.chunk", {
            "chunkIndex": chunk_index, "sourceEntryCount": len(source_ids),
            "estimatedTokens": serialized["estimatedTokens"], "coversUpToId": covers_up_to_id,
        })
        try:
            observations = run_observer(
                ctx, resolved, cfg,
                prior_reflections=[reflection_to_summary_line(item) for item in memory["reflections"]],
                prior_observations=[observation_to_summary_line(item) for item in memory["observations"]],
                chunk=chunk,
                allowed_source_entry_ids=source_ids,
                thinking=runtime.worker_thinking(resolved, "observer"),
                cancel_event=cancel_event,
            )
        except WorkerError as error:
            if cancel_event.is_set():
                result["stoppedBecause"] = "aborted"
                return result
            debug_log(cfg, "compaction.catch_up.error", {"chunkIndex": chunk_index, "errorMessage": str(error)})
            runtime.notify_worker(ctx, f"Observational memory: catch-up observer failed: {error}", "warning")
            result["stoppedBecause"] = "error"
            return result

        data = build_observations_recorded_data(observations or [], covers_up_to_id)
        if data is None:
            debug_log(cfg, "compaction.catch_up.empty", {"chunkIndex": chunk_index, "coversUpToId": covers_up_to_id})
            result["stoppedBecause"] = "empty"
            return result
        ctx.append_entry(OM_OBSERVATIONS_RECORDED, data)
        result["chunksRecorded"] += 1
        covered_index = next((i for i, entry in enumerate(entries) if entry.get("id") == covers_up_to_id), -1)
        remaining = [entry for entry in remaining if entries.index(entry) > covered_index]
        try:
            branch = ctx.get_branch()
        except Exception:
            pass

    if remaining and "stoppedBecause" not in result:
        result["stoppedBecause"] = "max_chunks"
    return result


def render_memory_compaction(
    entries: list[dict[str, Any]],
    fold_through_entry_id: str,
    *,
    observations_pool_max_tokens: int,
    summary_max_tokens: int,
) -> dict[str, Any]:
    projection = build_compaction_projection(
        entries, fold_through_entry_id, observations_pool_max_tokens=observations_pool_max_tokens
    )
    rendered = render_summary_with_budget(
        projection["reflections"], projection["observations"], max_tokens=summary_max_tokens
    )
    return {
        "projection": projection,
        "rendered": rendered,
        "summary": rendered["text"],
        "hadRecords": len(projection["reflections"]) + len(projection["observations"]) > 0,
        "emptyAfterBudget": len(rendered["reflections"]) + len(rendered["observations"]) == 0,
    }
