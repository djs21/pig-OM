"""Consolidation pipeline: observer -> reflector -> dropper."""
from __future__ import annotations

import threading
from typing import Any

from om_kernel.entries import is_source_entry, serialize_source_addressed_branch_entries
from om_kernel.runtime import ResolvedModel, Runtime, debug_log
from om_kernel.settings import (
    Config,
    resolve_observer_chunk_max_tokens,
    resolve_worker_memory_max_tokens,
)
from om_kernel.workers import WorkerError

from .agents import run_dropper, run_observer, run_reflector
from .coverage import observation_pool_metrics
from .ledger import fold_ledger, full_projection
from .model_resolver import ModelResolver, observer_context_window
from .progress import (
    OM_OBSERVATIONS_RECORDED,
    OM_REFLECTIONS_RECORDED,
    earlier_coverage_marker_id,
    latest_coverage_index,
    latest_coverage_marker_id,
    observed_tokens_since_reflection_coverage,
    raw_tokens_since_observation_coverage,
    real_tokens_since_anchor,
)
from .records import (
    OM_OBSERVATIONS_DROPPED,
    build_observations_dropped_data,
    build_observations_recorded_data,
    build_reflections_recorded_data,
)
from .render import (
    bound_worker_memory,
    observation_to_summary_line,
    reflection_to_summary_line,
)


def real_context_tokens(ctx: Any) -> int | None:
    try:
        usage = ctx.get_context_usage()
    except Exception:
        usage = None
    if isinstance(usage, dict):
        tokens = usage.get("tokens")
        if isinstance(tokens, (int, float)) and not isinstance(tokens, bool):
            return int(tokens)
    return None


def stage_due(entries: list[dict[str, Any]], cfg: Config, current_tokens: int | None, custom_type: str, raw_fn: Any, threshold: int) -> bool:
    if raw_fn(entries) >= threshold:
        return True
    if current_tokens is not None:
        real = real_tokens_since_anchor(entries, custom_type, current_tokens)
        if real is not None and real >= threshold:
            return True
    return False


def stage_tokens(entries: list[dict[str, Any]], custom_type: str, current_tokens: int | None, raw_fn: Any) -> int:
    raw = raw_fn(entries)
    real = real_tokens_since_anchor(entries, custom_type, current_tokens) if current_tokens is not None else None
    return max(raw, real) if real is not None else raw


def any_stage_due(entries: list[dict[str, Any]], runtime: Runtime, current_tokens: int | None) -> bool:
    cfg = runtime.config
    return stage_due(entries, cfg, current_tokens, OM_OBSERVATIONS_RECORDED, raw_tokens_since_observation_coverage, cfg.observe_after_tokens) or stage_due(
        entries, cfg, current_tokens, OM_REFLECTIONS_RECORDED, observed_tokens_since_reflection_coverage, cfg.reflect_after_tokens
    )


def source_entries_after(entries: list[dict[str, Any]], index: int) -> list[dict[str, Any]]:
    return [entry for entry in entries[index + 1 :] if is_source_entry(entry)]


def _merge_reflections(existing: list[dict[str, Any]], additional: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen = {item["id"] for item in existing}
    merged = list(existing)
    for item in additional:
        if item["id"] not in seen:
            seen.add(item["id"])
            merged.append(item)
    return merged


def run_observer_stage(ctx: Any, runtime: Runtime, resolver: ModelResolver, cancel_event: threading.Event) -> str:
    cfg = runtime.config
    entries = ctx.get_branch()
    tokens = stage_tokens(entries, OM_OBSERVATIONS_RECORDED, real_context_tokens(ctx), raw_tokens_since_observation_coverage)
    if tokens < cfg.observe_after_tokens:
        return "continue"

    meta = runtime.session_metadata(ctx)
    session_identity = meta.get("sessionId") or meta.get("sessionFile")
    coverage_id = latest_coverage_marker_id(entries, OM_OBSERVATIONS_RECORDED)

    backoff = runtime.observer_empty_backoff
    if backoff:
        if (
            session_identity != backoff.get("sessionIdentity")
            or coverage_id != backoff.get("coverageId")
            or tokens >= backoff.get("tokensAtEmpty", 0) + cfg.observe_after_tokens
        ):
            runtime.observer_empty_backoff = None
        else:
            debug_log(cfg, "observer.empty_backoff", {"tokens": tokens, "resumeAtTokens": backoff["tokensAtEmpty"] + cfg.observe_after_tokens})
            return "continue"

    resolved = resolver.resolve("observer")
    if resolved is None or cancel_event.is_set():
        return "abort"

    last_coverage = latest_coverage_index(entries, OM_OBSERVATIONS_RECORDED)
    backlog = source_entries_after(entries, last_coverage)
    context_window = observer_context_window(ctx, runtime, resolved)
    max_chunk_tokens = resolve_observer_chunk_max_tokens(cfg, context_window)
    serialized = serialize_source_addressed_branch_entries(backlog, max_tokens=max_chunk_tokens)
    chunk = serialized["text"]
    source_ids = serialized["sourceEntryIds"]
    chunk_tokens = serialized["estimatedTokens"]
    if not chunk.strip() or not source_ids:
        return "continue"
    covers_up_to_id = source_ids[-1]

    full_memory = full_projection(entries)
    memory = bound_worker_memory(full_memory["reflections"], full_memory["observations"], resolve_worker_memory_max_tokens(cfg, context_window))
    prior_reflections = [reflection_to_summary_line(item) for item in memory["reflections"]]
    prior_observations = [observation_to_summary_line(item) for item in memory["observations"]]

    runtime.notify_worker(ctx, f"Observational memory: observer running on ~{chunk_tokens:,}-token chunk")
    debug_log(cfg, "observer.start", {
        "tokens": tokens, "chunkTokens": chunk_tokens, "coversUpToId": covers_up_to_id,
        "sourceEntryIds": source_ids, "sourceEntryCount": len(source_ids),
        "priorReflections": len(prior_reflections), "priorObservations": len(prior_observations),
    })

    try:
        observations = resolver.run_stage(
            ctx, runtime, "observer", resolved,
            lambda worker: run_observer(
                ctx, worker, cfg,
                prior_reflections=prior_reflections,
                prior_observations=prior_observations,
                chunk=chunk,
                allowed_source_entry_ids=source_ids,
                thinking=runtime.worker_thinking(worker, "observer"),
                cancel_event=cancel_event,
            ),
            cancel_event,
        )
    except WorkerError as error:
        if cancel_event.is_set():
            return "abort"
        runtime.record_stage_error(ctx, "observer", error)
        return "abort"
    except Exception:
        raise
    if cancel_event.is_set():
        return "abort"
    if not observations:
        debug_log(cfg, "observer.empty", {"coversUpToId": covers_up_to_id})
        runtime.observer_empty_backoff = {
            "sessionIdentity": session_identity,
            "coverageId": coverage_id,
            "tokensAtEmpty": tokens,
        }
        runtime.notify_worker(ctx, "Observational memory: observer found nothing new in this chunk (coverage unchanged; will retry later)")
        return "continue"

    runtime.observer_empty_backoff = None
    data = build_observations_recorded_data(observations, covers_up_to_id)
    if data is None:
        return "continue"
    ctx.append_entry(OM_OBSERVATIONS_RECORDED, data)
    runtime.notify_worker(ctx, f"Observational memory: {len(observations)} observation{'' if len(observations) == 1 else 's'} recorded")
    return "continue"


def run_reflector_stage(ctx: Any, runtime: Runtime, resolver: ModelResolver, cancel_event: threading.Event) -> dict[str, Any]:
    cfg = runtime.config
    entries = ctx.get_branch()
    reflection_tokens = stage_tokens(entries, OM_REFLECTIONS_RECORDED, real_context_tokens(ctx), observed_tokens_since_reflection_coverage)
    if reflection_tokens < cfg.reflect_after_tokens:
        return {"outcome": "continue", "sameRunReflections": [], "effectiveReflectionCoverageId": None}
    observation_coverage_id = latest_coverage_marker_id(entries, OM_OBSERVATIONS_RECORDED)
    if not observation_coverage_id:
        return {"outcome": "continue", "sameRunReflections": [], "effectiveReflectionCoverageId": None}

    runtime.notify_worker(ctx, f"Observational memory: reflector running (~{reflection_tokens:,} tokens)")
    resolved = resolver.resolve("reflector")
    if resolved is None or cancel_event.is_set():
        return {"outcome": "abort", "sameRunReflections": [], "effectiveReflectionCoverageId": None}

    folded = fold_ledger(entries)

    def work(worker: ResolvedModel) -> Any:
        memory = bound_worker_memory(
            folded.reflections,
            folded.active_observations,
            resolve_worker_memory_max_tokens(cfg, worker.model.get("contextWindow") if isinstance(worker.model.get("contextWindow"), int) else None),
        )
        return run_reflector(
            ctx, worker, cfg,
            reflections=memory["reflections"],
            observations=memory["observations"],
            thinking=runtime.worker_thinking(worker, "reflector"),
            cancel_event=cancel_event,
        )

    try:
        reflections = resolver.run_stage(ctx, runtime, "reflector", resolved, work, cancel_event)
    except WorkerError as error:
        if cancel_event.is_set():
            return {"outcome": "abort", "sameRunReflections": [], "effectiveReflectionCoverageId": None}
        runtime.record_stage_error(ctx, "reflector", error)
        return {"outcome": "abort", "sameRunReflections": [], "effectiveReflectionCoverageId": None}
    if cancel_event.is_set():
        return {"outcome": "abort", "sameRunReflections": [], "effectiveReflectionCoverageId": None}
    if not reflections:
        return {"outcome": "continue", "sameRunReflections": [], "effectiveReflectionCoverageId": None}

    data = build_reflections_recorded_data(reflections, observation_coverage_id)
    if data is None:
        return {"outcome": "continue", "sameRunReflections": [], "effectiveReflectionCoverageId": None}
    ctx.append_entry(OM_REFLECTIONS_RECORDED, data)
    return {"outcome": "continue", "sameRunReflections": reflections, "effectiveReflectionCoverageId": observation_coverage_id}


def run_dropper_stage(ctx: Any, runtime: Runtime, resolver: ModelResolver, same_run_reflections: list[dict[str, Any]], reflection_coverage_id: str | None, cancel_event: threading.Event) -> str:
    cfg = runtime.config
    if not reflection_coverage_id or not same_run_reflections:
        return "continue"
    entries = ctx.get_branch()
    observation_coverage_id = latest_coverage_marker_id(entries, OM_OBSERVATIONS_RECORDED)
    if not observation_coverage_id:
        return "continue"
    folded = fold_ledger(entries)
    metrics = observation_pool_metrics(folded.active_observations, cfg.observations_pool_target_tokens)
    if not metrics["ready"]:
        return "continue"

    runtime.notify_worker(
        ctx,
        f"Observational memory: dropper running after reflection — active observation pool "
        f"~{metrics['observationTokens']:,} / {metrics['targetTokens']:,} target tokens ({round(metrics['fullness'] * 100):,}%)",
    )
    resolved = resolver.resolve("dropper")
    if resolved is None or cancel_event.is_set():
        return "abort"
    reflections_for_dropper = _merge_reflections(folded.reflections, same_run_reflections)

    def work(worker: ResolvedModel) -> Any:
        window = worker.model.get("contextWindow") if isinstance(worker.model.get("contextWindow"), int) else None
        memory = bound_worker_memory(
            reflections_for_dropper,
            folded.active_observations,
            resolve_worker_memory_max_tokens(cfg, window),
            observations_from_oldest=True,
        )
        return run_dropper(
            ctx, worker, cfg,
            reflections=memory["reflections"],
            observations=memory["observations"],
            target_tokens=cfg.observations_pool_target_tokens,
            thinking=runtime.worker_thinking(worker, "dropper"),
            cancel_event=cancel_event,
        )

    try:
        dropped_ids = resolver.run_stage(ctx, runtime, "dropper", resolved, work, cancel_event)
    except WorkerError as error:
        if cancel_event.is_set():
            return "abort"
        runtime.record_stage_error(ctx, "dropper", error)
        return "abort"
    if cancel_event.is_set():
        return "abort"
    covers_up_to_id = earlier_coverage_marker_id(entries, observation_coverage_id, reflection_coverage_id)
    data = build_observations_dropped_data(dropped_ids or [], covers_up_to_id or "")
    if data is not None:
        ctx.append_entry(OM_OBSERVATIONS_DROPPED, data)
    debug_log(cfg, "dropper.append", {"droppedIdsCount": len(dropped_ids or []), "coversUpToId": covers_up_to_id, "appended": data is not None})
    return "continue"


def run_consolidation_pipeline(ctx: Any, runtime: Runtime, cancel_event: threading.Event) -> None:
    resolver = ModelResolver(ctx, runtime)
    runtime.consolidation_phase = "observer"
    try:
        outcome = run_observer_stage(ctx, runtime, resolver, cancel_event)
        if outcome == "abort":
            return
    except Exception as error:
        if cancel_event.is_set():
            return
        debug_log(runtime.config, "observer.error", {"errorMessage": runtime.record_stage_error(ctx, "observer", error)})
        return
    if cancel_event.is_set():
        return

    runtime.consolidation_phase = "reflector"
    try:
        reflected = run_reflector_stage(ctx, runtime, resolver, cancel_event)
        if reflected["outcome"] == "abort":
            return
    except Exception as error:
        if cancel_event.is_set():
            return
        debug_log(runtime.config, "reflector.error", {"errorMessage": runtime.record_stage_error(ctx, "reflector", error)})
        return
    if cancel_event.is_set():
        return

    runtime.consolidation_phase = "dropper"
    try:
        run_dropper_stage(ctx, runtime, resolver, reflected["sameRunReflections"], reflected["effectiveReflectionCoverageId"], cancel_event)
    except Exception as error:
        if cancel_event.is_set():
            return
        debug_log(runtime.config, "dropper.error", {"errorMessage": runtime.record_stage_error(ctx, "dropper", error)})
