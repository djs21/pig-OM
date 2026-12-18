"""`/om:status` command."""
from __future__ import annotations

from typing import Any

from om_kernel.runtime import Runtime, format_notify_error, safe_has_ui
from om_kernel.settings import resolve_host_compaction_policy

from om_slices.compaction.trigger import progress_snapshot
from om_slices.memory.coverage import observation_pool_metrics
from om_slices.memory.ledger import diff_projection, fold_ledger, full_projection, visible_projection
from om_slices.memory.progress import (
    observed_tokens_since_last_compaction,
    observed_tokens_since_reflection_coverage,
    raw_tokens_since_last_compaction,
    raw_tokens_since_observation_coverage,
)

from .output import branch_entries, cwd_of, emit_command_output


def _pct(current: int, total: int) -> int:
    return round((current / total) * 100) if total > 0 else 0


def _token_sum(items: list[dict[str, Any]]) -> int:
    return sum(int(item.get("tokenCount") or 0) for item in items)


def _append_suffixes(line: str, suffixes: list[str | None]) -> str:
    rendered = [suffix for suffix in suffixes if suffix is not None]
    return f"{line} {' '.join(rendered)}" if rendered else line


def _added(count: int) -> str | None:
    return f"+{count:,}" if count > 0 else None


def _removed(count: int) -> str | None:
    return f"-{count:,}" if count > 0 else None


def _model_label(runtime: Runtime, role: str, default_thinking: str | None = None) -> str:
    cfg = runtime.config
    target = cfg.worker_models.get(role) or cfg.model
    if target is not None:
        label = f"{target.provider}/{target.id}"
        thinking = target.thinking or default_thinking
        return f"{label} (thinking: {thinking})" if thinking else label
    return "session model"


def _mode_lines(runtime: Runtime) -> list[str]:
    cfg = runtime.config
    mode = cfg.compaction_mode
    descriptions = {
        "hybrid": "hybrid (VCC transcript + memory ledger)",
        "memory": "memory (observation/reflection ledger only)",
        "vcc": "vcc (deterministic transcript, zero worker LLM calls)",
    }
    lines = ["── Mode ──", f"Compaction mode: {descriptions.get(mode, mode)}"]
    if cfg.passive:
        lines.append(
            "Passive: automatic memory workers and auto-compaction disabled; "
            "manual/Pi compaction, commands, and recall remain active"
        )
    lines.append(
        "VCC-owned pending follow-up: "
        + ("queued" if runtime.pending_followup_prompt else "none")
    )
    if runtime.last_compaction_stats:
        stats = runtime.last_compaction_stats
        detail = f"mode={stats.get('mode', mode)} summaryTokens={stats.get('summaryTokens', '?')}"
        if stats.get("observations") is not None:
            detail += f" observations={stats.get('observations')}"
        lines.append(f"Last compaction: {detail}")
    lines.append("")
    return lines


def _model_info(ctx: Any) -> Any:
    try:
        getter = getattr(ctx, "get_model_info", None)
        if callable(getter):
            return getter()
    except Exception:
        pass
    return None


def build_status_text(ctx: Any, runtime: Runtime) -> str:
    cfg = runtime.config
    entries = branch_entries(ctx)
    folded = fold_ledger(entries)
    visible = visible_projection(entries)
    full = full_projection(entries)
    drift = diff_projection(visible, full)

    visible_observation_tokens = _token_sum(visible.get("observations", []))
    visible_reflection_tokens = _token_sum(visible.get("reflections", []))
    active_pool = observation_pool_metrics(folded.active_observations, cfg.observations_pool_target_tokens)
    observation_line = _append_suffixes(
        f"Observations: {len(folded.observations)} recorded / "
        f"{len(folded.dropped_observation_ids)} dropped / "
        f"{len(folded.active_observations)} active / "
        f"{len(visible.get('observations', []))} visible",
        [
            _added(len(drift.get("observationsOnlyInFull", []))),
            _removed(len(drift.get("droppedOnlyInFull", []))),
        ],
    )
    reflection_line = _append_suffixes(
        f"Reflections:  {len(folded.reflections)} recorded / "
        f"{len(visible.get('reflections', []))} visible",
        [_added(len(drift.get("reflectionsOnlyInFull", [])))],
    )

    obs_progress = raw_tokens_since_observation_coverage(entries)
    reflection_progress = observed_tokens_since_reflection_coverage(entries)
    unobserved_since_compaction = max(
        0,
        raw_tokens_since_last_compaction(entries) - observed_tokens_since_last_compaction(entries),
    )
    context_window = None
    provider = None
    model_id = None
    for info in (
        _model_info(ctx),
        getattr(ctx, "model", None),
    ):
        if not isinstance(info, dict):
            continue
        if context_window is None and isinstance(info.get("contextWindow"), int):
            context_window = info["contextWindow"]
        if provider is None and isinstance(info.get("provider"), str):
            provider = info["provider"]
        if model_id is None and isinstance(info.get("id"), str):
            model_id = info["id"]
    snapshot = progress_snapshot(runtime, entries, ctx=ctx, context_window=context_window)
    comp_progress = int(snapshot["progress"])
    compact_threshold = int(snapshot["threshold"])
    context_window = snapshot["contextWindow"]
    context_percent = snapshot["percent"]
    host_policy = resolve_host_compaction_policy(
        cwd_of(ctx), provider=provider, model=model_id, context_window=context_window
    )
    if not host_policy["enabled"]:
        host_line = "PiG host auto-compact: disabled"
    elif host_policy["threshold"] is not None:
        override_note = "; model override" if host_policy["overridden"] else ""
        host_line = (
            f"PiG host auto-compact: ~{host_policy['threshold']:,} tokens "
            f"({host_policy['percent']:.1f}% of window; reserveTokens={host_policy['reserveTokens']:,}{override_note})"
        )
    else:
        host_line = "PiG host auto-compact: window unknown"

    lines: list[str] = []
    lines.extend(_mode_lines(runtime))
    lines.extend([
        "── Memory ──",
        observation_line,
        reflection_line,
        "",
        "── Activity ──",
        f"Next observation: ~{obs_progress:,} / {cfg.observe_after_tokens:,} tokens "
        f"({_pct(obs_progress, cfg.observe_after_tokens)}%)",
        f"Next reflection:  ~{reflection_progress:,} / {cfg.reflect_after_tokens:,} observed tokens "
        f"({_pct(reflection_progress, cfg.reflect_after_tokens)}%)",
        f"Next compaction:  ~{comp_progress:,} / {compact_threshold:,} context tokens "
        f"({_pct(comp_progress, compact_threshold)}%) [{snapshot['progressSource']}]",
        "Context usage:    "
        + (
            f"~{comp_progress:,} / {context_window:,} tokens ({context_percent:.1f}%)"
            if context_window and context_percent is not None
            else "window unknown"
        ),
        f"Observed progress: ~{int(snapshot['observedTokens']):,} source tokens (coverage watermark)",
        host_line,
        f"Observer backlog: ~{unobserved_since_compaction:,} unobserved source tokens since the compaction boundary",
        f"Visible observation pool: ~{visible_observation_tokens:,} / {cfg.observations_pool_max_tokens:,} tokens "
        f"({_pct(visible_observation_tokens, cfg.observations_pool_max_tokens)}%)",
        f"Active observation pool: ~{int(active_pool.get('observationTokens', 0)):,} / "
        f"{cfg.observations_pool_target_tokens:,} target tokens "
        f"({_pct(int(active_pool.get('observationTokens', 0)), cfg.observations_pool_target_tokens)}%)",
        f"Reflection pool:         ~{visible_reflection_tokens:,} tokens",
        "",
        "── Models ──",
        f"Observer:  {_model_label(runtime, 'observer', 'low')}",
        f"Reflector: {_model_label(runtime, 'reflector', 'low')}",
        f"Dropper:   {_model_label(runtime, 'dropper', 'low')}",
        f"Summarizer: {_model_label(runtime, 'summarizer', 'low')}",
    ])

    if runtime.consolidation_in_flight or runtime.compact_in_flight or runtime.compact_hook_in_flight:
        lines.extend(["", "── In flight ──"])
        if runtime.consolidation_in_flight:
            phase = f" ({runtime.consolidation_phase})" if runtime.consolidation_phase else ""
            lines.append(f"Consolidation: running{phase}")
        if runtime.compact_in_flight:
            lines.append("Auto-compaction: running")
        if runtime.compact_hook_in_flight:
            lines.append("Compaction hook: running")

    if runtime.last_observer_error or runtime.last_reflector_error or runtime.last_dropper_error:
        lines.extend(["", "── Last error ──"])
        if runtime.last_observer_error:
            lines.append(f"Observer: {runtime.last_observer_error}")
        if runtime.last_reflector_error:
            lines.append(f"Reflector: {runtime.last_reflector_error}")
        if runtime.last_dropper_error:
            lines.append(f"Dropper: {runtime.last_dropper_error}")
    return "\n".join(lines)


def register_status_command(ext: Any, runtime: Runtime) -> None:
    def handler(ctx: Any, _args: str = "") -> None:
        try:
            runtime.ensure_config(cwd_of(ctx))
            text = build_status_text(ctx, runtime)
            emit_command_output(ctx, text, "info")
        except Exception as error:
            emit_command_output(
                ctx,
                f"Observational memory: status failed: {format_notify_error(str(error))}",
                "error",
            )

    ext.command("om:status", "Show observational memory status", handler)
