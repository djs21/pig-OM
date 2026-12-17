"""Proactive compaction trigger on agent_settled (OM parity)."""
from __future__ import annotations

from typing import Any

from om_kernel.runtime import Runtime, debug_log, format_notify_error, notify, safe_has_ui
from om_kernel.settings import resolve_compact_after_tokens

from om_slices.memory.progress import (
    observed_tokens_since_last_compaction,
    raw_tokens_since_last_compaction,
)

from .event import cwd_of


def compaction_progress(runtime: Runtime, entries: list[dict[str, Any]]) -> int:
    if runtime.config.pi_auto_compaction_enabled is False:
        return raw_tokens_since_last_compaction(entries)
    return observed_tokens_since_last_compaction(entries)


def progress_label(runtime: Runtime) -> str:
    return "estimated" if runtime.config.pi_auto_compaction_enabled is False else "observed"


def _context_usage_tokens(usage: Any) -> int | None:
    if isinstance(usage, dict):
        for key in ("tokens", "contextTokens", "context_tokens"):
            value = usage.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return max(0, int(value))
    if isinstance(usage, (int, float)) and not isinstance(usage, bool):
        return max(0, int(usage))
    return None


def _usage_context_window(usage: Any, fallback: int | None) -> int | None:
    if isinstance(usage, dict):
        for key in ("contextWindow", "context_window", "window"):
            value = usage.get(key)
            if isinstance(value, int) and value > 0:
                return value
    return fallback


def _usage_margin_ok(context_tokens: int | None, context_window: int | None) -> bool:
    """False only when usage proves the context is already at/over the window."""
    if context_tokens is None or context_window is None or context_window <= 0:
        return True
    return context_tokens < context_window


def _is_idle(ctx: Any) -> bool:
    try:
        return bool(ctx.is_idle())
    except Exception:
        return True


def _read_branch(ctx: Any) -> list[dict[str, Any]] | None:
    try:
        branch = ctx.get_branch()
        if isinstance(branch, list):
            return [entry for entry in branch if isinstance(entry, dict)]
    except Exception:
        pass
    try:
        class _ManagerProxy:
            pass

        manager = getattr(ctx, "session_manager", None)
        if manager is not None:
            branch = manager.get_branch()
            if isinstance(branch, list):
                return [entry for entry in branch if isinstance(entry, dict)]
    except Exception:
        pass
    return None


def _safe_context_usage(ctx: Any) -> Any:
    try:
        getter = getattr(ctx, "get_context_usage", None)
        if callable(getter):
            return getter()
    except Exception:
        pass
    try:
        getter = getattr(ctx, "getContextUsage", None)
        if callable(getter):
            return getter()
    except Exception:
        pass
    return None


def should_trigger(
    runtime: Runtime,
    entries: list[dict[str, Any]],
    *,
    ctx: Any = None,
    context_window: int | None = None,
    context_usage: Any = None,
    is_idle: bool = True,
) -> dict[str, Any]:
    """Pure decision helper used by maybe_trigger_compaction and tests."""
    cfg = runtime.config
    if cfg.passive:
        return {"trigger": False, "reason": "passive"}
    if runtime.shutdown.is_set():
        return {"trigger": False, "reason": "shutdown"}
    if runtime.compact_in_flight:
        return {"trigger": False, "reason": "compact_in_flight"}
    if runtime.consolidation_in_flight:
        return {"trigger": False, "reason": "consolidation_in_flight"}
    if getattr(runtime, "compact_hook_in_flight", False):
        return {"trigger": False, "reason": "compact_hook_in_flight"}
    if not is_idle:
        return {"trigger": False, "reason": "not_idle"}
    if context_window is None and ctx is not None:
        try:
            context_window = runtime.context_window(ctx)
        except Exception:
            context_window = None
    threshold = resolve_compact_after_tokens(cfg, context_window)
    progress = compaction_progress(runtime, entries)
    result = {
        "trigger": False,
        "reason": "below_threshold",
        "progress": progress,
        "threshold": threshold,
        "label": progress_label(runtime),
        "contextWindow": context_window,
    }
    if progress < threshold:
        return result
    if ctx is not None and context_usage is None:
        context_usage = _safe_context_usage(ctx)
    tokens = _context_usage_tokens(context_usage)
    window = _usage_context_window(context_usage, context_window)
    if not _usage_margin_ok(tokens, window):
        result["reason"] = "context_full"
        return result
    result["trigger"] = True
    result["reason"] = "threshold_reached"
    return result


def maybe_trigger_compaction(runtime: Runtime, ctx: Any) -> bool:
    """Trigger proactive compaction when the source threshold is reached."""
    runtime.ensure_config(cwd_of(ctx))
    cfg = runtime.config
    entries = _read_branch(ctx)
    if entries is None:
        return False
    decision = should_trigger(runtime, entries, ctx=ctx, is_idle=_is_idle(ctx))
    if not decision["trigger"]:
        if decision["reason"] not in ("below_threshold", "passive"):
            debug_log(cfg, "compaction.trigger.skip", decision)
        return False

    progress = int(decision["progress"])
    label = decision["label"]
    notify(
        ctx,
        f"Observational memory: compaction threshold reached (~{progress:,} {label} source tokens); "
        "triggering compaction",
        "info",
    )
    runtime.compact_in_flight = True

    def on_complete(_result: Any) -> None:
        runtime.compact_in_flight = False
        notify(ctx, "Observational memory: compaction complete", "info")

    def on_error(error: Any) -> None:
        runtime.compact_in_flight = False
        message = str(getattr(error, "message", error))
        if message == "Compaction cancelled":
            # The before-compact hook already notified the user with the real reason.
            return
        runtime.record_stage_error(ctx, "compaction", error)
        debug_log(cfg, "compaction.trigger.error", {"error": format_notify_error(message)})

    try:
        if not _is_idle(ctx):
            runtime.compact_in_flight = False
            notify(
                ctx,
                "Observational memory: compaction deferred — agent became busy before compaction",
                "info",
            )
            return False
        current_entries = _read_branch(ctx)
        if current_entries is None:
            runtime.compact_in_flight = False
            return False
        current_progress = compaction_progress(runtime, current_entries)
        if current_progress < int(decision["threshold"]):
            runtime.compact_in_flight = False
            notify(
                ctx,
                "Observational memory: compaction skipped — another compaction already ran before deferred compaction",
                "info",
            )
            return False
        if safe_has_ui(ctx):
            debug_log(cfg, "compaction.trigger.start", {"progress": current_progress, **decision})
        ctx.compact(on_complete=on_complete, on_error=on_error)
        return True
    except Exception as error:
        runtime.compact_in_flight = False
        runtime.record_stage_error(ctx, "compaction", error)
        debug_log(cfg, "compaction.trigger.throw", {"error": format_notify_error(str(error))})
        return False
