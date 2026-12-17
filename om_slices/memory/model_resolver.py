"""Per-run model resolution, fallback retry and context-window helpers."""
from __future__ import annotations

import threading
from typing import Any

from om_kernel.runtime import ResolvedModel, Runtime, debug_log, format_notify_error, notify, safe_has_ui
from om_kernel.workers import WorkerError


class ModelResolver:
    """Resolve per-role models, cache the pass, and retry once with fallback."""

    def __init__(self, ctx: Any, runtime: Runtime):
        self.ctx = ctx
        self.runtime = runtime
        self.cached: dict[str, tuple[ResolvedModel | None, str]] = {}
        self.fallback_active: ResolvedModel | None = None
        self.failure_notified = False

    def resolve(self, stage: str) -> ResolvedModel | None:
        if self.fallback_active is not None:
            self.runtime.resolve_failure_notified = False
            return self.fallback_active
        if stage not in self.cached:
            self.cached[stage] = self.runtime.resolve_role_model(self.ctx, stage)
        resolved, reason = self.cached[stage]
        if resolved is not None:
            self.runtime.resolve_failure_notified = False
            return resolved
        debug_log(self.runtime.config, f"{stage}.model_unavailable", {"reason": reason})
        if not self.failure_notified and safe_has_ui(self.ctx):
            notify(self.ctx, f"Observational memory: {stage} skipped — {reason}", "warning")
            self.failure_notified = True
        return None

    def resolve_fallback(self, stage: str) -> ResolvedModel | None:
        if self.fallback_active is not None:
            return self.fallback_active
        resolved, reason = self.runtime.resolve_fallback_model(self.ctx, stage)
        if resolved is None:
            debug_log(self.runtime.config, f"{stage}.fallback_unavailable", {"reason": reason})
            return None
        resolved.fallback_used = True
        debug_log(self.runtime.config, f"{stage}.fallback_active", {
            "provider": resolved.model.get("provider"),
            "id": resolved.model.get("id"),
        })
        return resolved

    def run_stage(
        self,
        ctx: Any,
        runtime: Runtime,
        stage: str,
        resolved: ResolvedModel,
        work: Any,
        cancel_event: threading.Event,
    ) -> Any:
        try:
            return work(resolved)
        except WorkerError as primary_error:
            if cancel_event.is_set():
                raise
            if resolved.fallback_used:
                raise
            fallback = self.resolve_fallback(stage)
            if fallback is None:
                raise
            message = str(primary_error)
            debug_log(runtime.config, f"{stage}.fallback_retry", {
                "primaryError": message,
                "provider": fallback.model.get("provider"),
                "id": fallback.model.get("id"),
            })
            if safe_has_ui(ctx):
                notify(
                    ctx,
                    f"Observational memory: {stage} failed ({format_notify_error(message)}); "
                    "retrying with fallback model",
                    "warning",
                )
            return work(fallback)


def observer_context_window(ctx: Any, runtime: Runtime, resolved: ResolvedModel) -> int | None:
    primary = resolved.model.get("contextWindow")
    usable_primary = primary if isinstance(primary, int) and primary > 0 else None
    fallback_target = runtime.config.fallback_model
    if fallback_target is None:
        return usable_primary
    fallback_model = None
    try:
        fallback_model = ctx.model_registry.find(fallback_target.provider, fallback_target.id)
    except Exception:
        fallback_model = None
    fallback_window = fallback_model.get("contextWindow") if isinstance(fallback_model, dict) else None
    usable_fallback = fallback_window if isinstance(fallback_window, int) and fallback_window > 0 else None
    if usable_primary is None:
        return usable_fallback
    if usable_fallback is None:
        return usable_primary
    return min(usable_primary, usable_fallback)
