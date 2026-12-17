"""Compaction mode dispatcher: memory / vcc / hybrid."""
from __future__ import annotations

from typing import Any

from om_kernel.runtime import Runtime

from .event import build_event
from .hybrid_flow import run_hybrid_flow
from .memory_flow import run_memory_flow
from .vcc_flow import run_vcc_flow

MODE_HANDLERS = {
    "memory": run_memory_flow,
    "vcc": run_vcc_flow,
    "hybrid": run_hybrid_flow,
}


def dispatch_mode(ctx: Any, runtime: Runtime, event: dict[str, Any]) -> dict[str, Any] | None:
    mode = runtime.config.compaction_mode
    handler = MODE_HANDLERS.get(mode, run_hybrid_flow)
    return handler(ctx, runtime, event)


def handle_before_compact(ctx: Any, runtime: Runtime, data: Any) -> dict[str, Any] | None:
    event = build_event(ctx, runtime, data)
    return dispatch_mode(ctx, runtime, event)
