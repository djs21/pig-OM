"""Register the single session_before_compact dispatcher hook."""
from __future__ import annotations

from typing import Any

import pig_sdk

from om_kernel.runtime import Runtime, debug_log, format_notify_error, notify

from .event import cwd_of
from .mode import handle_before_compact


def register(ext: Any, runtime: Runtime) -> None:
    def on_before_compact(ctx: Any, data: Any) -> dict[str, Any] | None:
        if runtime.compact_hook_in_flight:
            notify(
                ctx,
                "Observational memory: another compaction is already in progress; cancelling duplicate",
                "warning",
            )
            return {"cancel": True}
        runtime.compact_hook_in_flight = True
        try:
            runtime.ensure_config(cwd_of(ctx))
            return handle_before_compact(ctx, runtime, data if isinstance(data, dict) else {})
        except Exception as error:
            debug_log(runtime.config, "compaction.hook_error", {"error": str(error)})
            notify(
                ctx,
                f"Observational memory: compaction hook failed: {format_notify_error(str(error))}; "
                "delegating to PiG's native compaction",
                "warning",
            )
            return None
        finally:
            runtime.compact_hook_in_flight = False

    ext.on_event(pig_sdk.EVENT_SESSION_BEFORE_COMPACT, on_before_compact)
