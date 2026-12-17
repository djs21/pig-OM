"""Lifecycle hooks that decide when memory workers run."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import pig_sdk

from om_kernel.runtime import Runtime, detached_ctx, debug_log, notify

from .pipeline import any_stage_due, real_context_tokens, run_consolidation_pipeline


def cwd_of(ctx: Any) -> str:
    try:
        return ctx.cwd
    except Exception:
        pass
    try:
        return ctx.session_manager.get_cwd()
    except Exception:
        return ""


def maybe_launch_consolidation(ctx: Any, runtime: Runtime) -> threading.Thread | None:
    cfg = runtime.ensure_config(cwd_of(ctx))
    if cfg.passive or cfg.compaction_mode == "vcc" or runtime.consolidation_in_flight:
        return None
    try:
        entries = ctx.get_branch()
    except Exception:
        return None
    if not any_stage_due(entries, runtime, real_context_tokens(ctx)):
        return None

    worker_ctx = detached_ctx(runtime.ext)

    def work(cancel_event: threading.Event) -> None:
        run_consolidation_pipeline(worker_ctx, runtime, cancel_event)

    return runtime.launch_consolidation(ctx, work)


def register_memory_triggers(ext: Any, runtime: Runtime, after_idle_consolidation: Callable[[Any], None]) -> None:
    def is_idle_mode(ctx: Any) -> bool:
        return runtime.ensure_config(cwd_of(ctx)).consolidate_when_idle is True

    def on_agent_start(ctx: Any, _data: Any) -> None:
        if not is_idle_mode(ctx):
            maybe_launch_consolidation(ctx, runtime)
            return
        if runtime.abort_consolidation():
            debug_log(runtime.config, "consolidation.aborted", {"reason": "agent_start"})
            if runtime.config.show_worker_notifications:
                notify(ctx, "Observational memory: memory workers paused while the agent runs (consolidateWhenIdle)", "info")

    def on_turn_end(ctx: Any, _data: Any) -> None:
        if is_idle_mode(ctx):
            return
        maybe_launch_consolidation(ctx, runtime)

    def run_after(ctx: Any) -> None:
        if runtime.shutdown.is_set() or runtime.consolidation_abort.is_set():
            return
        try:
            after_idle_consolidation(ctx)
        except Exception:
            pass

    def wait_then_run(thread: threading.Thread | None, ctx: Any) -> None:
        if thread is not None:
            thread.join()
        while runtime.consolidation_in_flight and not runtime.shutdown.is_set():
            current = runtime.consolidation_thread
            if current is not None and current is not threading.current_thread():
                current.join(timeout=0.5)
            else:
                time.sleep(0.05)
        run_after(ctx)

    def on_agent_settled(ctx: Any, _data: Any) -> None:
        thread = maybe_launch_consolidation(ctx, runtime) if is_idle_mode(ctx) else None
        if thread is None and not runtime.consolidation_in_flight:
            run_after(ctx)
            return
        watcher = threading.Thread(target=wait_then_run, args=(thread, ctx), name="om-idle-after", daemon=True)
        watcher.start()

    def on_session_shutdown(ctx: Any, _data: Any) -> None:
        runtime.shutdown.set()
        runtime.abort_consolidation()

    ext.on_event(pig_sdk.EVENT_AGENT_START, on_agent_start)
    ext.on_event(pig_sdk.EVENT_TURN_END, on_turn_end)
    ext.on_event(pig_sdk.EVENT_AGENT_SETTLED, on_agent_settled)
    ext.on_event(pig_sdk.EVENT_SESSION_SHUTDOWN, on_session_shutdown)
