"""Observational memory + VCC hybrid compaction PiG extension composition root."""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pig_sdk  # noqa: E402

from om_kernel.runtime import Runtime, debug_log, format_notify_error  # noqa: E402

from om_slices.commands import register as register_commands  # noqa: E402
from om_slices.compaction.hook import register as register_compaction_hook  # noqa: E402
from om_slices.compaction.trigger import maybe_trigger_compaction  # noqa: E402
from om_slices.memory.triggers import register_memory_triggers  # noqa: E402
from om_slices.recall.tool import register as register_recall_tool  # noqa: E402
from om_slices.vcc.tree import register as register_tree_hook  # noqa: E402

EXTENSION_NAME = "observational-memory"


def _compaction_details(data: object) -> dict:
    event = data if isinstance(data, dict) else {}
    entry = event.get("compactionEntry") or event.get("compaction_entry")
    if not isinstance(entry, dict):
        return {}
    details = entry.get("details")
    return details if isinstance(details, dict) else {}


def new_extension() -> pig_sdk.Extension:
    ext = pig_sdk.Extension(EXTENSION_NAME)
    runtime = Runtime(ext)

    # One session_before_compact dispatcher (memory / vcc / hybrid).
    register_compaction_hook(ext, runtime)

    # Branch summary hook for tree navigation.
    register_tree_hook(ext, runtime)

    # Unified recall tool (OM memory ids + VCC session recall).
    register_recall_tool(ext, runtime)

    # /om:status and /om:view commands.
    register_commands(ext, runtime)

    # Single agent_settled lifecycle owner: memory consolidation then compaction trigger.
    register_memory_triggers(ext, runtime, lambda ctx: maybe_trigger_compaction(runtime, ctx))

    def on_session_compact(ctx: object, data: object) -> None:
        details = _compaction_details(data)
        if details.get("compactor") != "observational-memory":
            return
        event = data if isinstance(data, dict) else {}
        prompt = runtime.pending_followup_prompt
        runtime.pending_followup_prompt = None
        if not prompt or event.get("willRetry") or event.get("will_retry"):
            return
        try:
            sender = getattr(ctx, "send_user_message", None)
            if callable(sender):
                sender(prompt)
        except Exception as error:
            debug_log(
                runtime.config,
                "compaction.follow_up_failed",
                {"error": format_notify_error(str(error))},
            )

    def on_session_compact_failed(_ctx: object, _data: object) -> None:
        runtime.pending_followup_prompt = None

    ext.on_event(pig_sdk.EVENT_SESSION_COMPACT, on_session_compact)
    ext.on_event(pig_sdk.EVENT_SESSION_COMPACT_FAILED, on_session_compact_failed)
    return ext
