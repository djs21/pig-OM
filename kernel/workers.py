"""Child-session worker bridge.

PiG exposes no fire-and-forget model call to an extension; the supported path
is a host-owned child agent session (``ctx.create_agent_session``). A worker
gets its own system prompt, one custom tool, no project resources, no
extensions and compaction disabled. Each run is synchronous and isolated, so a
background thread can own a whole worker stage without blocking event
delivery.
"""
from __future__ import annotations

import threading
from typing import Any

import pig_sdk
from pig_sdk import CreateAgentSessionOptions, ResourceOptions, ToolDefinition


class WorkerError(RuntimeError):
    """A worker model call failed at the stream/API level."""

    def __init__(self, message: str, stop_reason: str | None = None):
        super().__init__(message)
        self.stop_reason = stop_reason


def _thinking_for(model: dict[str, Any], requested: str | None) -> str:
    level = requested or "low"
    if not model.get("reasoning"):
        return "off"
    return level


def worker_timeout_seconds() -> float:
    try:
        import os

        raw = os.environ.get("OBSERVATIONAL_MEMORY_WORKER_TIMEOUT", "300")
        value = float(raw)
        return value if value > 40 else 40.0
    except Exception:
        return 300.0


def run_worker(
    ctx: Any,
    *,
    system_prompt: str,
    user_text: str,
    tool: ToolDefinition,
    model: dict[str, Any],
    thinking: str | None = None,
    timeout: float | None = None,
    cancel_event: Any = None,
) -> dict[str, Any]:
    """Run one child agent session with a single custom tool.

    Returns ``{"messages": [...], "last_assistant": {...} | None}``. Raises
    :class:`WorkerError` when the run ends with no assistant text and a
    terminal stream failure (error/aborted stop reason).
    """
    options = CreateAgentSessionOptions(
        model=model,
        in_memory=True,
        custom_tools=[tool],
        tools=[tool.name],
        resources=ResourceOptions(
            system_prompt=system_prompt,
            no_context_files=True,
            no_skills=True,
            no_extensions=True,
            no_prompt_templates=True,
            no_themes=True,
        ),
        settings={"compaction": {"enabled": False}},
        thinking_level=_thinking_for(model, thinking),
    )
    session = ctx.create_agent_session(options)
    timer: threading.Timer | None = None
    aborted = False
    cancelled = False
    done = threading.Event()

    def _on_timeout() -> None:
        nonlocal aborted
        if done.is_set():
            return
        aborted = True
        try:
            session.abort()
        except Exception:
            pass

    def _watch_cancel() -> None:
        nonlocal cancelled
        while not done.is_set():
            if cancel_event is not None and cancel_event.wait(0.2):
                if done.is_set():
                    return
                cancelled = True
                try:
                    session.abort()
                except Exception:
                    pass
                return
            if cancel_event is None:
                return

    limit = timeout if timeout is not None else worker_timeout_seconds()
    watcher: threading.Thread | None = None
    try:
        timer = threading.Timer(limit, _on_timeout)
        timer.daemon = True
        timer.start()
        if cancel_event is not None:
            watcher = threading.Thread(target=_watch_cancel, name="om-worker-cancel", daemon=True)
            watcher.start()
        session.prompt(user_text)
        messages = session.messages()
    except Exception as exc:
        if cancelled or aborted:
            messages = []
        else:
            raise WorkerError(f"worker child session failed: {exc}") from exc
    finally:
        done.set()
        if timer is not None:
            timer.cancel()
        try:
            session.dispose()
        except Exception:
            pass

    if cancelled:
        raise WorkerError("worker cancelled", "aborted")

    last_assistant = None
    for message in reversed(messages or []):
        if isinstance(message, dict) and message.get("role") == "assistant":
            last_assistant = message
            break

    if aborted:
        raise WorkerError(f"worker timed out after {limit:.0f}s", "aborted")

    if last_assistant is not None:
        stop = last_assistant.get("stopReason")
        if stop in ("error", "aborted") and not _has_assistant_text(last_assistant):
            error_message = last_assistant.get("errorMessage") or ""
            raise WorkerError(
                f"stream ended with stopReason {stop!r}" + (f": {error_message}" if error_message else ""),
                str(stop),
            )
    return {"messages": messages or [], "last_assistant": last_assistant}


def _has_assistant_text(message: dict[str, Any]) -> bool:
    content = message.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) and part["text"].strip():
                return True
    return False


def make_tool(
    name: str,
    label: str,
    description: str,
    parameters: dict[str, Any],
    execute: Any,
) -> ToolDefinition:
    return ToolDefinition(
        name=name,
        label=label,
        description=description,
        parameters=parameters,
        execute=execute,
    )
