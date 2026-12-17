"""Shared helpers for slash command output."""
from __future__ import annotations

from typing import Any

from om_kernel.runtime import safe_has_ui


def cwd_of(ctx: Any) -> str:
    try:
        value = ctx.cwd
        if isinstance(value, str) and value:
            return value
    except Exception:
        pass
    try:
        value = ctx.session_manager.get_cwd()
        if isinstance(value, str):
            return value
    except Exception:
        pass
    return ""


def emit_command_output(ctx: Any, text: str, level: str = "info") -> None:
    """Notify in the TUI when available, otherwise print for headless runs."""
    if safe_has_ui(ctx):
        try:
            ctx.notify(text, level)
            return
        except Exception:
            pass
    try:
        print(text)
    except Exception:
        pass


def branch_entries(ctx: Any) -> list[dict[str, Any]]:
    try:
        branch = ctx.get_branch()
        if isinstance(branch, list):
            return [entry for entry in branch if isinstance(entry, dict)]
    except Exception:
        pass
    try:
        manager = getattr(ctx, "session_manager", None)
        if manager is not None:
            entries = manager.get_branch()
            if isinstance(entries, list):
                return [entry for entry in entries if isinstance(entry, dict)]
    except Exception:
        pass
    try:
        entries = ctx.get_entries()
        if isinstance(entries, list):
            return [entry for entry in entries if isinstance(entry, dict)]
    except Exception:
        pass
    return []
