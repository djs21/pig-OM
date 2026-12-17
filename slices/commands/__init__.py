"""Slash commands slice: /om:status and /om:view."""
from __future__ import annotations

from typing import Any

from .status import register_status_command
from .view import register_view_command


def register(ext: Any, runtime: Any) -> None:
    register_status_command(ext, runtime)
    register_view_command(ext, runtime)


__all__ = ["register", "register_status_command", "register_view_command"]
