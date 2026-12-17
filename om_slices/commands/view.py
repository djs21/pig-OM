"""`/om:view` command: print and copy visible/recorded memory content."""
from __future__ import annotations

from typing import Any

from om_kernel.runtime import Runtime, format_notify_error, safe_has_ui

from om_slices.memory.ledger import full_projection, visible_projection
from om_slices.memory.render import observation_to_summary_line, reflection_to_summary_line

from .output import branch_entries, cwd_of, emit_command_output

NOTIFY_CLIP_CHARS = 12_000


def first_arg(args: Any) -> str | None:
    if isinstance(args, list):
        return args[0] if args and isinstance(args[0], str) else None
    if isinstance(args, str):
        parts = args.strip().split()
        return parts[0] if parts else None
    if isinstance(args, dict) and "mode" in args:
        mode = args.get("mode")
        return mode if isinstance(mode, str) else None
    return None


def _render_list(items: list[dict[str, Any]], renderer: Any, empty: str) -> str:
    return "\n".join(renderer(item) for item in items) if items else empty


def render_projection_text(projection: dict[str, Any], scope: str) -> str:
    return "\n".join([
        "── Reflections ──",
        _render_list(projection.get("reflections", []), reflection_to_summary_line, f"No {scope} reflections."),
        "",
        "── Observations ──",
        _render_list(projection.get("observations", []), observation_to_summary_line, f"No {scope} observations."),
    ])


def _clip_for_notify(text: str) -> str:
    if len(text) <= NOTIFY_CLIP_CHARS:
        return text
    return (
        text[:NOTIFY_CLIP_CHARS]
        + f"\n\n...[output clipped at {NOTIFY_CLIP_CHARS:,} of {len(text):,} chars for display; "
        "the full text was copied when clipboard copy succeeded]"
    )


def _try_copy(ctx: Any, text: str) -> bool:
    copier = getattr(ctx, "copy_to_clipboard", None)
    if not callable(copier):
        return False
    try:
        copier(text)
        return True
    except Exception:
        return False


def _for_tui(ctx: Any, output: str) -> None:
    copied = _try_copy(ctx, output)
    suffix = (
        "Copied /om:view output to clipboard."
        if copied
        else "Warning: failed to copy /om:view output to clipboard."
    )
    text = f"{_clip_for_notify(output)}\n\n{suffix}"
    if safe_has_ui(ctx):
        try:
            ctx.notify(text, "info")
            return
        except Exception:
            pass
    try:
        print(output)
    except Exception:
        pass


def register_view_command(ext: Any, runtime: Runtime) -> None:
    def handler(ctx: Any, args: Any = "") -> None:
        try:
            runtime.ensure_config(cwd_of(ctx))
            entries = branch_entries(ctx)
            mode = first_arg(args)
            if mode == "full":
                output = render_projection_text(full_projection(entries), "recorded")
                _for_tui(ctx, output)
                return
            if mode and mode != "visible":
                emit_command_output(ctx, "Usage: /om:view [full]", "info")
                return
            output = render_projection_text(visible_projection(entries), "visible")
            _for_tui(ctx, output)
        except Exception as error:
            emit_command_output(
                ctx,
                f"Observational memory: view failed: {format_notify_error(str(error))}",
                "error",
            )

    ext.command(
        "om:view",
        "Print and copy observational memory content (visible by default, full for recorded memory)",
        handler,
    )
