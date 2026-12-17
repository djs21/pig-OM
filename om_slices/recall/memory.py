"""OM memory-id recall: resolve observations/reflections and render evidence."""
from __future__ import annotations

from typing import Any

from om_kernel.entries import render_recall_source_entries

from om_slices.memory.recall_sources import recall_memory_sources
from om_slices.memory.records import is_memory_id


def _entries_for_ctx(ctx: Any) -> list[dict[str, Any]]:
    try:
        branch = ctx.get_branch()
        if isinstance(branch, list):
            return [entry for entry in branch if isinstance(entry, dict)]
    except Exception:
        pass
    try:
        entries = ctx.get_entries()
        if isinstance(entries, list):
            return [entry for entry in entries if isinstance(entry, dict)]
    except Exception:
        pass
    return []


def _reflection_line(reflection: dict[str, Any]) -> str:
    return f"[{reflection['id']}] {reflection['content']}"


def _observation_line(observation: dict[str, Any], status: str | None = None) -> str:
    dropped = " [dropped]" if status == "dropped" else ""
    return (
        f"[{observation['id']}]{dropped} {observation['timestamp']} "
        f"[{observation['relevance']}] {observation['content']}"
    )


def _render_found_text(result: dict[str, Any]) -> str:
    sections: list[str] = []
    if result.get("collision"):
        sections.append(
            f"Memory id {result['memoryId']} matched multiple observations/reflections; "
            "returning all available evidence from the current branch."
        )
    reflections = result.get("reflections") or []
    if reflections:
        sections.append("Reflections:\n" + "\n".join(_reflection_line(item["reflection"]) for item in reflections))
    observations = result.get("observations") or []
    if observations:
        sections.append(
            "Observations:\n"
            + "\n".join(_observation_line(item["observation"], item.get("status")) for item in observations)
        )
    missing_support = result.get("missingSupportingObservationIds") or []
    if missing_support:
        sections.append(
            "Unavailable supporting observations:\n"
            + "\n".join(
                f"Supporting observation {obs_id} is unavailable on the current branch."
                for obs_id in missing_support
            )
        )
    missing_sources = result.get("missingSourceEntryIds") or []
    non_source = result.get("nonSourceEntryIds") or []
    if missing_sources or non_source:
        parts: list[str] = []
        if missing_sources:
            parts.append(f"missing: {', '.join(missing_sources)}")
        if non_source:
            parts.append(f"non-source: {', '.join(non_source)}")
        sections.append("Unavailable source entries: " + "; ".join(parts))
    source_text = render_recall_source_entries(result.get("sourceEntries") or [])
    if source_text.strip():
        sections.append("Sources:\n" + source_text)
    if not sections:
        sections.append(f"Memory {result['memoryId']} was found, but no source evidence rendered.")
    return "\n\n".join(sections)


def lookup_memory_id(ctx: Any, memory_id: str) -> dict[str, Any]:
    if not is_memory_id(memory_id):
        message = (
            f"Invalid memory id {memory_id!r}: memory ids must be 12 lowercase hex characters."
        )
        return {
            "text": message,
            "details": {"status": "invalid_id", "memoryId": memory_id, "message": message},
        }
    entries = _entries_for_ctx(ctx)
    result = recall_memory_sources(entries, memory_id)
    if result.get("status") == "not_found":
        message = f"No observation or reflection with id {memory_id} was found on the current branch."
        return {
            "text": message,
            "details": {"status": "not_found", "memoryId": memory_id, "message": message},
        }
    text = _render_found_text(result)
    details = {
        "status": "partial" if result.get("partial") else "ok",
        "memoryId": memory_id,
        "kind": result.get("kind"),
        "collision": bool(result.get("collision")),
        "partial": bool(result.get("partial")),
        "reflections": result.get("reflections") or [],
        "observations": result.get("observations") or [],
        "sourceEntries": result.get("sourceEntries") or [],
        "missingSupportingObservationIds": result.get("missingSupportingObservationIds") or [],
        "missingSourceEntryIds": result.get("missingSourceEntryIds") or [],
        "nonSourceEntryIds": result.get("nonSourceEntryIds") or [],
    }
    return {"text": text, "details": details}
