"""Validation helpers for memory worker agent recording tools."""
from __future__ import annotations

from typing import Any

from om_kernel.text import truncate_record_content

OBSERVATION_TIMESTAMP_PATTERN = "^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}$"


def join_or_empty(items: list[str]) -> str:
    return "\n".join(items) if items else "(none yet)"


def normalize_source_entry_ids(source_ids: Any, allowed_ids: list[str]) -> list[str] | None:
    if not isinstance(source_ids, list) or not source_ids:
        return None
    allowed_order = {entry_id: index for index, entry_id in enumerate(allowed_ids)}
    seen: set[str] = set()
    for entry_id in source_ids:
        if not isinstance(entry_id, str) or entry_id not in allowed_order:
            return None
        seen.add(entry_id)
    if not seen:
        return None
    return sorted(seen, key=lambda entry_id: allowed_order[entry_id])


def normalize_supporting_observation_ids(ids: Any, allowed_ids: list[str]) -> list[str] | None:
    if not isinstance(ids, list) or not ids:
        return None
    allowed_order: dict[str, int] = {}
    for index, obs_id in enumerate(allowed_ids):
        allowed_order.setdefault(obs_id, index)
    seen: set[str] = set()
    for obs_id in ids:
        if not isinstance(obs_id, str) or obs_id not in allowed_order:
            return None
        seen.add(obs_id)
    if not seen:
        return None
    return sorted(seen, key=lambda obs_id: allowed_order[obs_id])


def normalize_reflection_content(content: Any) -> str | None:
    if not isinstance(content, str):
        return None
    normalized = truncate_record_content(content.strip())
    if not normalized or "\r" in normalized or "\n" in normalized:
        return None
    return normalized
