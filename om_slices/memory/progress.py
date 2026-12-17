"""Coverage watermarks and token accounting for memory consolidation."""
from __future__ import annotations

from typing import Any

from om_kernel.entries import is_source_entry
from om_kernel.text import estimate_entry_tokens

from .records import (
    OM_OBSERVATIONS_DROPPED,
    OM_OBSERVATIONS_RECORDED,
    OM_REFLECTIONS_RECORDED,
)


def entry_index_for_id(entries: list[dict[str, Any]], entry_id: str | None) -> int:
    if not entry_id:
        return -1
    for index, entry in enumerate(entries):
        if entry.get("id") == entry_id:
            return index
    return -1


def _indexes(entries: list[dict[str, Any]]) -> dict[str, int]:
    return {entry.get("id", ""): index for index, entry in enumerate(entries) if entry.get("id")}


def _valid_coverage_entry(entry: dict[str, Any], custom_type: str) -> bool:
    if entry.get("type") != "custom" or entry.get("customType") != custom_type:
        return False
    data = entry.get("data")
    if not isinstance(data, dict) or not isinstance(data.get("coversUpToId"), str):
        return False
    if custom_type == OM_OBSERVATIONS_RECORDED:
        return isinstance(data.get("observations"), list) and len(data["observations"]) > 0
    if custom_type == OM_REFLECTIONS_RECORDED:
        return isinstance(data.get("reflections"), list) and len(data["reflections"]) > 0
    return isinstance(data.get("observationIds"), list) and len(data["observationIds"]) > 0


def latest_coverage_index(entries: list[dict[str, Any]], custom_type: str) -> int:
    indexes = _indexes(entries)
    latest = -1
    for entry in entries:
        if not _valid_coverage_entry(entry, custom_type):
            continue
        covered = indexes.get(entry["data"]["coversUpToId"])
        if covered is not None and covered > latest:
            latest = covered
    return latest


def latest_coverage_marker_id(entries: list[dict[str, Any]], custom_type: str) -> str | None:
    indexes = _indexes(entries)
    latest_index = -1
    latest_marker: str | None = None
    for entry in entries:
        if not _valid_coverage_entry(entry, custom_type):
            continue
        marker = entry["data"]["coversUpToId"]
        covered = indexes.get(marker)
        if covered is not None and covered > latest_index:
            latest_index = covered
            latest_marker = marker
    return latest_marker


def earlier_coverage_marker_id(entries: list[dict[str, Any]], first_id: str | None, second_id: str | None) -> str | None:
    if not first_id:
        return second_id
    if not second_id:
        return first_id
    indexes = _indexes(entries)
    first_index = indexes.get(first_id)
    second_index = indexes.get(second_id)
    if first_index is None:
        return second_id if second_index is not None else None
    if second_index is None:
        return first_id
    return first_id if first_index <= second_index else second_id


def raw_tokens_after_index(entries: list[dict[str, Any]], index: int) -> int:
    total = 0
    for i in range(max(0, index + 1), len(entries)):
        if is_source_entry(entries[i]):
            total += estimate_entry_tokens(entries[i])
    return total


def raw_tokens_since_coverage(entries: list[dict[str, Any]], custom_type: str) -> int:
    return raw_tokens_after_index(entries, latest_coverage_index(entries, custom_type))


def raw_tokens_since_observation_coverage(entries: list[dict[str, Any]]) -> int:
    return raw_tokens_since_coverage(entries, OM_OBSERVATIONS_RECORDED)


def raw_tokens_since_reflection_coverage(entries: list[dict[str, Any]]) -> int:
    return raw_tokens_since_coverage(entries, OM_REFLECTIONS_RECORDED)


def observed_tokens_since_reflection_coverage(entries: list[dict[str, Any]]) -> int:
    reflection_index = latest_coverage_index(entries, OM_REFLECTIONS_RECORDED)
    observation_index = latest_coverage_index(entries, OM_OBSERVATIONS_RECORDED)
    if observation_index <= reflection_index:
        return 0
    total = 0
    for i in range(reflection_index + 1, min(observation_index + 1, len(entries))):
        if is_source_entry(entries[i]):
            total += estimate_entry_tokens(entries[i])
    return total


def raw_tokens_since_drop_coverage(entries: list[dict[str, Any]]) -> int:
    return raw_tokens_since_coverage(entries, OM_OBSERVATIONS_DROPPED)


def find_last_compaction_index(entries: list[dict[str, Any]]) -> int:
    for i in range(len(entries) - 1, -1, -1):
        if entries[i].get("type") == "compaction":
            return i
    return -1


def context_tokens_from_usage(usage: Any) -> int | None:
    if not isinstance(usage, dict):
        return None
    total = usage.get("totalTokens")
    if isinstance(total, (int, float)) and not isinstance(total, bool) and total > 0:
        return int(total)
    parts = [usage.get(key) for key in ("input", "output", "cacheRead", "cacheWrite")]
    if all(isinstance(p, (int, float)) and not isinstance(p, bool) for p in parts):
        summed = int(sum(parts))
        return summed if summed > 0 else None
    return None


def _valid_assistant_context_tokens(entry: dict[str, Any]) -> int | None:
    if entry.get("type") != "message" or not isinstance(entry.get("message"), dict):
        return None
    message = entry["message"]
    if message.get("role") != "assistant":
        return None
    if message.get("stopReason") in ("aborted", "error"):
        return None
    return context_tokens_from_usage(message.get("usage"))


def real_context_tokens_after_compaction(entries: list[dict[str, Any]], compaction_index: int) -> int | None:
    for i in range(compaction_index + 1, len(entries)):
        value = _valid_assistant_context_tokens(entries[i])
        if value is not None:
            return value
    return None


def real_context_tokens_at_coverage(entries: list[dict[str, Any]], coverage_index: int) -> int | None:
    for i in range(min(coverage_index, len(entries) - 1), -1, -1):
        value = _valid_assistant_context_tokens(entries[i])
        if value is not None:
            return value
    return None


def real_tokens_since_anchor(entries: list[dict[str, Any]], custom_type: str | None, current_context_tokens: int) -> int | None:
    coverage_index = latest_coverage_index(entries, custom_type) if custom_type else -1
    compaction_index = find_last_compaction_index(entries)
    if compaction_index > coverage_index:
        baseline = real_context_tokens_after_compaction(entries, compaction_index)
        if baseline is None:
            return None
        delta = current_context_tokens - baseline
        return delta if delta >= 0 else None
    if coverage_index >= 0:
        baseline = real_context_tokens_at_coverage(entries, coverage_index)
        if baseline is None:
            return None
        delta = current_context_tokens - baseline
        return delta if delta >= 0 else None
    return max(0, current_context_tokens)


def compaction_range_start_index(entries: list[dict[str, Any]]) -> int:
    compaction_index = find_last_compaction_index(entries)
    if compaction_index == -1:
        return 0
    first_kept = entries[compaction_index].get("firstKeptEntryId")
    index = entry_index_for_id(entries, first_kept if isinstance(first_kept, str) else None)
    return index if index != -1 else compaction_index + 1


def raw_tokens_since_last_compaction(entries: list[dict[str, Any]]) -> int:
    return raw_tokens_after_index(entries, compaction_range_start_index(entries) - 1)


def observed_tokens_since_last_compaction(entries: list[dict[str, Any]]) -> int:
    start = compaction_range_start_index(entries)
    coverage_index = latest_coverage_index(entries, OM_OBSERVATIONS_RECORDED)
    if coverage_index < start:
        return 0
    total = 0
    for i in range(start, min(coverage_index + 1, len(entries))):
        if is_source_entry(entries[i]):
            total += estimate_entry_tokens(entries[i])
    return total


def unobserved_source_span_before(entries: list[dict[str, Any]], cut_index: int) -> dict[str, int] | None:
    coverage_index = latest_coverage_index(entries, OM_OBSERVATIONS_RECORDED)
    start = max(coverage_index + 1, compaction_range_start_index(entries))
    first_index = -1
    last_index = -1
    entry_count = 0
    tokens = 0
    for i in range(start, min(cut_index, len(entries))):
        if not is_source_entry(entries[i]):
            continue
        if first_index == -1:
            first_index = i
        last_index = i
        entry_count += 1
        tokens += estimate_entry_tokens(entries[i])
    if first_index == -1:
        return None
    return {"firstIndex": first_index, "lastIndex": last_index, "entryCount": entry_count, "tokens": tokens}
