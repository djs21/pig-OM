"""Fold and projection over the observation-memory ledger."""
from __future__ import annotations

from typing import Any

from .records import (
    OM_FOLDED,
    is_memory_details,
    is_observations_dropped_data,
    is_observations_dropped_entry,
    is_observations_recorded_entry,
    is_reflections_recorded_entry,
)


class FoldedLedger:
    def __init__(self) -> None:
        self.observations: list[dict[str, Any]] = []
        self.active_observations: list[dict[str, Any]] = []
        self.dropped_observation_ids: set[str] = set()
        self.reflections: list[dict[str, Any]] = []
        self.observations_by_id: dict[str, dict[str, Any]] = {}
        self.reflections_by_id: dict[str, dict[str, Any]] = {}


def _fold_end_index(entries: list[dict[str, Any]], up_to_entry_id: str | None) -> int:
    if not up_to_entry_id:
        return len(entries) - 1
    for index, entry in enumerate(entries):
        if entry.get("id") == up_to_entry_id:
            return index
    return len(entries) - 1


def fold_ledger(entries: list[dict[str, Any]], up_to_entry_id: str | None = None) -> FoldedLedger:
    observations: dict[str, dict[str, Any]] = {}
    reflections: dict[str, dict[str, Any]] = {}
    dropped: set[str] = set()
    end = _fold_end_index(entries, up_to_entry_id)

    for index in range(0, min(end + 1, len(entries))):
        entry = entries[index]
        if not isinstance(entry, dict):
            continue
        if is_observations_recorded_entry(entry):
            for observation in entry["data"]["observations"]:
                if observation["id"] not in observations:
                    observations[observation["id"]] = observation
            continue
        if is_reflections_recorded_entry(entry):
            for reflection in entry["data"]["reflections"]:
                if reflection["id"] not in reflections:
                    reflections[reflection["id"]] = reflection
            continue
        if entry.get("type") == "custom" and entry.get("customType") == "om.observations.dropped":
            data = entry.get("data")
            if isinstance(data, dict) and is_observations_dropped_data(data):
                dropped.update(data["observationIds"])

    ledger = FoldedLedger()
    ledger.observations = list(observations.values())
    ledger.observations_by_id = observations
    ledger.dropped_observation_ids = dropped
    ledger.active_observations = [item for item in ledger.observations if item["id"] not in dropped]
    ledger.reflections = list(reflections.values())
    ledger.reflections_by_id = reflections
    return ledger


def entry_index_by_id(entries: list[dict[str, Any]]) -> dict[str, int]:
    return {entry.get("id", ""): index for index, entry in enumerate(entries) if entry.get("id")}


def _coverage_fold(
    entries: list[dict[str, Any]],
    indexes: dict[str, int],
    observations_boundary: int,
    reflections_boundary: int,
    drops_boundary: int,
) -> dict[str, list[dict[str, Any]]]:
    observations: list[dict[str, Any]] = []
    reflections: list[dict[str, Any]] = []
    observation_ids: set[str] = set()
    reflection_ids: set[str] = set()
    dropped: set[str] = set()

    def covered(entry: dict[str, Any], boundary: int) -> bool:
        covers = entry.get("data", {}).get("coversUpToId")
        idx = indexes.get(covers) if isinstance(covers, str) else None
        return idx is not None and boundary >= 0 and idx <= boundary

    for entry in entries:
        if is_observations_recorded_entry(entry) and covered(entry, observations_boundary):
            for observation in entry["data"]["observations"]:
                if observation["id"] in observation_ids:
                    continue
                observation_ids.add(observation["id"])
                observations.append(observation)
            continue
        if is_reflections_recorded_entry(entry) and covered(entry, reflections_boundary):
            for reflection in entry["data"]["reflections"]:
                if reflection["id"] in reflection_ids:
                    continue
                reflection_ids.add(reflection["id"])
                reflections.append(reflection)
            continue
        if is_observations_dropped_entry(entry) and covered(entry, drops_boundary):
            dropped.update(entry["data"]["observationIds"])

    return {
        "observations": [item for item in observations if item["id"] not in dropped],
        "reflections": reflections,
    }


def full_projection(entries: list[dict[str, Any]], up_to_entry_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
    boundary = len(entries) - 1 if not up_to_entry_id else entry_index_by_id(entries).get(up_to_entry_id, -1)
    return _coverage_fold(entries, entry_index_by_id(entries), boundary, boundary, boundary)


def _latest_v3_compaction_details(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    for entry in reversed(entries):
        if entry.get("type") != "compaction":
            continue
        details = entry.get("details")
        if is_memory_details(details):
            return details
    return None


def visible_projection(entries: list[dict[str, Any]], up_to_entry_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
    if not up_to_entry_id:
        details = _latest_v3_compaction_details(entries)
        if details is None:
            return {"observations": [], "reflections": []}
        return {"observations": list(details["observations"]), "reflections": list(details["reflections"])}
    return build_compaction_projection(entries, up_to_entry_id, observations_pool_max_tokens=float("inf"))


def latest_full_fold_boundary_id(entries: list[dict[str, Any]]) -> str | None:
    indexes = entry_index_by_id(entries)
    for entry in reversed(entries):
        if entry.get("type") != "compaction":
            continue
        details = entry.get("details")
        if not is_memory_details(details) or not details.get("fullFold"):
            continue
        fold_through = details.get("foldThroughEntryId")
        if isinstance(fold_through, str) and fold_through in indexes:
            return fold_through
        first_kept = entry.get("firstKeptEntryId")
        if isinstance(first_kept, str) and first_kept and first_kept in indexes:
            return first_kept
    return None


def build_compaction_projection(
    entries: list[dict[str, Any]],
    first_kept_entry_id: str,
    *,
    observations_pool_max_tokens: float | int = 20_000,
) -> dict[str, Any]:
    indexes = entry_index_by_id(entries)
    full_fold_boundary = latest_full_fold_boundary_id(entries)
    maintenance = indexes.get(full_fold_boundary, -1) if full_fold_boundary else -1
    observation_boundary = indexes.get(first_kept_entry_id, -1)
    normal = _coverage_fold(entries, indexes, observation_boundary, maintenance, maintenance)
    observation_tokens = sum(item.get("tokenCount", 0) for item in normal["observations"])
    full_fold = observation_tokens >= observations_pool_max_tokens
    if full_fold:
        boundary = indexes.get(first_kept_entry_id, -1)
        projection = _coverage_fold(entries, indexes, boundary, boundary, boundary)
    else:
        projection = normal

    details = {
        "type": OM_FOLDED,
        "version": 1,
        "fullFold": full_fold,
        "observations": projection["observations"],
        "reflections": projection["reflections"],
        "foldThroughEntryId": first_kept_entry_id,
    }
    return {
        "fullFold": full_fold,
        "observations": projection["observations"],
        "reflections": projection["reflections"],
        "details": details,
    }


def diff_projection(visible: dict[str, list[dict[str, Any]]], full: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    visible_obs = {item["id"] for item in visible["observations"]}
    full_obs = {item["id"] for item in full["observations"]}
    visible_ref = {item["id"] for item in visible["reflections"]}
    return {
        "observationsOnlyInFull": [item for item in full["observations"] if item["id"] not in visible_obs],
        "reflectionsOnlyInFull": [item for item in full["reflections"] if item["id"] not in visible_ref],
        "droppedOnlyInFull": [item for item in visible["observations"] if item["id"] not in full_obs],
    }
