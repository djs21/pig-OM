"""Recall exact source evidence behind an observation or reflection id."""
from __future__ import annotations

from typing import Any

from om_kernel.entries import is_source_entry

from .records import (
    is_observations_dropped_entry,
    is_observations_recorded_entry,
    is_reflections_recorded_entry,
)


def _unique(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def _index_ledger(entries: list[dict[str, Any]]) -> dict[str, Any]:
    observations: list[dict[str, Any]] = []
    reflections: list[dict[str, Any]] = []
    dropped: set[str] = set()
    for entry_index, entry in enumerate(entries):
        if is_observations_recorded_entry(entry):
            for record_index, observation in enumerate(entry["data"]["observations"]):
                observations.append({
                    "observation": observation,
                    "entryId": entry.get("id", ""),
                    "entryIndex": entry_index,
                    "recordIndex": record_index,
                })
        elif is_reflections_recorded_entry(entry):
            for record_index, reflection in enumerate(entry["data"]["reflections"]):
                reflections.append({
                    "reflection": reflection,
                    "entryId": entry.get("id", ""),
                    "entryIndex": entry_index,
                    "recordIndex": record_index,
                })
        elif is_observations_dropped_entry(entry):
            dropped.update(entry["data"]["observationIds"])
    return {"observations": observations, "reflections": reflections, "dropped": dropped}


def _resolve_sources(entries: list[dict[str, Any]], observation: dict[str, Any], location: dict[str, Any], dropped: set[str]) -> dict[str, Any]:
    source_ids = _unique(list(observation.get("sourceEntryIds", [])))
    by_id = {entry.get("id"): entry for entry in entries if entry.get("id")}
    source_entries: list[dict[str, Any]] = []
    missing: list[str] = []
    non_source: list[str] = []
    for source_id in source_ids:
        entry = by_id.get(source_id)
        if entry is None:
            missing.append(source_id)
        elif not is_source_entry(entry):
            non_source.append(source_id)
        else:
            source_entries.append(entry)
    return {
        "observation": observation,
        "observationEntryId": location["entryId"],
        "observationRecordIndex": location["recordIndex"],
        "status": "dropped" if observation["id"] in dropped else "active",
        "sourceEntryIds": source_ids,
        "sourceEntries": source_entries,
        "missingSourceEntryIds": missing,
        "nonSourceEntryIds": non_source,
    }


def recall_memory_sources(entries: list[dict[str, Any]], memory_id: str) -> dict[str, Any]:
    indexed = _index_ledger(entries)
    direct_matches = [item for item in indexed["observations"] if item["observation"]["id"] == memory_id]
    reflection_matches = [item for item in indexed["reflections"] if item["reflection"]["id"] == memory_id]
    if not direct_matches and not reflection_matches:
        return {
            "status": "not_found",
            "memoryId": memory_id,
            "kind": None,
            "reflections": [],
            "observations": [],
            "sourceEntries": [],
            "missingSourceEntryIds": [],
            "nonSourceEntryIds": [],
            "missingSupportingObservationIds": [],
            "collision": False,
            "partial": False,
        }

    observations_by_id: dict[str, dict[str, Any]] = {}
    for item in indexed["observations"]:
        observations_by_id.setdefault(item["observation"]["id"], item)

    recalled: dict[str, dict[str, Any]] = {}
    missing_supporting: list[str] = []

    def add_observation(location: dict[str, Any]) -> None:
        key = f"{location['entryId']}:{location['recordIndex']}"
        if key in recalled:
            return
        recalled[key] = _resolve_sources(entries, location["observation"], location, indexed["dropped"])

    for match in direct_matches:
        add_observation(match)
    for item in reflection_matches:
        for obs_id in _unique(list(item["reflection"].get("supportingObservationIds", []))):
            location = observations_by_id.get(obs_id)
            if location is None:
                missing_supporting.append(obs_id)
            else:
                add_observation(location)

    recalled_observations = list(recalled.values())
    recalled_reflections = [
        {
            "reflection": item["reflection"],
            "reflectionEntryId": item["entryId"],
            "reflectionRecordIndex": item["recordIndex"],
        }
        for item in reflection_matches
    ]
    source_entries: list[dict[str, Any]] = []
    seen_source: set[str] = set()
    for match in recalled_observations:
        for entry in match["sourceEntries"]:
            entry_id = entry.get("id", "")
            if entry_id not in seen_source:
                seen_source.add(entry_id)
                source_entries.append(entry)

    missing_sources = _unique([sid for match in recalled_observations for sid in match["missingSourceEntryIds"]])
    non_source_ids = _unique([sid for match in recalled_observations for sid in match["nonSourceEntryIds"]])
    unique_missing_supporting = _unique(missing_supporting)
    match_count = len(direct_matches) + len(reflection_matches)
    return {
        "status": "found",
        "memoryId": memory_id,
        "kind": "mixed" if direct_matches and reflection_matches else ("reflection" if reflection_matches else "observation"),
        "reflections": recalled_reflections,
        "observations": recalled_observations,
        "sourceEntries": source_entries,
        "missingSourceEntryIds": missing_sources,
        "nonSourceEntryIds": non_source_ids,
        "missingSupportingObservationIds": unique_missing_supporting,
        "collision": match_count > 1,
        "partial": bool(missing_sources or non_source_ids or unique_missing_supporting),
    }
