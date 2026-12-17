"""Memory ledger records: observations, reflections, folds and validation.

Observation memory is an append-only ledger stored as custom entries on the
session branch:

* ``om.observations.recorded`` - batch of observations plus ``coversUpToId``
* ``om.reflections.recorded``  - batch of reflections plus ``coversUpToId``
* ``om.observations.dropped``  - tombstoned observation ids plus ``coversUpToId``
* ``om.folded``                - compaction summary details (``MemoryDetails``)
"""
from __future__ import annotations

import re
from typing import Any

OM_OBSERVATIONS_RECORDED = "om.observations.recorded"
OM_REFLECTIONS_RECORDED = "om.reflections.recorded"
OM_OBSERVATIONS_DROPPED = "om.observations.dropped"
OM_FOLDED = "om.folded"

RELEVANCE_VALUES = ("low", "medium", "high", "critical")
MEMORY_ID_PATTERN = re.compile(r"^[a-f0-9]{12}$")

MEMORY_CUSTOM_TYPES = (
    OM_OBSERVATIONS_RECORDED,
    OM_REFLECTIONS_RECORDED,
    OM_OBSERVATIONS_DROPPED,
)


def is_memory_id(value: Any) -> bool:
    return isinstance(value, str) and bool(MEMORY_ID_PATTERN.match(value))


def _non_empty(value: Any) -> bool:
    return isinstance(value, str) and len(value) > 0


def _non_empty_strings(value: Any) -> bool:
    return isinstance(value, list) and len(value) > 0 and all(_non_empty(item) for item in value)


def _is_relevance(value: Any) -> bool:
    return isinstance(value, str) and value in RELEVANCE_VALUES


def _is_token_count(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def is_observation(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and is_memory_id(value.get("id"))
        and _non_empty(value.get("content"))
        and _non_empty(value.get("timestamp"))
        and _is_relevance(value.get("relevance"))
        and _non_empty_strings(value.get("sourceEntryIds"))
        and _is_token_count(value.get("tokenCount"))
    )


def is_reflection(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and is_memory_id(value.get("id"))
        and _non_empty(value.get("content"))
        and not re.search(r"[\r\n]", value.get("content", ""))
        and _non_empty_strings(value.get("supportingObservationIds"))
        and _is_token_count(value.get("tokenCount"))
    )


def is_observations_recorded_data(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("observations"), list)
        and len(value["observations"]) > 0
        and all(is_observation(item) for item in value["observations"])
        and _non_empty(value.get("coversUpToId"))
    )


def is_reflections_recorded_data(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and isinstance(value.get("reflections"), list)
        and len(value["reflections"]) > 0
        and all(is_reflection(item) for item in value["reflections"])
        and _non_empty(value.get("coversUpToId"))
    )


def is_observations_dropped_data(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and _non_empty_strings(value.get("observationIds"))
        and _non_empty(value.get("coversUpToId"))
    )


def is_memory_details(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and value.get("type") == OM_FOLDED
        and value.get("version") == 1
        and isinstance(value.get("fullFold"), bool)
        and isinstance(value.get("observations"), list)
        and all(is_observation(item) for item in value["observations"])
        and isinstance(value.get("reflections"), list)
        and all(is_reflection(item) for item in value["reflections"])
        and (value.get("foldThroughEntryId") is None or isinstance(value.get("foldThroughEntryId"), str))
    )


def is_recorded_entry(entry: dict[str, Any], custom_type: str) -> bool:
    return entry.get("type") == "custom" and entry.get("customType") == custom_type


def is_observations_recorded_entry(entry: dict[str, Any]) -> bool:
    return is_recorded_entry(entry, OM_OBSERVATIONS_RECORDED) and is_observations_recorded_data(entry.get("data"))


def is_reflections_recorded_entry(entry: dict[str, Any]) -> bool:
    return is_recorded_entry(entry, OM_REFLECTIONS_RECORDED) and is_reflections_recorded_data(entry.get("data"))


def is_observations_dropped_entry(entry: dict[str, Any]) -> bool:
    return is_recorded_entry(entry, OM_OBSERVATIONS_DROPPED) and is_observations_dropped_data(entry.get("data"))


def build_observations_recorded_data(observations: list[dict[str, Any]], covers_up_to_id: str) -> dict[str, Any] | None:
    if not observations or not _non_empty(covers_up_to_id):
        return None
    return {"observations": observations, "coversUpToId": covers_up_to_id}


def build_reflections_recorded_data(reflections: list[dict[str, Any]], covers_up_to_id: str) -> dict[str, Any] | None:
    if not reflections or not _non_empty(covers_up_to_id):
        return None
    return {"reflections": reflections, "coversUpToId": covers_up_to_id}


def build_observations_dropped_data(observation_ids: list[str], covers_up_to_id: str) -> dict[str, Any] | None:
    if not observation_ids or not _non_empty(covers_up_to_id):
        return None
    return {"observationIds": observation_ids, "coversUpToId": covers_up_to_id}


def build_memory_details(
    *,
    full_fold: bool,
    observations: list[dict[str, Any]],
    reflections: list[dict[str, Any]],
    fold_through_entry_id: str,
    mode: str,
    vcc_summary: str | None = None,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "type": OM_FOLDED,
        "version": 1,
        "fullFold": full_fold,
        "observations": observations,
        "reflections": reflections,
        "foldThroughEntryId": fold_through_entry_id,
        "compactor": "observational-memory",
        "mode": mode,
    }
    if vcc_summary is not None:
        details["omVccSummary"] = vcc_summary
    return details
