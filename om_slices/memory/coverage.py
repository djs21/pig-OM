"""Reflection coverage evidence and active observation pool metrics."""
from __future__ import annotations

import math
from typing import Any

from om_kernel.text import observation_line_token_count, timestamp_ms

COVERAGE_TIERS = ("none", "partial", "strong")
COVERAGE_DROP_RANK = {"strong": 0, "partial": 1, "none": 2}
RELEVANCE_DROP_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


def reflection_support_counts(reflections: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for reflection in reflections:
        for obs_id in set(reflection.get("supportingObservationIds", [])):
            counts[obs_id] = counts.get(obs_id, 0) + 1
    return counts


def coverage_tier_for_count(count: int) -> str:
    if count <= 0:
        return "none"
    if count == 1:
        return "partial"
    return "strong"


def reflection_coverage_map(observations: list[dict[str, Any]], reflections: list[dict[str, Any]]) -> dict[str, str]:
    counts = reflection_support_counts(reflections)
    return {obs["id"]: coverage_tier_for_count(counts.get(obs["id"], 0)) for obs in observations}


def observation_to_dropper_line(observation: dict[str, Any], coverage: str) -> str:
    return (
        f"[{observation['id']}] {observation['timestamp']} [{observation['relevance']}] "
        f"[coverage: {coverage}] {observation['content']}"
    )


def observation_to_reflector_line(observation: dict[str, Any], coverage: str) -> str:
    return observation_to_dropper_line(observation, coverage)


def observation_token_sum(observations: list[dict[str, Any]]) -> int:
    return sum(observation_line_token_count(item) for item in observations)


def max_drop_count_for_pool(observations: list[dict[str, Any]], observation_tokens: int, target_tokens: int) -> int:
    count = len(observations)
    if count == 0 or observation_tokens <= 0:
        return 0
    if target_tokens < 0:
        return 0
    over = observation_tokens - target_tokens
    if over <= 0:
        return 0
    average = observation_tokens / count
    if average <= 0:
        return 0
    return min(count, max(1, math.ceil(over / average)))


def observation_pool_metrics(observations: list[dict[str, Any]], target_tokens: int) -> dict[str, Any]:
    tokens = observation_token_sum(observations)
    count = len(observations)
    tokens_over = max(0, tokens - target_tokens)
    max_drops = max_drop_count_for_pool(observations, tokens, target_tokens)
    fullness = tokens / target_tokens if tokens > 0 and target_tokens > 0 else 0.0
    over_target = target_tokens >= 0 and tokens > target_tokens
    return {
        "observationTokens": tokens,
        "targetTokens": target_tokens,
        "tokensOverTarget": tokens_over,
        "fullness": fullness,
        "activeObservationCount": count,
        "droppableCount": count,
        "maxDropsAllowed": max_drops,
        "overTarget": over_target,
        "ready": over_target and max_drops > 0,
    }


def normalize_drop_observation_ids(ids: list[str] | None, observations: list[dict[str, Any]]) -> list[str] | None:
    if not ids:
        return None
    allowed = {item["id"] for item in observations}
    result: list[str] = []
    seen: set[str] = set()
    for obs_id in ids:
        if obs_id not in allowed or obs_id in seen:
            continue
        seen.add(obs_id)
        result.append(obs_id)
    return result or None


def select_drop_candidates(ids: list[str], observations: list[dict[str, Any]], max_drops: int, reflections: list[dict[str, Any]]) -> list[str]:
    if max_drops <= 0 or not ids:
        return []
    by_id = {item["id"]: item for item in observations}
    coverage = reflection_coverage_map(observations, reflections)
    first_index: dict[str, int] = {}
    for index, obs_id in enumerate(ids):
        first_index.setdefault(obs_id, index)

    candidates = []
    for obs_id, index in first_index.items():
        observation = by_id.get(obs_id)
        if observation is None:
            continue
        candidates.append((obs_id, index, observation))

    def sort_key(candidate: tuple[str, int, dict[str, Any]]) -> tuple[int, int, float, int]:
        _, index, observation = candidate
        return (
            COVERAGE_DROP_RANK[coverage.get(observation["id"], "none")],
            RELEVANCE_DROP_RANK.get(observation["relevance"], 1),
            timestamp_ms(observation["timestamp"]),
            index,
        )

    candidates.sort(key=sort_key)
    return [item[0] for item in candidates[:max_drops]]
