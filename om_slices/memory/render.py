"""Rendering memory records into a compaction summary and worker prompts."""
from __future__ import annotations

import math
from typing import Any

from om_kernel.text import estimate_string_tokens

CONTEXT_USAGE_INSTRUCTIONS = """These are condensed memories from earlier in this session.

- Reflections: stable, long-lived facts about the user, project, decisions, and constraints. New reflection lines may include ids in brackets.
- Observations: timestamped events from the conversation history, in chronological order. Observation lines include ids in brackets.

Treat these as past records. When entries conflict, the most recent observation reflects the latest known state. Work that prior observations describe as completed should not be redone unless the user explicitly asks to revisit it.

When exact source context is needed for precision or traceability, use the recall tool with the relevant observation or reflection id. This is especially useful when a reflection materially affects a decision or is too compressed to continue confidently. Do not use recall as broad search or inject raw source unless it is needed."""

SUMMARY_OBSERVATIONS_MIN_SHARE = 0.5


def observation_to_summary_line(observation: dict[str, Any]) -> str:
    return f"[{observation['id']}] {observation['timestamp']} [{observation['relevance']}] {observation['content']}"


def reflection_to_summary_line(reflection: dict[str, Any]) -> str:
    return f"[{reflection['id']}] {reflection['content']}"


def _select_within_budget(records: list[dict[str, Any]], line: Any, budget: int) -> tuple[list[dict[str, Any]], int]:
    kept: list[int] = []
    tokens = 0
    for index in range(len(records) - 1, -1, -1):
        cost = math.ceil(len(line(records[index])) / 4) + 1
        if tokens + cost > budget:
            continue
        tokens += cost
        kept.append(index)
    kept.reverse()
    return [records[i] for i in kept], tokens


def render_summary_with_budget(
    reflections: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    *,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    if not reflections and not observations:
        return {"text": "", "reflections": [], "observations": [], "omittedReflections": 0, "omittedObservations": 0}

    kept_reflections = reflections
    kept_observations = observations
    if max_tokens is not None and max_tokens > 0:
        fixed = (
            estimate_string_tokens(CONTEXT_USAGE_INSTRUCTIONS)
            + estimate_string_tokens("## Reflections\n## Observations\n\n\n\n")
            + 40
        )
        budget = max(0, max_tokens - fixed)
        reserved, reserved_tokens = _select_within_budget(
            observations, observation_to_summary_line, int(budget * SUMMARY_OBSERVATIONS_MIN_SHARE)
        )
        picked_reflections, reflection_tokens = _select_within_budget(
            reflections, reflection_to_summary_line, budget - reserved_tokens
        )
        kept_reflections = picked_reflections
        kept_observations, _ = _select_within_budget(observations, observation_to_summary_line, budget - reflection_tokens)

    omitted_reflections = len(reflections) - len(kept_reflections)
    omitted_observations = len(observations) - len(kept_observations)
    parts: list[str] = [CONTEXT_USAGE_INSTRUCTIONS]
    if kept_reflections:
        parts.append("## Reflections\n" + "\n".join(reflection_to_summary_line(item) for item in kept_reflections))
    if kept_observations:
        parts.append("## Observations\n" + "\n".join(observation_to_summary_line(item) for item in kept_observations))
    if omitted_reflections > 0 or omitted_observations > 0:
        omitted: list[str] = []
        if omitted_reflections > 0:
            omitted.append(f"{omitted_reflections} older reflection{'' if omitted_reflections == 1 else 's'}")
        if omitted_observations > 0:
            omitted.append(f"{omitted_observations} older observation{'' if omitted_observations == 1 else 's'}")
        parts.append(
            f"({' and '.join(omitted)} omitted to fit the summary budget; they remain in the session memory ledger, see /om:view full.)"
        )
    return {
        "text": "\n\n".join(parts),
        "reflections": kept_reflections,
        "observations": kept_observations,
        "omittedReflections": omitted_reflections,
        "omittedObservations": omitted_observations,
    }


def render_summary(reflections: list[dict[str, Any]], observations: list[dict[str, Any]], *, max_tokens: int | None = None) -> str:
    return render_summary_with_budget(reflections, observations, max_tokens=max_tokens)["text"]


def _line_tokens(line: str) -> int:
    return math.ceil(len(line) / 4) + 1


def _pick(records: list[dict[str, Any]], line: Any, budget: int, from_newest: bool) -> tuple[list[dict[str, Any]], int]:
    indexes: list[int] = []
    tokens = 0
    order = range(len(records) - 1, -1, -1) if from_newest else range(len(records))
    for index in order:
        cost = _line_tokens(line(records[index]))
        if tokens + cost > budget:
            continue
        tokens += cost
        indexes.append(index)
    indexes.sort()
    return [records[i] for i in indexes], tokens


def bound_worker_memory(
    reflections: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    max_tokens: float | int,
    *,
    observations_from_oldest: bool = False,
) -> dict[str, Any]:
    if not isinstance(max_tokens, (int, float)) or max_tokens <= 0 or max_tokens == float("inf"):
        return {"reflections": reflections, "observations": observations, "omittedReflections": 0, "omittedObservations": 0}
    budget = int(max_tokens)
    reserved, reserved_tokens = _pick(observations, observation_to_summary_line, budget // 2, not observations_from_oldest)
    kept_reflections, reflection_tokens = _pick(reflections, reflection_to_summary_line, budget - reserved_tokens, True)
    kept_observations, _ = _pick(observations, observation_to_summary_line, budget - reflection_tokens, not observations_from_oldest)
    return {
        "reflections": kept_reflections,
        "observations": kept_observations,
        "omittedReflections": len(reflections) - len(kept_reflections),
        "omittedObservations": len(observations) - len(kept_observations),
    }
