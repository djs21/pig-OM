"""Observer, reflector and dropper worker agents.

Each agent is a short child agent session with one recording tool. Tool calls
accumulate structured records; the session ends with a plain-text ack.
"""
from __future__ import annotations

from typing import Any

from om_kernel.runtime import ResolvedModel
from om_kernel.settings import Config
from om_kernel.text import (
    estimate_string_tokens,
    hash_id,
    now_timestamp,
    observation_line_token_count,
    truncate_record_content,
)
from om_kernel.workers import WorkerError, make_tool, run_worker, worker_timeout_seconds

from .agent_validation import (
    OBSERVATION_TIMESTAMP_PATTERN,
    join_or_empty,
    normalize_reflection_content,
    normalize_source_entry_ids,
    normalize_supporting_observation_ids,
)
from .coverage import (
    observation_pool_metrics,
    observation_to_dropper_line,
    observation_to_reflector_line,
    reflection_coverage_map,
    select_drop_candidates,
)
from .prompts import DROPPER_SYSTEM, OBSERVER_SYSTEM, REFLECTOR_SYSTEM
from .render import reflection_to_summary_line

def _run_tool_worker(
    ctx: Any,
    resolved: ResolvedModel,
    cfg: Config,
    *,
    system_prompt: str,
    user_text: str,
    tool: Any,
    thinking: str | None,
    cancel_event: Any,
) -> dict[str, Any]:
    timeout = worker_timeout_seconds()
    return run_worker(
        ctx,
        system_prompt=system_prompt,
        user_text=user_text,
        tool=tool,
        model=resolved.model,
        thinking=thinking,
        timeout=timeout,
        cancel_event=cancel_event,
    )


def run_observer(
    ctx: Any,
    resolved: ResolvedModel,
    cfg: Config,
    *,
    prior_reflections: list[str],
    prior_observations: list[str],
    chunk: str,
    allowed_source_entry_ids: list[str],
    thinking: str | None,
    cancel_event: Any,
) -> list[dict[str, Any]] | None:
    conversation = chunk.strip()
    if not conversation:
        return None
    accumulated: dict[str, dict[str, Any]] = {}

    def record_observations(_tctx: Any, params: dict[str, Any]) -> dict[str, Any]:
        observations = params.get("observations")
        if not isinstance(observations, list):
            observations = []
        added = duplicates = rejected = 0
        for obs in observations:
            if not isinstance(obs, dict):
                rejected += 1
                continue
            source_ids = normalize_source_entry_ids(obs.get("sourceEntryIds"), allowed_source_entry_ids)
            content = obs.get("content")
            timestamp = obs.get("timestamp")
            relevance = obs.get("relevance")
            if (
                source_ids is None
                or not isinstance(content, str)
                or not content
                or not isinstance(timestamp, str)
                or relevance not in ("low", "medium", "high", "critical")
            ):
                rejected += 1
                continue
            content = truncate_record_content(content)
            obs_id = hash_id(content)
            if obs_id in accumulated:
                duplicates += 1
                continue
            item = {
                "id": obs_id,
                "content": content,
                "timestamp": timestamp,
                "relevance": relevance,
                "sourceEntryIds": source_ids,
            }
            item["tokenCount"] = observation_line_token_count(item)
            accumulated[obs_id] = item
            added += 1
        rejected_part = (
            f" {rejected} observation{'' if rejected == 1 else 's'} rejected for missing or invalid sourceEntryIds."
            if rejected > 0
            else ""
        )
        ack = (
            f"Recorded {added} new observation{'' if added == 1 else 's'} "
            + (f"({duplicates} duplicate{'' if duplicates == 1 else 's'} skipped)." if duplicates > 0 else ".")
            + rejected_part
            + f" Total so far this run: {len(accumulated)}. "
            + "Continue if the chunk still has uncovered content; otherwise stop calling the tool and emit a short plain-text confirmation."
        )
        return {"content": ack}

    tool = make_tool(
        "record_observations",
        "Record observations",
        "Record a batch of new observations distilled from the conversation chunk. "
        "Call this multiple times as you work through the chunk. Stop calling when coverage is complete, "
        "then emit a short plain-text confirmation to end the run.",
        {
            "type": "object",
            "properties": {
                "observations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "timestamp": {"type": "string", "pattern": OBSERVATION_TIMESTAMP_PATTERN},
                            "content": {"type": "string", "minLength": 1},
                            "relevance": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                            "sourceEntryIds": {
                                "type": "array",
                                "items": {"type": "string", "minLength": 1},
                                "minItems": 1,
                            },
                        },
                        "required": ["timestamp", "content", "relevance", "sourceEntryIds"],
                    },
                }
            },
            "required": ["observations"],
        },
        record_observations,
    )
    user_text = (
        f"CURRENT REFLECTIONS:\n{join_or_empty(prior_reflections)}\n\n"
        f"CURRENT OBSERVATIONS:\n{join_or_empty(prior_observations)}\n\n"
        f"Current local time: {now_timestamp()}\n\n"
        "Compress the following new conversation chunk into observations by calling record_observations one or more times. "
        "Do not restate facts already present in current reflections or current observations. Prefer inline conversation "
        "timestamps when assigning times; fall back to the current local time above only if no message timestamp applies. "
        "Stop calling the tool and reply with a short plain-text confirmation once the chunk is fully covered.\n\n"
        f"NEW CONVERSATION CHUNK:\n{conversation}"
    )
    try:
        _run_tool_worker(
            ctx, resolved, cfg, system_prompt=OBSERVER_SYSTEM, user_text=user_text, tool=tool,
            thinking=thinking, cancel_event=cancel_event,
        )
    except WorkerError:
        if accumulated:
            return list(accumulated.values())
        raise
    return list(accumulated.values()) if accumulated else None


def run_reflector(
    ctx: Any,
    resolved: ResolvedModel,
    cfg: Config,
    *,
    reflections: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    thinking: str | None,
    cancel_event: Any,
) -> list[dict[str, Any]] | None:
    if not observations:
        return None
    coverage_by_id = reflection_coverage_map(observations, reflections)
    allowed_observation_ids = [item["id"] for item in observations]
    existing_ids = {item["id"] for item in reflections}
    accumulated: dict[str, dict[str, Any]] = {}

    def record_reflections(_tctx: Any, params: dict[str, Any]) -> dict[str, Any]:
        proposals = params.get("reflections")
        if not isinstance(proposals, list):
            proposals = []
        added = duplicates = rejected = 0
        for proposal in proposals:
            if not isinstance(proposal, dict):
                rejected += 1
                continue
            content = normalize_reflection_content(proposal.get("content"))
            support = normalize_supporting_observation_ids(proposal.get("supportingObservationIds"), allowed_observation_ids)
            if not content or not support:
                rejected += 1
                continue
            reflection_id = hash_id(content)
            if reflection_id in existing_ids or reflection_id in accumulated:
                duplicates += 1
                continue
            accumulated[reflection_id] = {
                "id": reflection_id,
                "content": content,
                "supportingObservationIds": support,
                "tokenCount": estimate_string_tokens(content),
            }
            added += 1
        return {
            "content": (
                f"Recorded {added} reflection{'' if added == 1 else 's'}; "
                f"{duplicates} duplicate{'' if duplicates == 1 else 's'}; {rejected} rejected. "
                f"Total this run: {len(accumulated)}."
            )
        }

    tool = make_tool(
        "record_reflections",
        "Record reflections",
        "Record new durable reflections with supporting observation ids.",
        {
            "type": "object",
            "properties": {
                "reflections": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "minLength": 1},
                            "supportingObservationIds": {
                                "type": "array",
                                "items": {"type": "string", "minLength": 1},
                                "minItems": 1,
                            },
                        },
                        "required": ["content", "supportingObservationIds"],
                    },
                    "minItems": 1,
                }
            },
            "required": ["reflections"],
        },
        record_reflections,
    )
    observation_lines = [
        observation_to_reflector_line(item, coverage_by_id.get(item["id"], "none")) for item in observations
    ]
    user_text = (
        f"CURRENT REFLECTIONS:\n{join_or_empty([reflection_to_summary_line(item) for item in reflections])}\n\n"
        f"CURRENT OBSERVATIONS:\n{join_or_empty(observation_lines)}\n\n"
        "Crystallize any missing durable facts or patterns into new reflections. If nothing is stable enough, do not call the tool."
    )
    try:
        _run_tool_worker(
            ctx, resolved, cfg, system_prompt=REFLECTOR_SYSTEM, user_text=user_text, tool=tool,
            thinking=thinking, cancel_event=cancel_event,
        )
    except WorkerError:
        if accumulated:
            return list(accumulated.values())
        raise
    return list(accumulated.values()) if accumulated else None


def run_dropper(
    ctx: Any,
    resolved: ResolvedModel,
    cfg: Config,
    *,
    reflections: list[dict[str, Any]],
    observations: list[dict[str, Any]],
    target_tokens: int,
    thinking: str | None,
    cancel_event: Any,
) -> list[str] | None:
    if not observations:
        return None
    metrics = observation_pool_metrics(observations, target_tokens)
    if metrics["maxDropsAllowed"] <= 0:
        return None
    coverage_by_id = reflection_coverage_map(observations, reflections)
    allowed = {item["id"]: item for item in observations}
    proposed_ids: list[str] = []
    proposed: set[str] = set()

    def drop_observations(_tctx: Any, params: dict[str, Any]) -> dict[str, Any]:
        ids = params.get("ids")
        if not isinstance(ids, list):
            ids = []
        added = 0
        seen_in_request: set[str] = set()
        for obs_id in ids:
            if not isinstance(obs_id, str) or obs_id not in allowed:
                continue
            if obs_id in seen_in_request:
                continue
            seen_in_request.add(obs_id)
            if obs_id in proposed:
                continue
            proposed.add(obs_id)
            proposed_ids.append(obs_id)
            added += 1
        return {
            "content": (
                f"Queued {added} drop candidate{'' if added == 1 else 's'}. "
                f"Candidates this run: {len(proposed_ids)}. Maximum drops allowed: {metrics['maxDropsAllowed']}."
            )
        }

    tool = make_tool(
        "drop_observations",
        "Drop observations",
        "Propose active observation ids that are safe to remove from compacted memory.",
        {
            "type": "object",
            "properties": {
                "ids": {"type": "array", "items": {"type": "string", "minLength": 1}, "minItems": 1},
                "reason": {"type": "string"},
            },
            "required": ["ids"],
        },
        drop_observations,
    )
    observation_lines = [
        observation_to_dropper_line(item, coverage_by_id.get(item["id"], "none")) for item in observations
    ]
    fullness_percent = round(metrics["fullness"] * 100)
    user_text = (
        f"CURRENT REFLECTIONS:\n{join_or_empty([reflection_to_summary_line(item) for item in reflections])}\n\n"
        f"CURRENT OBSERVATIONS:\n{join_or_empty(observation_lines)}\n\n"
        f"Active observation pool: ~{metrics['observationTokens']:,} tokens; target: ~{target_tokens:,} tokens; "
        f"fullness against target: ~{fullness_percent:,}%; over target by ~{metrics['tokensOverTarget']:,} tokens.\n"
        f"Maximum drops allowed this run: {metrics['maxDropsAllowed']:,} "
        f"observation{'' if metrics['maxDropsAllowed'] == 1 else 's'}. This maximum is sized to move the active pool "
        "toward the target if every proposed drop is clearly safe.\n"
        "This maximum is a hard upper bound, not a target. Drop fewer or none if fewer observations are clearly safe."
    )
    try:
        _run_tool_worker(
            ctx, resolved, cfg, system_prompt=DROPPER_SYSTEM, user_text=user_text, tool=tool,
            thinking=thinking, cancel_event=cancel_event,
        )
    except WorkerError:
        if proposed_ids:
            pass
        else:
            raise
    dropped = select_drop_candidates(proposed_ids, observations, metrics["maxDropsAllowed"], reflections)
    return dropped or None
