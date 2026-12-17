"""Compile a VCC-only compaction result from PiG session entries."""
from __future__ import annotations

import re
from typing import Any

from om_kernel.entries import to_summary_message
from om_kernel.settings import Config
from om_kernel.text import message_content_chars

from .cut import (
    DEFAULT_CHARS_PER_TOKEN,
    apply_tail_budget,
    build_own_cut,
    calibrate_chars_per_token,
    estimate_tokens_from_chars,
    is_skipped_custom,
    parse_compaction_instructions,
    resolve_smart_keep_user_turns,
)
from .summary import compile_ranked

SECTION_HEADER_RE = re.compile(r"^\[(.+?)\]", re.MULTILINE)


def format_tokens(count: int) -> str:
    if count >= 1000:
        return f"{count / 1000:.1f}k"
    return str(count)


def format_compaction_stats(stats: dict[str, Any]) -> str:
    budget_cut = stats.get("budgetCut")
    if budget_cut:
        reason = "no user anchor" if budget_cut == "no_anchor" else "oversized tail"
        return (
            f"observational-memory: kept ~{format_tokens(stats.get('keptTokensEst', 0))} tok tail "
            f"(mid-turn cut, {reason}), summarized {stats.get('summarized', 0)}."
        )
    notes = [f"summarized {stats.get('summarized', 0)}"]
    if stats.get("smartKeepAdjusted"):
        notes.append("smart-keep")
    return (
        f"observational-memory: kept {stats.get('keptUserTurns', 0)}/{stats.get('totalUserTurns', 0)} turns, "
        f"~{format_tokens(stats.get('keptTokensEst', 0))} tok ({', '.join(notes)})."
    )


def _session_global_index(ctx: Any) -> dict[str, int]:
    """Session-global entry id -> #N mapping (recall slice is canonical)."""
    if ctx is None:
        return {}
    try:
        from om_slices.recall.index import get_session_global_index_by_id

        mapping = get_session_global_index_by_id(ctx)
        if mapping is not None:
            return mapping
    except Exception:
        pass
    # Fallback until/if the recall slice helper is unavailable: count persisted
    # message entries in session order; extension-message placement is handled
    # by the canonical recall index when present.
    try:
        session_manager = getattr(ctx, "session_manager", None)
        entries = ctx.get_entries() if hasattr(ctx, "get_entries") else session_manager.get_entries()
    except Exception:
        return {}
    mapping: dict[str, int] = {}
    index = 0
    for entry in entries or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("type") != "message" or entry.get("message") is None:
            continue
        entry_id = entry.get("id")
        if isinstance(entry_id, str) and entry_id and entry_id not in mapping:
            mapping[entry_id] = index
        index += 1
    return mapping


def _preparation_file_ops(preparation: dict[str, Any]) -> dict[str, list[str]]:
    raw = preparation.get("fileOps")
    if not isinstance(raw, dict):
        return {"readFiles": [], "modifiedFiles": []}
    read = raw.get("read") or raw.get("readFiles") or []
    written = raw.get("written") or []
    edited = raw.get("edited") or []
    return {
        "readFiles": [str(item) for item in read if isinstance(item, str)],
        "modifiedFiles": [str(item) for item in list(written) + list(edited) if isinstance(item, str)],
    }


def _preparation_tokens_before(preparation: dict[str, Any]) -> int:
    value = preparation.get("tokensBefore")
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def compile_vcc_compaction(
    ctx: Any,
    cfg: Config,
    branch_entries: list[dict[str, Any]],
    preparation: dict[str, Any] | None = None,
    custom_instructions: str | None = None,
    *,
    reason: str | None = None,
    will_retry: bool = False,
    provider: str | None = None,
    source_index_by_id: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build VCC cut + summary. Returns ok/delegate/reason or full result."""
    entries = [entry for entry in branch_entries if isinstance(entry, dict)]
    prep = preparation if isinstance(preparation, dict) else {}
    parsed = parse_compaction_instructions(custom_instructions)
    is_pi_vcc = parsed["isPiVcc"]
    keep_user_turns = parsed["keepUserTurns"]
    keep_explicit = parsed["keepUserTurnsExplicit"]
    follow_up_prompt = parsed["followUpPrompt"]

    skip_for_providers = [item.lower() for item in cfg.skip_for_providers]
    if not is_pi_vcc and provider and provider.lower() in skip_for_providers:
        return {
            "ok": False,
            "reason": "skipped_provider",
            "delegate": True,
            "isPiVcc": is_pi_vcc,
            "followUpPrompt": follow_up_prompt,
        }

    previous_summary = prep.get("previousSummary")
    previous_summary = previous_summary if isinstance(previous_summary, str) else None
    tokens_before = _preparation_tokens_before(prep)

    calibration_cut = build_own_cut(entries, 0)
    calibration_message_chars = (
        sum(message_content_chars(message.get("content")) for message in calibration_cut.get("messages", []))
        if calibration_cut.get("ok")
        else 0
    )
    calibration_summary_chars = len(previous_summary) if previous_summary else 0
    token_estimate = calibrate_chars_per_token(
        calibration_message_chars + calibration_summary_chars, tokens_before
    )
    chars_per_token = token_estimate["charsPerToken"]

    smart_keep = resolve_smart_keep_user_turns(
        entries,
        requested_keep_user_turns=keep_user_turns if keep_explicit else None,
        explicit=keep_explicit,
        smart_keep_tail=cfg.smart_keep_tail,
        chars_per_token=chars_per_token,
    )
    own_cut = build_own_cut(entries, smart_keep["keepUserTurns"], cfg.skip_custom_types)
    if own_cut.get("ok") and not keep_explicit:
        own_cut = apply_tail_budget(
            entries,
            own_cut,
            chars_per_token=chars_per_token,
            skip_custom_types=cfg.skip_custom_types,
        )
    if not own_cut.get("ok"):
        fallback_to_core = (not is_pi_vcc) and (reason == "overflow" or will_retry)
        return {
            "ok": False,
            "reason": own_cut.get("reason", "no_live_messages"),
            "delegate": fallback_to_core,
            "isPiVcc": is_pi_vcc,
            "followUpPrompt": follow_up_prompt,
            "reasonKind": reason,
            "willRetry": will_retry,
        }

    agent_messages = list(own_cut.get("messages") or [])
    agent_selected_ids = list(own_cut.get("selectedIds") or [])
    pairs = [
        (message, agent_selected_ids[index] if index < len(agent_selected_ids) else "")
        for index, message in enumerate(agent_messages)
        if not is_skipped_custom(message, cfg.skip_custom_types)
    ]
    filtered_messages = [pair[0] for pair in pairs]
    filtered_ids = [pair[1] for pair in pairs]

    global_index = source_index_by_id
    if global_index is None:
        global_index = _session_global_index(ctx)
    converted_messages: list[dict[str, Any]] = []
    source_indices: list[int | None] = []
    for message, entry_id in zip(filtered_messages, filtered_ids):
        converted = to_summary_message(message)
        if not converted:
            continue
        converted_messages.append(converted)
        source_indices.append(global_index.get(entry_id))

    first_kept_entry_id = own_cut.get("firstKeptEntryId", "")
    kept_index = next(
        (i for i, entry in enumerate(entries) if entry.get("id") == first_kept_entry_id), -1
    )
    kept_entries = (
        [entry for entry in entries[kept_index:] if entry.get("type") == "message"]
        if kept_index >= 0
        else []
    )
    kept_chars = sum(
        message_content_chars(entry["message"].get("content"))
        for entry in kept_entries
        if isinstance(entry.get("message"), dict)
    )
    stats = {
        "summarized": len(filtered_messages),
        "kept": len(kept_entries),
        "keptUserTurns": own_cut.get("keptUserTurns", 0),
        "totalUserTurns": own_cut.get("totalUserTurns", 0),
        "requestedKeepUserTurns": own_cut.get("requestedKeepUserTurns", 0),
        "keepUserTurnsExplicit": keep_explicit,
        "keepFallbackToCompactAll": own_cut.get("keepFallbackToCompactAll", False),
        "keptTokensEst": estimate_tokens_from_chars(kept_chars, chars_per_token),
        "smartKeepAdjusted": smart_keep["smartAdjusted"],
        "smartFromKeep": smart_keep["fromKeep"],
        "reason": reason,
        "willRetry": will_retry,
    }
    if own_cut.get("budgetCut"):
        stats["budgetCut"] = own_cut["budgetCut"]

    file_ops = _preparation_file_ops(prep)
    ranking = {
        "maxBriefChars": round(cfg.vcc_brief_budget_tokens * chars_per_token),
        "maxBriefCharsCeiling": round(cfg.vcc_brief_ceiling_tokens * chars_per_token),
        "briefCharsPerBlock": round(cfg.vcc_brief_tokens_per_block * chars_per_token),
    }
    summary = compile_ranked(
        converted_messages,
        source_indices=source_indices,
        previous_summary=previous_summary,
        file_ops=file_ops,
        track_commands=cfg.track_commands,
        ranking=ranking,
    )
    sections = SECTION_HEADER_RE.findall(summary)
    details = {
        "type": "om.folded",
        "version": 1,
        "fullFold": False,
        "observations": [],
        "reflections": [],
        "foldThroughEntryId": first_kept_entry_id or "",
        "compactor": "observational-memory",
        "mode": "vcc",
        "omVccSummary": summary,
        "sections": sections,
        "sourceMessageCount": len(filtered_messages),
        "previousSummaryUsed": bool(previous_summary),
        "reason": reason,
        "willRetry": will_retry,
    }
    return {
        "ok": True,
        "delegate": False,
        "isPiVcc": is_pi_vcc,
        "followUpPrompt": follow_up_prompt,
        "summary": summary,
        "firstKeptEntryId": first_kept_entry_id,
        "selectedIds": filtered_ids,
        "tokensBefore": tokens_before,
        "previousSummaryUsed": bool(previous_summary),
        "details": details,
        "stats": stats,
        "smartKeep": smart_keep,
        "tokenEstimate": token_estimate,
        "budgetCut": own_cut.get("budgetCut"),
        "reasonKind": reason,
        "willRetry": will_retry,
    }
