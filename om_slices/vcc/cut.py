"""VCC own-cut selection, tail budget, smart keep and token calibration."""
from __future__ import annotations

import math
import re
from typing import Any

from om_kernel.entries import live_message_from_entry, to_llm_safe  # noqa: F401
from om_kernel.text import estimate_message_content_tokens, message_content_chars

from .normalize import normalize

PI_VCC_COMPACT_INSTRUCTION = "__pi_vcc__"
AUTO_CONTINUE_CUSTOM_TYPE = "pi-vcc-auto-continue"
OVERSIZED_TAIL_FACTOR = 2.5
MIN_SMART_TAIL_TOKENS = 5_000
MAX_SMART_TAIL_TOKENS = 25_000
DEFAULT_CHARS_PER_TOKEN = 4.0
MIN_CHARS_PER_TOKEN = 2.0
MAX_CHARS_PER_TOKEN = 6.0

KEEP_TOKEN_RE = re.compile(r"^keep:(\d+)$")
START_KEEP_RE = re.compile(r"^keep:(\d+)(?:\s+|$)([\s\S]*)$")


def parse_keep_and_prompt(args: str | None = None) -> dict[str, Any]:
    trimmed = (args or "").strip()
    if not trimmed:
        return {"followUpPrompt": "", "keepUserTurns": None, "keepUserTurnsExplicit": False}
    start = START_KEEP_RE.match(trimmed)
    if start:
        return {
            "followUpPrompt": start.group(2).strip(),
            "keepUserTurns": int(start.group(1)),
            "keepUserTurnsExplicit": True,
        }
    parts = trimmed.split()
    end = KEEP_TOKEN_RE.match(parts[-1])
    if end:
        prompt = trimmed[: trimmed.rfind(parts[-1])].strip()
        return {
            "followUpPrompt": prompt,
            "keepUserTurns": int(end.group(1)),
            "keepUserTurnsExplicit": True,
        }
    return {"followUpPrompt": trimmed, "keepUserTurns": None, "keepUserTurnsExplicit": False}


def build_pi_vcc_custom_instructions(keep_user_turns: int | None) -> str:
    if keep_user_turns is None:
        return PI_VCC_COMPACT_INSTRUCTION
    return f"{PI_VCC_COMPACT_INSTRUCTION} keep:{keep_user_turns}"


def parse_compaction_instructions(custom_instructions: str | None) -> dict[str, Any]:
    trimmed = (custom_instructions or "").strip()
    if trimmed == PI_VCC_COMPACT_INSTRUCTION:
        return {
            "isPiVcc": True,
            "keepUserTurns": 1,
            "keepUserTurnsExplicit": False,
            "followUpPrompt": None,
        }
    keep_prefix = f"{PI_VCC_COMPACT_INSTRUCTION} "
    if trimmed.startswith(keep_prefix):
        parsed = parse_keep_and_prompt(trimmed[len(keep_prefix) :])
        keep = parsed["keepUserTurns"] if parsed["keepUserTurns"] is not None else 1
        return {
            "isPiVcc": True,
            "keepUserTurns": keep,
            "keepUserTurnsExplicit": parsed["keepUserTurnsExplicit"],
            "followUpPrompt": None,
        }
    parsed = parse_keep_and_prompt(custom_instructions)
    keep = parsed["keepUserTurns"] if parsed["keepUserTurns"] is not None else 1
    return {
        "isPiVcc": False,
        "keepUserTurns": keep,
        "keepUserTurnsExplicit": parsed["keepUserTurnsExplicit"],
        "followUpPrompt": parsed["followUpPrompt"] or None,
    }


def normalize_keep_user_turns(keep_user_turns: Any) -> int:
    if isinstance(keep_user_turns, bool) or not isinstance(keep_user_turns, (int, float)):
        return 0
    if not math.isfinite(keep_user_turns):
        return 0
    return max(0, math.floor(keep_user_turns))


def calibrate_chars_per_token(source_chars: int, source_tokens: Any) -> dict[str, Any]:
    if not isinstance(source_tokens, (int, float)) or isinstance(source_tokens, bool):
        return {"mode": "heuristic", "charsPerToken": DEFAULT_CHARS_PER_TOKEN}
    if source_tokens <= 0 or source_chars <= 0:
        return {"mode": "heuristic", "charsPerToken": DEFAULT_CHARS_PER_TOKEN}
    raw = source_chars / source_tokens
    if not math.isfinite(raw) or raw <= 0:
        return {"mode": "heuristic", "charsPerToken": DEFAULT_CHARS_PER_TOKEN}
    clamped = min(MAX_CHARS_PER_TOKEN, max(MIN_CHARS_PER_TOKEN, raw))
    return {
        "mode": "calibrated",
        "charsPerToken": clamped,
        "sourceChars": source_chars,
        "sourceTokens": source_tokens,
        "rawCharsPerToken": raw,
    }


def estimate_tokens_from_chars(chars: int, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    return math.ceil(chars / max(chars_per_token, 0.1))


def is_skipped_custom(message: Any, skip_custom_types: list[str] | tuple[str, ...] | None) -> bool:
    return (
        isinstance(message, dict)
        and message.get("role") == "custom"
        and bool(skip_custom_types)
        and message.get("customType") in (skip_custom_types or ())
    )


def apply_context_edits(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, Any] = {}
    for entry in entries:
        if isinstance(entry, dict) and entry.get("type") == "context_edit":
            target = entry.get("targetId")
            if isinstance(target, str) and target:
                latest[target] = entry.get("replacement")
    projected: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        entry_id = entry.get("id")
        if entry_id not in latest:
            projected.append(entry)
            continue
        replacement = latest[entry_id]
        if replacement is None:
            continue
        edited = dict(entry)
        if isinstance(replacement, dict):
            if entry.get("type") == "message" and isinstance(entry.get("message"), dict):
                message = dict(entry["message"])
                if "content" in replacement:
                    message["content"] = replacement["content"]
                if isinstance(replacement.get("message"), dict):
                    message.update(replacement["message"])
                edited["message"] = message
            elif "content" in replacement:
                edited["content"] = replacement["content"]
            if entry.get("type") == "branch_summary" and "summary" in replacement:
                edited["summary"] = replacement["summary"]
        projected.append(edited)
    return projected


def collect_live_messages(branch_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect live entries/messages after the last compaction.

    PiG ``context_edit`` entries change what targeted entries contribute to
    model context; project them locally (latest edit per target on the active
    branch, ``None`` omits) while keeping the target entry id for recall refs.
    """
    entries = [entry for entry in branch_entries if isinstance(entry, dict)]
    if any(entry.get("type") == "context_edit" for entry in entries):
        projected = apply_context_edits(entries)
        live: list[dict[str, Any]] = []
        for entry in projected:
            if entry.get("type") == "compaction":
                continue
            message = live_message_from_entry(entry)
            if message:
                live.append({"entry": entry, "message": message})
        return live

    last_compaction_idx = -1
    last_kept_id: str | None = None
    for index in range(len(entries) - 1, -1, -1):
        if entries[index].get("type") == "compaction":
            last_compaction_idx = index
            kept = entries[index].get("firstKeptEntryId")
            last_kept_id = kept if isinstance(kept, str) else None
            break
    has_prior = last_compaction_idx >= 0
    has_valid_kept = bool(last_kept_id) and any(entry.get("id") == last_kept_id for entry in entries)
    orphan_recovery = has_prior and not has_valid_kept

    live = []
    if orphan_recovery:
        for entry in entries[last_compaction_idx + 1 :]:
            if entry.get("type") == "compaction":
                continue
            message = live_message_from_entry(entry)
            if message:
                live.append({"entry": entry, "message": message})
        return live

    found_kept = not last_kept_id
    for entry in entries:
        if not found_kept and entry.get("id") == last_kept_id:
            found_kept = True
        if not found_kept or entry.get("type") == "compaction":
            continue
        message = live_message_from_entry(entry)
        if message:
            live.append({"entry": entry, "message": message})
    return live


def prefix_has_renderable_content(live_items: list[dict[str, Any]], skip_custom_types: list[str] | None) -> bool:
    converted: list[dict[str, Any]] = []
    for item in live_items:
        message = item.get("message")
        if is_skipped_custom(message, skip_custom_types):
            continue
        converted.extend(to_llm_safe(message))
    return len(normalize(converted)) > 0


def build_own_cut(
    branch_entries: list[dict[str, Any]],
    keep_user_turns: int = 1,
    skip_custom_types: list[str] | None = None,
) -> dict[str, Any]:
    normalized_keep = normalize_keep_user_turns(keep_user_turns)
    live = collect_live_messages(branch_entries)
    if not live:
        return {"ok": False, "reason": "no_live_messages"}
    if len(live) <= 2:
        return {"ok": False, "reason": "too_few_live_messages"}
    if not prefix_has_renderable_content(live, skip_custom_types):
        return {"ok": False, "reason": "no_live_messages"}

    user_indices = [i for i, item in enumerate(live) if item["message"].get("role") == "user"]

    def compact_all(fallback: bool) -> dict[str, Any]:
        return {
            "ok": True,
            "messages": [item["message"] for item in live],
            "selectedIds": [item["entry"].get("id", "") for item in live],
            "firstKeptEntryId": "",
            "compactAll": True,
            "keptUserTurns": 0,
            "totalUserTurns": len(user_indices),
            "requestedKeepUserTurns": normalized_keep,
            "keepFallbackToCompactAll": fallback,
        }

    if normalized_keep <= 0:
        return compact_all(False)
    target_user_idx = len(user_indices) - normalized_keep
    cut_idx = user_indices[target_user_idx] if target_user_idx >= 0 else -1
    if cut_idx <= 0:
        return compact_all(True)
    if not prefix_has_renderable_content(live[:cut_idx], skip_custom_types):
        return compact_all(True)
    return {
        "ok": True,
        "messages": [item["message"] for item in live[:cut_idx]],
        "selectedIds": [item["entry"].get("id", "") for item in live[:cut_idx]],
        "firstKeptEntryId": live[cut_idx]["entry"].get("id", ""),
        "compactAll": False,
        "keptUserTurns": len(user_indices) - target_user_idx,
        "totalUserTurns": len(user_indices),
        "requestedKeepUserTurns": normalized_keep,
        "keepFallbackToCompactAll": False,
    }


def find_budget_cut_index(live: list[dict[str, Any]], max_tokens: int, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    acc = 0
    crossed = -1
    for index in range(len(live) - 1, -1, -1):
        content = live[index]["message"].get("content")
        acc += estimate_message_content_tokens(content, chars_per_token)
        if acc >= max_tokens:
            crossed = index
            break
    if crossed < 0:
        return -1
    for index in range(max(crossed, 1), len(live)):
        if live[index]["message"].get("role") != "toolResult":
            return index
    return -1


def apply_tail_budget(
    branch_entries: list[dict[str, Any]],
    cut: dict[str, Any],
    *,
    max_tokens: int | None = None,
    oversized_factor: float | None = None,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    skip_custom_types: list[str] | None = None,
) -> dict[str, Any]:
    if not cut.get("ok"):
        return cut
    budget = max_tokens if max_tokens is not None else MAX_SMART_TAIL_TOKENS
    factor = oversized_factor if oversized_factor is not None else OVERSIZED_TAIL_FACTOR
    live = collect_live_messages(branch_entries)

    def renders(idx: int) -> bool:
        return prefix_has_renderable_content(live[:idx], skip_custom_types)

    def budget_result(idx: int, kind: str) -> dict[str, Any]:
        return {
            "ok": True,
            "messages": [item["message"] for item in live[:idx]],
            "selectedIds": [item["entry"].get("id", "") for item in live[:idx]],
            "firstKeptEntryId": live[idx]["entry"].get("id", ""),
            "compactAll": False,
            "keptUserTurns": sum(1 for item in live[idx:] if item["message"].get("role") == "user"),
            "totalUserTurns": sum(1 for item in live if item["message"].get("role") == "user"),
            "requestedKeepUserTurns": cut.get("requestedKeepUserTurns", 0),
            "keepFallbackToCompactAll": False,
            "budgetCut": kind,
        }

    if cut.get("compactAll"):
        if not cut.get("keepFallbackToCompactAll"):
            return cut
        idx = find_budget_cut_index(live, budget, chars_per_token)
        if idx < 0 or not renders(idx):
            return cut
        return budget_result(idx, "no_anchor")

    tail_start = len(cut.get("messages") or [])
    tail_tokens = sum(
        estimate_message_content_tokens(live[i]["message"].get("content"), chars_per_token)
        for i in range(tail_start, len(live))
    )
    if tail_tokens <= budget * factor:
        return cut
    idx = find_budget_cut_index(live, budget, chars_per_token)
    if idx <= tail_start:
        return cut
    return budget_result(idx, "oversized_tail")


def _tail_tokens_for_keep(branch_entries: list[dict[str, Any]], keep_user_turns: int, chars_per_token: float) -> int | None:
    cut = build_own_cut(branch_entries, keep_user_turns)
    if not cut.get("ok") or cut.get("compactAll"):
        return None
    kept_id = cut.get("firstKeptEntryId")
    index = next((i for i, entry in enumerate(branch_entries) if entry.get("id") == kept_id), -1)
    if index < 0:
        return None
    chars = 0
    for entry in branch_entries[index:]:
        if entry.get("type") != "message" or not isinstance(entry.get("message"), dict):
            continue
        chars += message_content_chars(entry["message"].get("content"))
    return estimate_tokens_from_chars(chars, chars_per_token)


def resolve_smart_keep_user_turns(
    branch_entries: list[dict[str, Any]],
    *,
    requested_keep_user_turns: int | None,
    explicit: bool,
    smart_keep_tail: bool,
    min_tokens: int = MIN_SMART_TAIL_TOKENS,
    max_tokens: int = MAX_SMART_TAIL_TOKENS,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> dict[str, Any]:
    base_keep = requested_keep_user_turns if requested_keep_user_turns is not None else 1
    if explicit or not smart_keep_tail:
        return {"keepUserTurns": base_keep, "smartAdjusted": False, "fromKeep": base_keep}
    base_tokens = _tail_tokens_for_keep(branch_entries, base_keep, chars_per_token)
    if base_tokens is None or base_tokens > min_tokens:
        return {"keepUserTurns": base_keep, "smartAdjusted": False, "fromKeep": base_keep}
    base_cut = build_own_cut(branch_entries, base_keep)
    total_user_turns = base_cut.get("totalUserTurns", 0) if base_cut.get("ok") else 0
    selected = base_keep
    for keep in range(base_keep + 1, total_user_turns + 1):
        tokens = _tail_tokens_for_keep(branch_entries, keep, chars_per_token)
        if tokens is None or tokens > max_tokens:
            break
        selected = keep
    return {"keepUserTurns": selected, "smartAdjusted": selected != base_keep, "fromKeep": base_keep}
