#!/usr/bin/env python3
"""Replay compaction threshold decisions against recorded PiG session files.

Compares the context-based metric (last valid assistant usage + appended entry
estimates, the trigger metric after the fix) with the observer-coverage metric
(observed source tokens, the old trigger metric) around real compactions.
Reads session files only; makes no network or model calls.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from om_slices.compaction.trigger import estimated_context_tokens  # noqa: E402
from om_slices.memory.progress import observed_tokens_since_last_compaction  # noqa: E402

DEFAULT_WINDOW = 256_000
DEFAULT_RATIO = 0.68


def load_entries(path: str) -> list[dict]:
    entries: list[dict] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            try:
                entry = json.loads(line)
            except Exception:
                continue
            if isinstance(entry, dict):
                entries.append(entry)
    return entries


def _assistant_after(entries: list[dict], start: int, end: int) -> int:
    return sum(
        1
        for entry in entries[start:end]
        if entry.get("type") == "message"
        and isinstance(entry.get("message"), dict)
        and entry["message"].get("role") == "assistant"
    )


def replay_session(path: str, *, window: int, ratio: float) -> list[dict]:
    entries = load_entries(path)
    threshold = max(1, int(window * ratio))
    compactions = [i for i, entry in enumerate(entries) if entry.get("type") == "compaction"]
    rows: list[dict] = []
    for ci in compactions:
        entry = entries[ci]
        details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
        previous = max([i for i in compactions if i < ci], default=-1)
        first_context = None
        first_observed = None
        for j in range(previous + 1, ci):
            prefix = entries[: j + 1]
            if first_context is None and estimated_context_tokens(prefix) >= threshold:
                first_context = j
            if first_observed is None and observed_tokens_since_last_compaction(prefix) >= threshold:
                first_observed = j
            if first_context is not None and first_observed is not None:
                break
        tokens_before = entry.get("tokensBefore")
        rows.append({
            "session": os.path.basename(path),
            "compactionIndex": ci,
            "compactor": details.get("compactor"),
            "mode": details.get("mode"),
            "tokensBefore": tokens_before,
            "percentOfWindow": (tokens_before / window * 100) if isinstance(tokens_before, (int, float)) else None,
            "threshold": threshold,
            "firstContextCross": first_context,
            "contextTokensAtCross": estimated_context_tokens(entries[: first_context + 1]) if first_context is not None else None,
            "firstObservedCross": first_observed,
            "observedTokensAtCompaction": observed_tokens_since_last_compaction(entries[:ci]),
            "entriesLostAfterContextCross": (ci - first_context) if first_context is not None else None,
            "assistantTurnsLostAfterContextCross": _assistant_after(entries, first_context + 1, ci) if first_context is not None else None,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("sessions", nargs="*", help="session .jsonl paths (default: recent files under ~/.pig/agent/sessions)")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--ratio", type=float, default=DEFAULT_RATIO)
    parser.add_argument("--recent", type=int, default=4)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    paths = list(args.sessions)
    if not paths:
        candidates = glob.glob(os.path.expanduser("~/.pig/agent/sessions/*/*.jsonl"))
        paths = sorted(candidates, key=os.path.getmtime, reverse=True)[: args.recent]
    rows: list[dict] = []
    for path in paths:
        rows.extend(replay_session(path, window=args.window, ratio=args.ratio))
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print(f"threshold = {int(args.window * args.ratio):,} tokens ({args.ratio:.0%} of {args.window:,})")
    if not rows:
        print("no compactions found")
        return 0
    for row in rows:
        percent = f"{row['percentOfWindow']:.1f}%" if row["percentOfWindow"] is not None else "?"
        context_cross = (
            f"idx {row['firstContextCross']} (~{row['contextTokensAtCross']:,} tok)"
            if row["firstContextCross"] is not None
            else "never"
        )
        observed_cross = f"idx {row['firstObservedCross']}" if row["firstObservedCross"] is not None else "never"
        lost = row["entriesLostAfterContextCross"]
        turns = row["assistantTurnsLostAfterContextCross"]
        lost_text = f"{lost} entries/{turns} assistant turns" if lost is not None else "-"
        print(
            f"{row['session']} comp#{row['compactionIndex']} [{row['compactor']}/{row['mode']}] "
            f"tokensBefore={row['tokensBefore']:,} ({percent})\n"
            f"  context-cross: {context_cross}; observed-cross: {observed_cross}; "
            f"observed-at-compaction={row['observedTokensAtCompaction']:,}; after context-cross: {lost_text}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
