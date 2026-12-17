"""Reproducible offline benchmark: memory vs vcc vs hybrid compaction.

Builds a deterministic 48-turn fixture (files, git commits, tracked commands,
unique recall probes, synthetic memory observations/reflections and a prior
full-fold compaction), then runs the real session_before_compact hook for each
mode. Reads no user sessions and makes no network/model calls.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.helpers import FakeCtx, FakeExt, FakeRuntime, assistant, tool_result, user  # noqa: E402

import pig_sdk  # noqa: E402

from om_kernel.settings import Config  # noqa: E402
from om_kernel.text import estimate_string_tokens, hash_id  # noqa: E402
from om_slices.compaction.hook import register as register_compaction_hook  # noqa: E402
from om_slices.memory.records import (  # noqa: E402
    OM_OBSERVATIONS_RECORDED,
    OM_REFLECTIONS_RECORDED,
)
from om_slices.recall.index import load_view  # noqa: E402
from om_slices.recall.search import search_entries_detailed  # noqa: E402

TURNS = 48
PROBES = {
    7: "zephyr_marker_alpha",
    19: "quartz_marker_beta",
    33: "nebula_marker_gamma",
}


def build_fixture():
    entries = []
    parent = None
    for i in range(1, TURNS + 1):
        marker = PROBES.get(i, "")
        wording = (
            f"Refactor module {i} in src/module_{i}.py so the token pipeline handles edge cases "
            f"cleanly and update its tests. {marker} "
            "Keep the public API stable and verify the change with the test suite before committing. "
            + ("Review every branch, error path, and retry boundary carefully before reporting back. " * 4)
        )
        u = user(f"u{i}", wording, parent)
        entries.append(u)
        parent = u["id"]
        calls = [("write", {"path": f"src/module_{i}.py", "content": f"# module {i}\n" + "\n".join(
            f"def handle_{i}_{line}(value):\n    # validate and transform token input for module {i}\n"
            f"    return value + {line}  # stable public behaviour, no API break"
            for line in range(1, 181)
        )})]
        if i % 6 == 0:
            hash_value = f"{i:07x}"
            calls.append(("bash", {"command": f"git commit -m 'fix: update module {i} pipeline'"}))
            calls.append(("bash", {"command": f"npm test -- --runInBand --module={i}"}))
            result_text = f"[main {hash_value}] fix: update module {i} pipeline\nAll tests passed"
        else:
            result_text = f"wrote src/module_{i}.py successfully (12 lines), tests green"
        a = assistant(
            f"a{i}",
            f"Updated module {i} in src/module_{i}.py, verified token pipeline behavior, tests pass. ({marker}) "
            + ("Checked edge cases, documented the behaviour, and confirmed no regression in module tests. " * 3),
            calls,
            parent,
        )
        entries.append(a)
        parent = a["id"]
        call_id = f"call_a{i}_0"
        entries.append(tool_result(f"r{i}", call_id, "write", result_text, parent))
        parent = f"r{i}"
        if i % 6 == 0 and i <= 42:
            obs_content = (
                f"Module {i} updated in src/module_{i}.py for token pipeline; committed {i:07x} "
                f"with tests passing. {marker}"
            )
            observation = {
                "id": hash_id(obs_content),
                "content": obs_content,
                "timestamp": f"2026-01-01 {i // 6:02d}:00",
                "relevance": "high" if i % 12 == 0 else "medium",
                "sourceEntryIds": [f"u{i}", f"a{i}", f"r{i}"],
                "tokenCount": 30,
            }
            rec_id = f"obs{i}"
            entries.append({
                "type": "custom", "id": rec_id, "parentId": parent,
                "customType": OM_OBSERVATIONS_RECORDED,
                "data": {"observations": [observation], "coversUpToId": f"u{i}"},
            })
            parent = rec_id
    observations = [e["data"]["observations"][0] for e in entries if e.get("customType") == OM_OBSERVATIONS_RECORDED]
    reflection_content = (
        "Project uses src/module_N.py modules with stable public APIs; every change runs the "
        "test suite and commits a focused fix. Key decision: keep module interfaces backward compatible."
    )
    reflection = {
        "id": hash_id(reflection_content),
        "content": reflection_content,
        "supportingObservationIds": [item["id"] for item in observations[:3]],
        "tokenCount": 28,
    }
    refl_id = "refl1"
    entries.append({
        "type": "custom", "id": refl_id, "parentId": parent,
        "customType": OM_REFLECTIONS_RECORDED,
        "data": {"reflections": [reflection], "coversUpToId": "u42"},
    })
    entries.append({
        "type": "compaction", "id": "prior_comp", "parentId": refl_id,
        "summary": "prior fixture full-fold summary", "firstKeptEntryId": "u1",
        "tokensBefore": 5000,
        "details": {
            "type": "om.folded", "version": 1, "fullFold": True,
            "observations": [], "reflections": [reflection], "foldThroughEntryId": refl_id,
        },
    })
    return entries


def run_mode(entries, mode, iterations=5):
    samples = []
    result = None
    for _ in range(iterations):
        cfg = replace(
            Config(),
            compaction_mode=mode,
            debug_log=False,
            track_commands=["npm"],
        )
        runtime = FakeRuntime(cfg)
        ext = FakeExt()
        register_compaction_hook(ext, runtime)
        handler = ext.handlers[pig_sdk.EVENT_SESSION_BEFORE_COMPACT][0]
        ctx = FakeCtx(entries)
        event = {
            "preparation": {
                "tokensBefore": 12_000,
                "firstKeptEntryId": "u30",
                "previousSummary": None,
                "fileOps": {"readFiles": [], "modifiedFiles": ["src/module_48.py"], "createdFiles": []},
            },
            "branchEntries": entries,
            "customInstructions": None,
            "reason": "manual",
            "willRetry": False,
        }
        started = time.perf_counter()
        result = handler(ctx, event)
        samples.append((time.perf_counter() - started) * 1000.0)
    return result, statistics.median(samples)


def mode_metrics(entries, mode, result, latency_ms):
    compaction = (result or {}).get("compaction") or {}
    summary = compaction.get("summary", "")
    details = compaction.get("details") or {}
    sections = details.get("sections") or []
    return {
        "mode": mode,
        "ok": bool(summary.strip()),
        "summaryTokens": estimate_string_tokens(summary),
        "latencyMs": round(latency_ms, 3),
        "firstKeptEntryId": compaction.get("firstKeptEntryId"),
        "memoryRecords": len(details.get("observations") or []) + len(details.get("reflections") or []),
        "hasMemoryPart": "condensed memories" in summary,
        "hasVccPart": "[Files And Changes]" in summary,
        "hasSeparator": "\n\n---\n\n" in summary,
        "hasFiles": "src/module_" in summary,
        "hasCommits": "[Commits]" in summary or "fix: update module" in summary,
        "hasUserMessages": "[User Messages]" in summary or "Refactor module" in summary,
        "hasTrackedCommands": "[Tracked Commands]" in summary or "npm test" in summary,
        "sections": sections,
        "hookModelCalls": 0,
        "backgroundWorkers": "disabled" if mode == "vcc" else "observer/reflector/dropper",
    }


def recall_probes(entries):
    ctx = FakeCtx(entries)
    loaded = load_view(ctx, scope="all")
    rendered, messages = loaded["rendered"], loaded["messages"]
    ok = 0
    details = []
    for turn, probe in PROBES.items():
        found = search_entries_detailed(rendered, messages, probe)
        hits = found["hits"]
        top = hits[0] if hits else None
        summary = (top or {}).get("summary") or ""
        hit_ok = top is not None and probe in summary
        ok += 1 if hit_ok else 0
        details.append({"probe": probe, "hit": hit_ok, "index": (top or {}).get("index"), "total": len(hits)})
    return ok, details


def main():
    entries = build_fixture()
    print(json.dumps({"fixtureEntries": len(entries), "turns": TURNS}))
    rows = []
    for mode in ("memory", "vcc", "hybrid"):
        result, latency = run_mode(entries, mode)
        metrics = mode_metrics(entries, mode, result, latency)
        rows.append(metrics)
        print(json.dumps(metrics, sort_keys=True))
    ok, details = recall_probes(entries)
    print(json.dumps({"recallPrecision": f"{ok}/{len(PROBES)}", "probes": details}, sort_keys=True))


if __name__ == "__main__":
    main()
