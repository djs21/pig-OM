"""Kernel, text/entries and memory-ledger unit tests."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from tests.helpers import assistant, user

from om_kernel.entries import (
    serialize_conversation,
    serialize_source_addressed_branch_entries,
    render_recall_source_entry,
    to_llm_safe,
)
from om_kernel.settings import (
    Config,
    ModelTarget,
    load_config,
    resolve_compact_after_tokens,
    resolve_host_compaction_policy,
    resolve_compaction_max_retained_tokens,
    resolve_compaction_summary_max_tokens,
    resolve_observer_chunk_max_tokens,
    resolve_worker_memory_max_tokens,
)
from om_kernel.text import (
    clip,
    estimate_entry_tokens,
    estimate_string_tokens,
    format_recall_timestamp,
    format_timestamp,
    hash_id,
    timestamp_ms,
)
from om_slices.memory import prompts
from om_slices.memory.coverage import (
    observation_pool_metrics,
    reflection_coverage_map,
    select_drop_candidates,
)
from om_slices.memory.ledger import (
    build_compaction_projection,
    diff_projection,
    fold_ledger,
    full_projection,
    visible_projection,
)
from om_slices.memory.progress import (
    compaction_range_start_index,
    latest_coverage_index,
    observed_tokens_since_last_compaction,
    observed_tokens_since_reflection_coverage,
    raw_tokens_since_last_compaction,
    raw_tokens_since_observation_coverage,
    unobserved_source_span_before,
)
from om_slices.memory.recall_sources import recall_memory_sources
from om_slices.memory.render import render_summary_with_budget
from om_slices.memory.records import (
    OM_FOLDED,
    OM_OBSERVATIONS_DROPPED,
    OM_OBSERVATIONS_RECORDED,
    OM_REFLECTIONS_RECORDED,
    build_memory_details,
    is_memory_id,
)


def make_obs(content, ts="2026-01-01 10:00", relevance="high", sources=("m1",), tokens=12):
    return {
        "id": hash_id(content),
        "content": content,
        "timestamp": ts,
        "relevance": relevance,
        "sourceEntryIds": list(sources),
        "tokenCount": tokens,
    }


def make_reflection(content, support, tokens=8):
    return {
        "id": hash_id(content),
        "content": content,
        "supportingObservationIds": list(support),
        "tokenCount": tokens,
    }


class SettingsTests(unittest.TestCase):
    def test_defaults(self):
        cfg = Config()
        self.assertEqual(cfg.compaction_mode, "hybrid")
        self.assertEqual(cfg.observe_after_tokens, 10_000)
        self.assertEqual(cfg.reflect_after_tokens, 20_000)
        self.assertEqual(cfg.compact_after_tokens, 81_000)
        self.assertEqual(cfg.compact_after_tokens_mode, "calibrated")
        self.assertEqual(cfg.observations_pool_target_tokens, 10_000)
        self.assertEqual(cfg.vcc_budget_ratio, 0.4)
        self.assertEqual(cfg.vcc_keep_user_turns, 1)
        self.assertTrue(cfg.smart_keep_tail)
        self.assertTrue(cfg.summarize_branches)
        self.assertTrue(cfg.pi_auto_compaction_enabled)

    def test_global_project_overlay_and_env(self):
        old_agent = os.environ.get("PIG_CODING_AGENT_DIR")
        old_passive = os.environ.get("PIG_OBSERVATIONAL_MEMORY_PASSIVE")
        with tempfile.TemporaryDirectory() as tmp:
            agent_dir = Path(tmp) / "agent"
            agent_dir.mkdir()
            project = Path(tmp) / "project"
            (project / ".pig").mkdir(parents=True)
            (agent_dir / "settings.json").write_text(json.dumps({
                "compaction": {"enabled": False},
                "observational-memory": {
                    "compactionMode": "vcc",
                    "observeAfterTokens": 123,
                    "reflectAfterTokens": "bad",
                    "observationsPoolMaxTokens": 800,
                    "observationsPoolTargetTokens": 400,
                    "workerModels": {"observer": "miayam/reviewer", "reflector": {"provider": "p", "id": "m", "thinking": "high"}},
                    "model": "miayam/main",
                    "vccBudgetRatio": 0.5,
                    "trackCommands": ["git ", "npm "],
                    "skipCustomTypes": ["ext", "ext"],
                    "passive": False,
                },
            }))
            (project / ".pig" / "settings.json").write_text(json.dumps({
                "observational-memory": {
                    "compactionMode": "memory",
                    "compactAfterTokens": 500,
                    "compactAfterTokensMode": "ratio",
                    "compactAfterTokensRatio": 0.5,
                    "consolidateWhenIdle": True,
                    "debugLog": True,
                    "compactionCatchUpMaxChunks": 0,
                },
            }))
            os.environ["PIG_CODING_AGENT_DIR"] = str(agent_dir)
            os.environ.pop("PIG_OBSERVATIONAL_MEMORY_PASSIVE", None)
            cfg = load_config(str(project))
            self.assertEqual(cfg.compaction_mode, "memory")
            self.assertEqual(cfg.observe_after_tokens, 123)
            self.assertEqual(cfg.reflect_after_tokens, 20_000)
            self.assertEqual(cfg.observations_pool_max_tokens, 800)
            self.assertEqual(cfg.observations_pool_target_tokens, 400)
            self.assertEqual(cfg.worker_models["observer"], ModelTarget("miayam", "reviewer"))
            self.assertEqual(cfg.worker_models["reflector"], ModelTarget("p", "m", "high"))
            self.assertEqual(cfg.model, ModelTarget("miayam", "main"))
            self.assertEqual(cfg.vcc_budget_ratio, 0.5)
            self.assertEqual(cfg.track_commands, ["git", "npm"])
            self.assertEqual(cfg.skip_custom_types, ["ext"])
            self.assertFalse(cfg.pi_auto_compaction_enabled)
            self.assertEqual(cfg.compact_after_tokens, 500)
            self.assertEqual(cfg.compact_after_tokens_mode, "ratio")
            self.assertEqual(cfg.compact_after_tokens_ratio, 0.5)
            self.assertTrue(cfg.consolidate_when_idle)
            self.assertTrue(cfg.debug_log)
            self.assertEqual(cfg.compaction_catch_up_max_chunks, 0)
            os.environ["PIG_OBSERVATIONAL_MEMORY_PASSIVE"] = "1"
            self.assertTrue(load_config(str(project)).passive)
            os.environ["PIG_OBSERVATIONAL_MEMORY_PASSIVE"] = "off"
            self.assertFalse(load_config(str(project)).passive)
        if old_agent is None:
            os.environ.pop("PIG_CODING_AGENT_DIR", None)
        else:
            os.environ["PIG_CODING_AGENT_DIR"] = old_agent
        if old_passive is None:
            os.environ.pop("PIG_OBSERVATIONAL_MEMORY_PASSIVE", None)
        else:
            os.environ["PIG_OBSERVATIONAL_MEMORY_PASSIVE"] = old_passive

    def test_host_compaction_policy_model_override(self):
        old_agent = os.environ.get("PIG_CODING_AGENT_DIR")
        with tempfile.TemporaryDirectory() as tmp:
            agent_dir = Path(tmp) / "agent"
            agent_dir.mkdir()
            project = Path(tmp) / "project"
            (project / ".pig").mkdir(parents=True)
            (agent_dir / "settings.json").write_text(json.dumps({
                "compaction": {
                    "enabled": True,
                    "reserveTokens": 16384,
                    "modelOverrides": {"miayam/main": {"reserveTokens": 81920}},
                },
            }))
            os.environ["PIG_CODING_AGENT_DIR"] = str(agent_dir)
            policy = resolve_host_compaction_policy(str(project), provider="miayam", model="main", context_window=256000)
            self.assertTrue(policy["enabled"])
            self.assertTrue(policy["overridden"])
            self.assertEqual(policy["reserveTokens"], 81920)
            self.assertEqual(policy["threshold"], 174080)
            self.assertAlmostEqual(policy["percent"], 68.0, places=6)
            default = resolve_host_compaction_policy(str(project), provider="miayam", model="reviewer", context_window=256000)
            self.assertFalse(default["overridden"])
            self.assertEqual(default["reserveTokens"], 16384)
            self.assertEqual(default["threshold"], 239616)
            (project / ".pig" / "settings.json").write_text(json.dumps({
                "compaction": {"enabled": False},
            }))
            disabled = resolve_host_compaction_policy(str(project), provider="miayam", model="main", context_window=256000)
            self.assertFalse(disabled["enabled"])
        if old_agent is None:
            os.environ.pop("PIG_CODING_AGENT_DIR", None)
        else:
            os.environ["PIG_CODING_AGENT_DIR"] = old_agent

    def test_threshold_resolvers(self):
        cfg = Config()
        self.assertEqual(resolve_compact_after_tokens(cfg, 200_000), 81_000)
        ratio_cfg = replace(cfg, compact_after_tokens_mode="ratio", compact_after_tokens_ratio=0.5)
        self.assertEqual(resolve_compact_after_tokens(ratio_cfg, 1000), 500)
        self.assertEqual(resolve_compact_after_tokens(ratio_cfg, None), 81_000)
        self.assertEqual(resolve_compaction_max_retained_tokens(cfg, 100_000), 50_000)
        self.assertEqual(resolve_compaction_max_retained_tokens(cfg, None), 60_000)
        self.assertEqual(resolve_compaction_summary_max_tokens(cfg, 100_000), 12_500)
        self.assertEqual(resolve_compaction_summary_max_tokens(cfg, None), 8_000)
        self.assertEqual(resolve_worker_memory_max_tokens(cfg, 100_000), 25_000)
        self.assertEqual(resolve_worker_memory_max_tokens(cfg, None), 16_000)
        self.assertEqual(resolve_observer_chunk_max_tokens(cfg, 100_000), 20_000)
        self.assertEqual(resolve_observer_chunk_max_tokens(cfg, None), 60_000)
        self.assertEqual(resolve_observer_chunk_max_tokens(cfg, 1000), 256)
        fixed = replace(cfg, compaction_max_retained_tokens=1234, compaction_summary_max_tokens=432, observer_chunk_max_tokens=999)
        self.assertEqual(resolve_compaction_max_retained_tokens(fixed, 100_000), 1234)
        self.assertEqual(resolve_compaction_summary_max_tokens(fixed, 100_000), 432)
        self.assertEqual(resolve_observer_chunk_max_tokens(fixed, 100_000), 999)


class TextEntriesTests(unittest.TestCase):
    def test_hash_and_tokens_and_timestamps(self):
        self.assertEqual(hash_id("abc"), hash_id("abc"))
        self.assertEqual(len(hash_id("abc")), 12)
        self.assertNotEqual(hash_id("abc"), hash_id("abd"))
        self.assertEqual(estimate_string_tokens("a" * 40), 10)
        self.assertEqual(clip("hello world", 5), "hello")
        self.assertEqual(clip("hello world", 4), "hell")
        self.assertEqual(timestamp_ms(1700000000000), 1700000000000)
        self.assertEqual(timestamp_ms(1700000000), 1700000000000)
        self.assertEqual(timestamp_ms(1700000000000) / 1000, 1700000000)
        self.assertTrue(format_timestamp(1700000000000).count(":") == 1)
        self.assertEqual(format_recall_timestamp(1700000000000), format_timestamp(1700000000000))
        self.assertEqual(timestamp_ms("2026-01-01T00:00:00Z"), 1767225600000)
        self.assertEqual(estimate_entry_tokens(user("m1", "word " * 100)), 125)

    def test_serialization_and_source_addressed_truncation(self):
        entries = [
            user("m1", "hello first turn"),
            assistant("m2", "replying now"),
            {"type": "custom_message", "id": "cm", "parentId": "m2", "customType": "note",
             "content": [{"type": "text", "text": "custom extension note"}], "display": False},
        ]
        text = serialize_conversation([e["message"] for e in entries[:2] if e.get("message")])
        self.assertIn("hello first turn", text)
        self.assertIn("replying now", text)
        self.assertIn("custom extension note", render_recall_source_entry(entries[2]))
        addressed = serialize_source_addressed_branch_entries(entries)
        self.assertEqual(addressed["sourceEntryIds"], ["m1", "m2", "cm"])
        self.assertIn("[Source entry id: m1]", addressed["text"])
        clipped = serialize_source_addressed_branch_entries([user("m1", "word " * 400)], max_tokens=100)
        self.assertTrue(clipped["truncatedSourceEntryIds"] or clipped["estimatedTokens"] > 20)
        safe = to_llm_safe({"role": "toolResult", "toolCallId": "c", "toolName": "x",
                            "content": [{"type": "text", "text": "ok"}]})
        self.assertIsInstance(safe, list)
        self.assertEqual(to_llm_safe({"role": "user", "content": "hello"})[0]["content"], "hello")


class MemoryLedgerTests(unittest.TestCase):
    def setUp(self):
        self.o1 = make_obs("first observation alpha")
        self.o2 = make_obs("second observation beta", "2026-01-01 11:00", "low", ("m2",))
        self.o3 = make_obs("third observation gamma", "2026-01-01 12:00", "medium", ("m3",))
        self.r1 = make_reflection("reflection about alpha", [self.o1["id"]])
        self.entries = [
            user("m1", "hello world"),
            assistant("m2", "hi there"),
            {"type": "custom", "id": "rec1", "parentId": "m2", "customType": OM_OBSERVATIONS_RECORDED,
             "data": {"observations": [self.o1, self.o2], "coversUpToId": "m2"}},
            {"type": "custom", "id": "refl1", "parentId": "rec1", "customType": OM_REFLECTIONS_RECORDED,
             "data": {"reflections": [self.r1], "coversUpToId": "m2"}},
            {"type": "custom", "id": "drop1", "parentId": "refl1", "customType": OM_OBSERVATIONS_DROPPED,
             "data": {"observationIds": [self.o2["id"]], "coversUpToId": "m2", "rationale": "low value"}},
            user("m3", "after drop question"),
            {"type": "custom", "id": "rec2", "parentId": "m3", "customType": OM_OBSERVATIONS_RECORDED,
             "data": {"observations": [self.o3], "coversUpToId": "m3"}},
            assistant("m4", "final answer"),
            {"type": "compaction", "id": "compact1", "firstKeptEntryId": "m3", "summary": "old summary",
             "details": build_memory_details(full_fold=False, observations=[self.o1], reflections=[self.r1], fold_through_entry_id="m3", mode="memory")},
        ]

    def test_records_validation_and_ids(self):
        details = build_memory_details(full_fold=True, observations=[self.o1], reflections=[self.r1], fold_through_entry_id="m3", mode="hybrid", vcc_summary="vcc")
        self.assertEqual(details["type"], OM_FOLDED)
        self.assertEqual(details["version"], 1)
        self.assertTrue(details["fullFold"])
        self.assertTrue(is_memory_id(self.o1["id"]))
        self.assertFalse(is_memory_id("short"))
        self.assertFalse(is_memory_id(self.o1["id"].upper()))
        self.assertTrue(prompts.OBSERVER_SYSTEM and prompts.REFLECTOR_SYSTEM and prompts.DROPPER_SYSTEM)

    def test_fold_and_projections(self):
        folded = fold_ledger(self.entries)
        self.assertEqual(len(folded.observations), 3)
        self.assertEqual(folded.dropped_observation_ids, {self.o2["id"]})
        self.assertEqual({o["id"] for o in folded.active_observations}, {self.o1["id"], self.o3["id"]})
        self.assertEqual(len(folded.reflections), 1)
        full = full_projection(self.entries)
        self.assertEqual({o["id"] for o in full["observations"]}, {self.o1["id"], self.o3["id"]})
        visible = visible_projection(self.entries)
        self.assertEqual([o["id"] for o in visible["observations"]], [self.o1["id"]])
        self.assertEqual([r["id"] for r in visible["reflections"]], [self.r1["id"]])
        drift = diff_projection(visible, full)
        self.assertEqual([o["id"] for o in drift["observationsOnlyInFull"]], [self.o3["id"]])
        self.assertEqual(drift["reflectionsOnlyInFull"], [])
        projection = build_compaction_projection(self.entries, "m3", observations_pool_max_tokens=20_000)
        self.assertFalse(projection["fullFold"])
        self.assertEqual({o["id"] for o in projection["observations"]}, {self.o1["id"], self.o2["id"], self.o3["id"]})
        self.assertEqual(projection["details"]["foldThroughEntryId"], "m3")
        # full fold when observation pool exceeds max tokens
        full_fold = build_compaction_projection(self.entries, "m3", observations_pool_max_tokens=1)
        self.assertTrue(full_fold["fullFold"])

    def test_coverage_watermarks_and_progress(self):
        self.assertEqual(latest_coverage_index(self.entries, OM_OBSERVATIONS_RECORDED), 5)
        self.assertGreater(raw_tokens_since_observation_coverage(self.entries), 0)
        self.assertGreater(observed_tokens_since_reflection_coverage(self.entries), 0)
        self.assertGreater(raw_tokens_since_last_compaction(self.entries), 0)
        self.assertGreater(observed_tokens_since_last_compaction(self.entries), 0)
        self.assertEqual(compaction_range_start_index(self.entries), 5)
        span = unobserved_source_span_before(self.entries, 5)
        self.assertIsNone(span)
        span2 = unobserved_source_span_before(self.entries[:6], 6)
        self.assertIsNotNone(span2)

    def test_render_budget_and_pool_and_recall_sources(self):
        rendered = render_summary_with_budget([self.r1], [self.o1, self.o2, self.o3], max_tokens=100_000)
        self.assertIn("## Reflections", rendered["text"])
        self.assertIn("## Observations", rendered["text"])
        self.assertEqual(rendered["omittedObservations"], 0)
        tight = render_summary_with_budget([self.r1], [self.o1, self.o2, self.o3], max_tokens=85)
        self.assertLessEqual(len(tight["observations"]), 3)
        self.assertGreaterEqual(tight["omittedObservations"], 0)
        pool = observation_pool_metrics([self.o1, self.o2], target_tokens=10)
        self.assertTrue(pool["overTarget"])
        self.assertGreater(pool["maxDropsAllowed"], 0)
        coverage = reflection_coverage_map([self.o1, self.o2], [self.r1])
        self.assertEqual(coverage[self.o1["id"]], "partial")
        self.assertEqual(coverage[self.o2["id"]], "none")
        candidates = select_drop_candidates([self.o2["id"], self.o1["id"]], [self.o1, self.o2], 1, [self.r1])
        self.assertEqual(candidates, [self.o1["id"]])  # partial coverage drops before uncovered
        found = recall_memory_sources(self.entries, self.o1["id"])
        self.assertEqual(found["status"], "found")
        self.assertEqual(found["kind"], "observation")
        self.assertTrue(found["sourceEntries"])
        reflected = recall_memory_sources(self.entries, self.r1["id"])
        self.assertEqual(reflected["status"], "found")
        self.assertEqual(reflected["kind"], "reflection")
        self.assertTrue(reflected["sourceEntries"])
        missing = recall_memory_sources(self.entries, "0123456789ab")
        self.assertEqual(missing["status"], "not_found")


if __name__ == "__main__":
    unittest.main()
