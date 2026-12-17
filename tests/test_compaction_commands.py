"""Compaction hooks/trigger, commands, and composition-root wiring tests."""
from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout
from dataclasses import replace

from tests.helpers import FakeCtx, FakeExt, FakeRuntime, assistant, user

import pig_sdk
from om_kernel.settings import Config, ModelTarget
from om_kernel.text import hash_id
from om_slices.commands import register as register_commands
from om_slices.commands.view import first_arg
from om_slices.compaction.hook import register as register_compaction_hook
from om_slices.compaction.trigger import maybe_trigger_compaction, should_trigger
from om_slices.memory.records import OM_OBSERVATIONS_RECORDED, OM_REFLECTIONS_RECORDED
from om_slices.memory.triggers import maybe_launch_consolidation


def obs(content, ts="2026-01-01 10:00", relevance="high", sources=("m1",), tokens=12):
    return {
        "id": hash_id(content), "content": content, "timestamp": ts,
        "relevance": relevance, "sourceEntryIds": list(sources), "tokenCount": tokens,
    }


def refl(content, support, tokens=8):
    return {
        "id": hash_id(content), "content": content,
        "supportingObservationIds": list(support), "tokenCount": tokens,
    }


def live_branch(prefix="m"):
    entries = []
    parent = None
    for index in range(1, 5):
        u = user(f"{prefix}u{index}", f"turn {index} about auth.py and tokens " * 3, parent)
        entries.append(u)
        parent = f"{prefix}u{index}"
        a = assistant(f"{prefix}a{index}", f"answer {index} editing auth.py", [("Write", {
            "path": "src/auth.py", "content": f"line {index}\n" * 5,
        })], parent)
        entries.append(a)
        parent = f"{prefix}a{index}"
    return entries


class CompactionHookTests(unittest.TestCase):
    def _event(self, entries, first_kept_id, *, custom=None):
        return {
            "preparation": {
                "tokensBefore": 10_000,
                "firstKeptEntryId": first_kept_id,
                "previousSummary": None,
                "fileOps": {"readFiles": [], "modifiedFiles": ["src/auth.py"], "createdFiles": []},
            },
            "branchEntries": entries,
            "customInstructions": custom,
            "reason": "manual",
            "willRetry": False,
        }

    def test_vcc_mode_compaction_cancel_and_delegate(self):
        entries = live_branch("v")
        cfg = replace(Config(), compaction_mode="vcc", debug_log=False)
        runtime = FakeRuntime(cfg)
        ext = FakeExt()
        register_compaction_hook(ext, runtime)
        handler = ext.handlers[pig_sdk.EVENT_SESSION_BEFORE_COMPACT][0]
        ctx = FakeCtx(entries)
        result = handler(ctx, self._event(entries, "vu4", custom=None))
        self.assertIsNotNone(result)
        compaction = result["compaction"]
        self.assertTrue(compaction["summary"])
        self.assertEqual(compaction["details"]["compactor"], "observational-memory")
        self.assertEqual(compaction["details"]["mode"], "vcc")
        self.assertIn("omVccSummary", compaction["details"])
        self.assertEqual(runtime.last_compaction_stats["mode"], "vcc")
        self.assertIsInstance(runtime.last_compaction_stats["summaryTokens"], int)
        self.assertEqual(compaction["firstKeptEntryId"], "vu2")
        # too few live messages cancels
        tiny = [user("only", "hello"), assistant("a", "hi")]
        cancel = handler(FakeCtx(tiny), self._event(tiny, "a"))
        self.assertEqual(cancel, {"cancel": True})
        # provider skip delegates (None)
        skipped_cfg = replace(cfg, skip_for_providers=["miayam"])
        runtime.config = skipped_cfg
        delegated = handler(FakeCtx(entries), self._event(entries, "vu4"))
        self.assertIsNone(delegated)

    def test_memory_and_hybrid_flows(self):
        o1 = obs("auth observation alpha", sources=("mu1",))
        r1 = refl("auth reflection beta", [o1["id"]])
        m_base = [
            user("mu1", "auth token question " * 5),
            assistant("ma1", "auth answer " * 5),
            {"type": "custom", "id": "rec1", "parentId": "ma1", "customType": OM_OBSERVATIONS_RECORDED,
             "data": {"observations": [o1], "coversUpToId": "ma1"}},
            {"type": "custom", "id": "refl1", "parentId": "rec1", "customType": OM_REFLECTIONS_RECORDED,
             "data": {"reflections": [r1], "coversUpToId": "ma1"}},
        ]
        m_entries = m_base + [
            {"type": "compaction", "id": "comp0", "parentId": "refl1", "summary": "prior",
             "firstKeptEntryId": "rec1", "tokensBefore": 5000,
             "details": {"type": "om.folded", "version": 1, "fullFold": True,
                         "observations": [o1], "reflections": [r1], "foldThroughEntryId": "rec1"}},
        ]
        # memory mode
        runtime = FakeRuntime(replace(Config(), compaction_mode="memory", debug_log=False))
        ext = FakeExt()
        register_compaction_hook(ext, runtime)
        handler = ext.handlers[pig_sdk.EVENT_SESSION_BEFORE_COMPACT][0]
        ctx = FakeCtx(m_entries)
        result = handler(ctx, self._event(m_entries, "ma1"))
        self.assertIsNotNone(result, result)
        self.assertEqual(result["compaction"]["details"]["mode"], "memory")
        self.assertIn("auth observation alpha", result["compaction"]["summary"])
        self.assertIn("auth reflection beta", result["compaction"]["summary"])
        self.assertTrue(result["compaction"]["summary"].startswith("These are condensed memories"))

        # hybrid mode combines memory and VCC transcript with separator
        hybrid_entries = m_base + live_branch("h")
        runtime.config = replace(Config(), compaction_mode="hybrid", debug_log=False)
        ctx2 = FakeCtx(hybrid_entries)
        # firstKeptEntryId must be a cut point after some live entries
        result2 = handler(ctx2, self._event(hybrid_entries, "hu4"))
        self.assertIsNotNone(result2, result2)
        details2 = result2["compaction"]["details"]
        self.assertEqual(details2["mode"], "hybrid")
        self.assertIn("omVccSummary", details2)
        summary2 = result2["compaction"]["summary"]
        self.assertIn("\n\n---\n\n", summary2)
        self.assertIn("summaryTokens", details2)

        # hybrid falls back to memory when VCC delegates
        runtime.config = replace(Config(), compaction_mode="hybrid", debug_log=False, skip_for_providers=["miayam"])
        ctx3 = FakeCtx(m_base)
        result3 = handler(ctx3, self._event(m_entries, "ma1"))
        self.assertIsNone(result3)

    def test_duplicate_guard_and_exception_delegate(self):
        runtime = FakeRuntime(replace(Config(), compaction_mode="vcc", debug_log=False))
        ext = FakeExt()
        register_compaction_hook(ext, runtime)
        handler = ext.handlers[pig_sdk.EVENT_SESSION_BEFORE_COMPACT][0]
        runtime.compact_hook_in_flight = True
        ctx = FakeCtx(live_branch())
        self.assertEqual(handler(ctx, {}), {"cancel": True})
        runtime.compact_hook_in_flight = False
        boom = FakeRuntime(replace(Config(), compaction_mode="vcc"))

        def broken(_cwd):
            raise RuntimeError("config broken")
        boom.ensure_config = broken
        ext2 = FakeExt()
        register_compaction_hook(ext2, boom)
        handler2 = ext2.handlers[pig_sdk.EVENT_SESSION_BEFORE_COMPACT][0]
        ctx2 = FakeCtx([])
        self.assertIsNone(handler2(ctx2, {}))
        self.assertTrue(any("compaction hook failed" in message for _, message in ctx2.notifications))


class TriggerTests(unittest.TestCase):
    def test_should_trigger_and_exactly_once(self):
        base = replace(Config(), compact_after_tokens=50, compact_after_tokens_mode="calibrated",
                       pi_auto_compaction_enabled=False, debug_log=False)
        runtime = FakeRuntime(base)
        entries = [user("u1", "word " * 400), user("u2", "word " * 400)]
        ctx = FakeCtx(entries)
        decision = should_trigger(runtime, entries)
        self.assertTrue(decision["trigger"])
        self.assertGreaterEqual(decision["progress"], decision["threshold"])
        self.assertEqual(should_trigger(runtime, entries, is_idle=False)["reason"], "not_idle")
        self.assertEqual(
            should_trigger(runtime, entries, context_window=100, context_usage={"tokens": 100, "contextWindow": 100})["reason"],
            "context_full",
        )
        runtime.compact_in_flight = True
        self.assertEqual(should_trigger(runtime, entries)["reason"], "compact_in_flight")
        runtime.compact_in_flight = False
        runtime.config = replace(base, passive=True)
        self.assertFalse(should_trigger(runtime, entries)["trigger"])
        runtime.config = base
        self.assertTrue(maybe_trigger_compaction(runtime, ctx))
        self.assertTrue(runtime.compact_in_flight)
        self.assertEqual(len(ctx.compact_calls), 1)
        self.assertFalse(maybe_trigger_compaction(runtime, ctx))
        self.assertEqual(len(ctx.compact_calls), 1)
        ctx.compact_calls[0]["on_complete"]({"summary": "done"})
        self.assertFalse(runtime.compact_in_flight)
        self.assertTrue(any("compaction complete" in message for _, message in ctx.notifications))
        self.assertTrue(maybe_trigger_compaction(runtime, ctx))
        ctx.compact_calls[1]["on_error"](Exception("Compaction cancelled"))
        self.assertFalse(runtime.compact_in_flight)
        runtime.config = replace(base, compaction_mode="vcc")
        self.assertIsNone(maybe_launch_consolidation(ctx, runtime))


class CommandsAndRootTests(unittest.TestCase):
    def test_commands_status_view(self):
        o1 = obs("first observation alpha")
        o2 = obs("second observation beta", "2026-01-01 11:00", "low")
        r1 = refl("reflection about alpha", [o1["id"]])
        entries = [
            user("m1", "hello world"),
            assistant("m2", "hi there"),
            {"type": "custom", "id": "rec1", "parentId": "m2", "customType": OM_OBSERVATIONS_RECORDED,
             "data": {"observations": [o1, o2], "coversUpToId": "m2"}},
            {"type": "custom", "id": "refl1", "parentId": "rec1", "customType": OM_REFLECTIONS_RECORDED,
             "data": {"reflections": [r1], "coversUpToId": "m2"}},
        ]
        runtime = FakeRuntime(replace(
            Config(), compaction_mode="hybrid", observe_after_tokens=10, reflect_after_tokens=20,
            compact_after_tokens=50, compact_after_tokens_mode="calibrated",
            model=ModelTarget("miayam", "main", "low"),
        ))
        ext = FakeExt()
        register_commands(ext, runtime)
        self.assertEqual(set(ext.commands), {"om:status", "om:view"})
        ctx = FakeCtx(entries)
        ext.commands["om:status"][1](ctx, "")
        status_text = ctx.notifications[-1][1]
        self.assertIn("Compaction mode: hybrid", status_text)
        self.assertIn("Observations: 2 recorded", status_text)
        self.assertIn("── Activity ──", status_text)
        self.assertIn("── Models ──", status_text)
        ctxv = FakeCtx(entries)
        ext.commands["om:view"][1](ctxv, "")
        self.assertTrue(ctxv.copied)
        self.assertIn("Copied /om:view output to clipboard.", ctxv.notifications[-1][1])
        ctxu = FakeCtx(entries)
        ext.commands["om:view"][1](ctxu, "bogus")
        self.assertEqual(ctxu.notifications[-1][1], "Usage: /om:view [full]")
        headless = FakeCtx(entries, ui=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            ext.commands["om:view"][1](headless, "full")
        self.assertIn("second observation beta", buf.getvalue())
        self.assertEqual(first_arg(" full extra "), "full")

    def test_composition_root(self):
        import observational_memory
        ext = observational_memory.new_extension()
        self.assertEqual(getattr(ext, "name", getattr(ext, "_name", "")), "observational-memory")
        events = {entry["event"] for entry in ext._handlers}
        for needed in (
            pig_sdk.EVENT_SESSION_BEFORE_COMPACT,
            pig_sdk.EVENT_SESSION_BEFORE_TREE,
            pig_sdk.EVENT_AGENT_START,
            pig_sdk.EVENT_TURN_END,
            pig_sdk.EVENT_AGENT_SETTLED,
            pig_sdk.EVENT_SESSION_COMPACT,
            pig_sdk.EVENT_SESSION_COMPACT_FAILED,
            pig_sdk.EVENT_SESSION_SHUTDOWN,
        ):
            self.assertIn(needed, events)
        self.assertEqual(set(ext._tool_handlers), {"recall"})
        self.assertEqual(set(ext._command_handlers), {"om:status", "om:view"})


if __name__ == "__main__":
    unittest.main()
