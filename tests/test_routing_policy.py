"""Per-role model routing, fallback identity guard, passive mode and debug log."""
from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path

from tests.helpers import FakeCtx, FakeExt, FakeRuntime, user

from om_kernel.runtime import Runtime, debug_log
from om_kernel.settings import Config, ModelTarget, load_config
from om_slices.memory.model_resolver import ModelResolver
from om_slices.memory.triggers import maybe_launch_consolidation

DEBUG_LOG = Path("/tmp/observational-memory-debug.log")


class FakeRegistry:
    def __init__(self, models):
        self.models = models

    def find(self, provider, model_id):
        return self.models.get(f"{provider}/{model_id}")


class ModelRoutingTests(unittest.TestCase):
    def _ctx(self):
        ctx = FakeCtx([user("u1", "hello " * 10)])
        ctx.model_registry = FakeRegistry({
            "miayam/main": {"provider": "miayam", "id": "main", "contextWindow": 256000, "reasoning": True},
            "miayam/reviewer": {"provider": "miayam", "id": "reviewer", "contextWindow": 128000, "reasoning": True},
            "miayam/third": {"provider": "miayam", "id": "third", "contextWindow": 64000, "reasoning": False},
        })
        return ctx

    def test_per_role_resolution_is_not_cross_cached(self):
        cfg = replace(
            Config(),
            model=ModelTarget("miayam", "main", "low"),
            worker_models={
                "observer": ModelTarget("miayam", "reviewer", "high"),
                "reflector": ModelTarget("miayam", "third"),
                "dropper": ModelTarget("miayam", "main"),
            },
        )
        runtime = FakeRuntime(cfg)
        ctx = self._ctx()
        resolver = ModelResolver(ctx, runtime)
        observer = resolver.resolve("observer")
        self.assertEqual(observer.label, "miayam/reviewer")
        self.assertEqual(runtime.worker_thinking(observer, "observer"), "high")
        reflector = resolver.resolve("reflector")
        self.assertEqual(reflector.label, "miayam/third")
        self.assertEqual(runtime.worker_thinking(reflector, "reflector"), "low")
        dropper = resolver.resolve("dropper")
        self.assertEqual(dropper.label, "miayam/main")
        self.assertEqual(resolver.resolve("observer").label, "miayam/reviewer")
        # Unconfigured role falls back to the configured default model.
        self.assertEqual(resolver.resolve("summarizer").label, "miayam/main")

    def test_missing_primary_falls_back_to_session_model(self):
        cfg = replace(Config(), worker_models={"observer": ModelTarget("miayam", "ghost")})
        runtime = FakeRuntime(cfg)
        ctx = self._ctx()
        resolver = ModelResolver(ctx, runtime)
        resolved = resolver.resolve("observer")
        self.assertEqual(resolved.label, "miayam/main")
        self.assertTrue(any("ghost" in text and "using session model" in text for _, text in ctx.notifications))

    def test_fallback_identity_guard_and_resolution(self):
        cfg = replace(
            Config(),
            model=ModelTarget("miayam", "main"),
            worker_models={"observer": ModelTarget("miayam", "reviewer")},
            fallback_model=ModelTarget("miayam", "main"),
        )
        runtime = FakeRuntime(cfg)
        ctx = self._ctx()
        same_default, default_reason = runtime.resolve_fallback_model(ctx)
        self.assertIsNone(same_default)
        self.assertIn("identical to the effective primary", default_reason)
        same_role, role_reason = runtime.resolve_fallback_model(ctx, "reflector")
        self.assertIsNone(same_role)
        self.assertIn("identical to the effective primary", role_reason)
        # For a role whose primary is reviewer, fallback main is distinct and usable.
        ok, reason = runtime.resolve_fallback_model(ctx, "observer")
        self.assertEqual(reason, "")
        self.assertEqual(ok.label, "miayam/main")
        runtime.config = replace(cfg, fallback_model=ModelTarget("miayam", "ghost"))
        missing, missing_reason = runtime.resolve_fallback_model(ctx)
        self.assertIsNone(missing)
        self.assertIn("not found", missing_reason)

    def test_passive_env_suppresses_consolidation(self):
        import tempfile
        old = os.environ.get("PIG_OBSERVATIONAL_MEMORY_PASSIVE")
        old_agent = os.environ.get("PIG_CODING_AGENT_DIR")
        try:
            with tempfile.TemporaryDirectory() as home:
                agent = Path(home) / "agent"
                agent.mkdir(parents=True)
                project = Path(home) / "proj"
                (project / ".pig").mkdir(parents=True)
                os.environ["PIG_CODING_AGENT_DIR"] = str(home)
                os.environ["PIG_OBSERVATIONAL_MEMORY_PASSIVE"] = "1"
                self.assertTrue(load_config(str(project)).passive)
                runtime = Runtime(FakeExt())
                ctx = FakeCtx([user("u1", "hello " * 100)])
                self.assertIsNone(maybe_launch_consolidation(ctx, runtime))
                os.environ["PIG_OBSERVATIONAL_MEMORY_PASSIVE"] = "0"
                self.assertFalse(load_config(str(project)).passive)
        finally:
            if old is None:
                os.environ.pop("PIG_OBSERVATIONAL_MEMORY_PASSIVE", None)
            else:
                os.environ["PIG_OBSERVATIONAL_MEMORY_PASSIVE"] = old
            if old_agent is None:
                os.environ.pop("PIG_CODING_AGENT_DIR", None)
            else:
                os.environ["PIG_CODING_AGENT_DIR"] = old_agent

    def test_debug_log_jsonl_format(self):
        backup = DEBUG_LOG.read_bytes() if DEBUG_LOG.exists() else None
        try:
            if DEBUG_LOG.exists():
                DEBUG_LOG.unlink()
            debug_log(Config(debug_log=True), "routing.test", {"role": "observer", "ok": True})
            debug_log(Config(debug_log=False), "routing.disabled", {})
            lines = DEBUG_LOG.read_text().splitlines()
            self.assertEqual(len(lines), 1)
            record = json.loads(lines[0])
            self.assertEqual(record["event"], "routing.test")
            self.assertEqual(record["role"], "observer")
            self.assertIn("time", record)
        finally:
            if backup is None:
                if DEBUG_LOG.exists():
                    DEBUG_LOG.unlink()
            else:
                DEBUG_LOG.write_bytes(backup)


if __name__ == "__main__":
    unittest.main()
