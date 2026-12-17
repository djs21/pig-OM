"""VCC rendering/cut/compile and recall index/search/tool unit tests."""
from __future__ import annotations

import unittest
from dataclasses import replace

from tests.helpers import FakeCtx, FakeRuntime, assistant, tool_result, user

from om_kernel.settings import Config
from om_kernel.text import hash_id
from om_slices.recall.drill import expand_entry_file, parse_drill_down
from om_slices.recall.index import build_global_index_by_id, load_messages_from_entries, load_view
from om_slices.recall.memory import lookup_memory_id
from om_slices.recall.request import normalize_tool_params, parse_tool_request
from om_slices.recall.search import get_touched_files, search_entries_detailed
from om_slices.recall.tool import execute_recall
from om_slices.vcc.brief import compile_brief, truncate_tokens, truncate_tokens_head_tail
from om_slices.vcc.commands import extract_tracked_commands, format_tracked_commands
from om_slices.vcc.commits import extract_commits, format_commits
from om_slices.vcc.compile import compile_vcc_compaction
from om_slices.vcc.content import extract_paths
from om_slices.vcc.cut import (
    apply_context_edits,
    apply_tail_budget,
    build_own_cut,
    calibrate_chars_per_token,
    collect_live_messages,
    parse_compaction_instructions,
    parse_keep_and_prompt,
    resolve_smart_keep_user_turns,
)
from om_slices.vcc.extract import extract_files, extract_user_messages
from om_slices.vcc.format import cap_brief, format_summary, wrap_long_lines
from om_slices.vcc.normalize import filter_noise, normalize
from om_slices.vcc.rank import select_ranked_brief_blocks
from om_slices.vcc.shell import compress_bash, is_trivial_only_bash
from om_slices.vcc.summary import compile_ranked, strip_recall_note
from om_slices.vcc.tree import handle_before_tree


def raw_messages():
    return [
        {"role": "user", "content": [{"type": "text", "text": "Please fix auth.py"}]},
        {"role": "assistant", "content": [
            {"type": "text", "text": "I'll edit it"},
            {"type": "toolCall", "id": "c1", "name": "Edit",
             "arguments": {"path": "src/auth.py", "oldText": "a", "newText": "b"}},
        ]},
        {"role": "toolResult", "toolCallId": "c1", "toolName": "Edit",
         "content": [{"type": "text", "text": "ok"}],
         "nestedCalls": {"calls": [
             {"name": "edit", "arguments": {"path": "src/nested.py"}, "status": "error", "error": "boom"}
         ], "complete": True}},
        {"role": "user", "content": [{"type": "text", "text": "thanks"}]},
    ]


class VccRenderingTests(unittest.TestCase):
    def test_normalize_nested_and_filter_noise(self):
        blocks = normalize(raw_messages(), [0, 1, 2, 3])
        kinds = [block["kind"] for block in blocks]
        self.assertEqual(kinds, ["user", "assistant", "tool_call", "tool_result", "user"])
        call = blocks[2]
        self.assertEqual(call["name"], "Edit")
        self.assertEqual(call["nested"][0]["name"], "edit")
        self.assertEqual(call["nested"][0]["status"], "error")
        noisy = blocks + [{"kind": "user", "text": "<system-reminder>ignore me</system-reminder>"}]
        self.assertEqual(len(filter_noise(noisy)), len(blocks))
        self.assertEqual(extract_paths({"paths": ["a.py", "b.py"]}), ["a.py", "b.py"])

    def test_shell_extract_and_brief(self):
        compressed = compress_bash("cd repo && cat <<EOF > a.py\nprint(1)\nEOF\npytest -q")
        self.assertIn("pytest -q", compressed)
        self.assertTrue(is_trivial_only_bash("ls && pwd"))
        blocks = normalize(raw_messages(), [0, 1, 2, 3])
        files = extract_files(blocks)
        self.assertIn("src/auth.py", files["modified"])
        self.assertIn("src/nested.py", files["modified"])
        self.assertEqual(extract_user_messages(blocks), ["Please fix auth.py"])
        brief = compile_brief(blocks)
        self.assertIn("Please fix auth.py (#0)", brief)
        self.assertIn("src/auth.py", brief)
        self.assertIn("nested.py", brief)
        self.assertIn("...(truncated)", truncate_tokens("alpha beta gamma delta", 2))
        self.assertIn("...(middle truncated)...", truncate_tokens_head_tail("alpha beta gamma delta " * 20, 3, 3))
        ranked = select_ranked_brief_blocks(blocks)
        self.assertTrue(ranked)

    def test_commits_tracked_commands_format_and_rank(self):
        messages = [
            {"role": "assistant", "content": [{"type": "toolCall", "id": "c", "name": "Bash",
             "arguments": {"command": "git commit -m 'fix auth flow'"}}]},
            {"role": "toolResult", "toolCallId": "c", "toolName": "Bash",
             "content": [{"type": "text", "text": "[main abc1234] fix auth flow"}]},
            {"role": "assistant", "content": [{"type": "toolCall", "id": "d", "name": "Bash",
             "arguments": {"command": "npm test -- --watch=false"}}]},
            {"role": "toolResult", "toolCallId": "d", "toolName": "Bash",
             "content": [{"type": "text", "text": "All tests passed"}]},
        ]
        blocks = normalize(messages, [0, 1, 2, 3])
        commits = extract_commits(blocks)
        self.assertEqual(commits, [{"hash": "abc1234", "message": "fix auth flow"}])
        self.assertEqual(format_commits(commits), ["abc1234: fix auth flow"])
        tracked = extract_tracked_commands(blocks, ["npm"])
        self.assertIn("npm test -- --watch=false", tracked["npm"])
        self.assertEqual(format_tracked_commands(tracked), ["npm: npm test -- --watch=false"])
        data = {
            "filesAndChanges": ["Modified: src/auth.py"],
            "commits": ["abc1234: fix auth flow"],
            "userMessages": ["Please fix auth.py"],
            "trackedCommands": ["npm: npm test"],
            "briefTranscript": "brief line",
        }
        formatted = format_summary(data)
        for header in ["[Files And Changes]", "[Commits]", "[Tracked Commands]", "[User Messages]"]:
            self.assertIn(header, formatted)
        self.assertIn("\n\n---\n\nbrief line", formatted)
        self.assertIn("\n", wrap_long_lines("x " * 200))
        long_brief = "\n".join(f"line {i}" for i in range(140))
        self.assertIn("earlier lines omitted", cap_brief(long_brief))

    def test_compile_ranked_and_previous_merge_and_strip_note(self):
        summary = compile_ranked(raw_messages(), source_indices=[0, 1, 2, 3], previous_summary=None)
        self.assertIn("[Files And Changes]", summary)
        self.assertIn("src/auth.py", summary)
        self.assertIn("[User Messages]", summary)
        self.assertIn("Use `recall`", summary)
        stripped = strip_recall_note(summary)
        self.assertNotIn("Use `recall`", stripped)
        previous = "Old note\n\n---\n\n[Files And Changes]\n- Modified: src/old.py"
        merged = compile_ranked(raw_messages(), source_indices=[0, 1, 2, 3], previous_summary=previous)
        self.assertIn("src/old.py", merged)
        self.assertIn("src/auth.py", merged)

    def test_cut_compile_tree(self):
        self.assertEqual(parse_keep_and_prompt("keep:2")["keepUserTurns"], 2)
        parsed = parse_keep_and_prompt("continue keep:1")
        self.assertEqual(parsed["followUpPrompt"], "continue")
        self.assertEqual(parsed["keepUserTurns"], 1)
        self.assertTrue(parse_compaction_instructions("__pi_vcc__")["isPiVcc"])
        self.assertEqual(parse_compaction_instructions("__pi_vcc__ keep:3")["keepUserTurns"], 3)
        self.assertEqual(parse_compaction_instructions("keep:2 continue")["followUpPrompt"], "continue")
        cal = calibrate_chars_per_token(400, 100)
        self.assertEqual(cal["mode"], "calibrated")
        self.assertAlmostEqual(cal["charsPerToken"], 4.0)
        self.assertEqual(calibrate_chars_per_token(0, 100)["mode"], "heuristic")

        entries = [
            user("u1", "first turn " * 30),
            assistant("a1", "answer one " * 30),
            user("u2", "second turn " * 30),
            assistant("a2", "answer two " * 30),
            user("u3", "third turn " * 30),
            assistant("a3", "answer three " * 30),
            user("u4", "fourth turn " * 30),
            assistant("a4", "answer four " * 30),
        ]
        cut = build_own_cut(entries, keep_user_turns=1)
        self.assertTrue(cut["ok"])
        self.assertFalse(cut["compactAll"])
        self.assertEqual(cut["firstKeptEntryId"], "u4")
        self.assertEqual(build_own_cut(entries, keep_user_turns=0)["compactAll"], True)
        self.assertFalse(build_own_cut([user("u1", "only")], 1)["ok"])
        smart = resolve_smart_keep_user_turns(entries, requested_keep_user_turns=1, explicit=False, smart_keep_tail=True, min_tokens=10_000, max_tokens=100_000)
        self.assertTrue(smart["smartAdjusted"])
        self.assertGreater(smart["keepUserTurns"], 1)
        explicit = resolve_smart_keep_user_turns(entries, requested_keep_user_turns=1, explicit=True, smart_keep_tail=True)
        self.assertFalse(explicit["smartAdjusted"])
        self.assertEqual(collect_live_messages(entries)[0]["entry"]["id"], "u1")
        edited = entries + [{"type": "context_edit", "id": "e1", "targetId": "u1", "replacement": None}]
        projected = apply_context_edits(edited)
        self.assertNotIn("u1", [entry.get("id") for entry in projected])
        tail = apply_tail_budget(entries, cut, max_tokens=10, oversized_factor=0.0001)
        self.assertEqual(tail.get("budgetCut"), "oversized_tail")

        cfg = replace(Config(), vcc_brief_budget_tokens=100, vcc_brief_ceiling_tokens=200, vcc_brief_tokens_per_block=15)
        compiled = compile_vcc_compaction(FakeCtx(entries), cfg, entries, {"tokensBefore": 1234}, None)
        self.assertTrue(compiled["ok"], compiled)
        self.assertTrue(compiled["summary"])
        self.assertEqual(compiled["details"]["compactor"], "observational-memory")
        self.assertEqual(compiled["details"]["mode"], "vcc")
        self.assertIn("omVccSummary", compiled["details"])

        runtime = FakeRuntime(replace(cfg, summarize_branches=True))
        tree_ctx = FakeCtx(entries)
        result = handle_before_tree(tree_ctx, runtime, {"preparation": {
            "entriesToSummarize": entries,
            "userWantsSummary": True,
            "customInstructions": None,
            "replaceInstructions": None,
        }})
        self.assertIsNotNone(result)
        self.assertIn("summary", result["summary"])
        self.assertIsNone(handle_before_tree(tree_ctx, runtime, {"preparation": {
            "entriesToSummarize": entries, "userWantsSummary": False,
        }}))


class RecallSliceTests(unittest.TestCase):
    def setUp(self):
        self.entries = []
        parent = None
        for i in range(1, 7):
            u = user(f"u{i}", f"question {i} about module{i}", parent)
            self.entries.append(u)
            parent = f"u{i}"
            a = assistant(f"a{i}", f"answer {i} alpha", [("Edit", {"path": f"src/f{i}.py", "oldText": "old", "newText": "new"})], parent)
            self.entries.append(a)
            parent = f"a{i}"
        self.entries.append(assistant("a7", "final big write", [("Write", {
            "path": "src/big.py", "content": "\n".join(f"L{j}" for j in range(1, 61)),
        })], parent))
        self.entries.append(tool_result("tr1", "call_a1_0", "Edit", "updated src/f1.py", "a1",
                                        nested={"calls": [{"name": "edit", "arguments": {"path": "src/f1.py"}, "status": "error"}], "complete": True}))

    def test_index_scope_and_current_turn(self):
        index = build_global_index_by_id(self.entries)
        self.assertEqual(index["u1"], 0)
        self.assertEqual(index["a1"], 1)
        loaded = load_messages_from_entries(self.entries)
        self.assertEqual([r["index"] for r in loaded["rendered"]][:4], [0, 1, 2, 3])
        branch = self.entries[:-1]
        ctx = FakeCtx(self.entries, branch)
        self.assertEqual(len(load_view(ctx, scope="all")["rendered"]), 14)
        self.assertEqual(len(load_view(ctx, scope="lineage")["rendered"]), 13)
        from om_slices.recall.index import current_turn_indices
        turn_ctx = FakeCtx([user("t1", "q"), assistant("t2", "a")])
        self.assertEqual(current_turn_indices(turn_ctx), {0, 1})
        self.assertEqual(current_turn_indices(FakeCtx([user("t1", "q")])), set())

    def test_search_touched_expand_drill(self):
        loaded = load_messages_from_entries(self.entries, full=True)
        rendered, messages = loaded["rendered"], loaded["messages"]
        result = search_entries_detailed(rendered, messages, "alpha")
        self.assertTrue(result["hits"])
        self.assertTrue(result["hits"][0]["snippet"])
        self.assertEqual(len(search_entries_detailed(rendered, messages, "alpha", cap=2)["hits"]), 2)
        self.assertTrue(search_entries_detailed(rendered, messages, "alpha", cap=2)["truncated"])
        self.assertEqual(search_entries_detailed(rendered, messages, "final big")["hits"][0]["index"], 12)
        self.assertEqual(search_entries_detailed(rendered, messages, "zzzno")["hits"], [])
        self.assertIn("calls: edit(path=src/f1.py)", rendered[13]["summary"])
        touched = get_touched_files(messages, rendered)
        paths = {item["path"]: item for item in touched}
        self.assertIn("src/f1.py", paths)
        self.assertEqual(paths["src/f1.py"]["entries"][0]["index"], 1)
        target = parse_drill_down("#12:big.py:10:5")
        self.assertEqual(target["offset"], 10)
        self.assertIsNone(parse_drill_down("plain text"))
        preview = expand_entry_file(loaded, 12, "big.py")
        self.assertIn("30 more lines", preview)
        full = expand_entry_file(loaded, 12, "big.py", full=True)
        self.assertIn("L60", full)
        window = expand_entry_file(loaded, 12, "big.py", offset=10, limit=5)
        self.assertIn("Lines 11-15 (of 60)", window)
        self.assertIn("not found", expand_entry_file(loaded, 999, "x.py"))

    def test_request_repair_and_tool_execution(self):
        self.assertEqual(normalize_tool_params({"page": "2"})["page"], 2)
        self.assertEqual(normalize_tool_params({"range": "20-10"})["range"], [10, 20])
        self.assertEqual(normalize_tool_params({"range": "7"})["range"], [7, 7])
        self.assertEqual(normalize_tool_params({"expand": "#12, #15"})["expand"], [12, 15])
        self.assertEqual(normalize_tool_params({"mode": "ALL"})["scope"], "all")
        repaired = normalize_tool_params({"query": "x", "bogus": 1})
        self.assertIn("bogus", repaired["_vccDropped"][0])
        self.assertEqual(parse_tool_request({"query": "#12:a.py", "range": [1, 2]})["action"]["kind"], "drill")
        self.assertEqual(parse_tool_request({})["action"]["kind"], "recent")
        ctx = FakeCtx(self.entries + [user("u_end", "closing turn")])
        runtime = FakeRuntime()
        search = execute_recall(ctx, {"query": "alpha"}, runtime)
        self.assertIn("Page 1/2", search["content"][0]["text"])
        self.assertIn("Use page:2", search["content"][0]["text"])
        page2 = execute_recall(ctx, {"query": "alpha", "page": "2"}, runtime)
        self.assertIn("Page 2/2", page2["content"][0]["text"])
        rng = execute_recall(ctx, {"range": "1-3"}, runtime)
        self.assertIn("Range #1..#3", rng["content"][0]["text"])
        ex = execute_recall(ctx, {"expand": [12]}, runtime)
        self.assertIn("Expanded #12", ex["content"][0]["text"])
        bad_ex = execute_recall(ctx, {"expand": [999]}, runtime)
        self.assertIn("Cannot expand indices", bad_ex["content"][0]["text"])
        drill = execute_recall(ctx, {"query": "#12:big.py:10:5"}, runtime)
        self.assertIn("Lines 11-15 (of 60)", drill["content"][0]["text"])
        touched = execute_recall(ctx, {"mode": "touched"}, runtime)
        self.assertIn("src/f1.py", touched["content"][0]["text"])
        unknown = execute_recall(ctx, {"query": "alpha", "bogus": 1}, runtime)
        self.assertIn("Ignored: bogus 1", unknown["content"][0]["text"])

    def test_om_memory_lookup_inside_recall(self):
        obs_content = "auth refresh flow observed"
        obs_id = hash_id(obs_content)
        entries = [
            user("m1", "SOURCE EVIDENCE TEXT"),
            assistant("m2", "reply"),
            {"type": "custom", "id": "o1", "parentId": "m2", "customType": "om.observations.recorded",
             "data": {"observations": [{
                 "id": obs_id, "content": obs_content, "timestamp": "2026-01-01 12:00",
                 "relevance": "high", "sourceEntryIds": ["m1"], "tokenCount": 10,
             }], "coversUpToId": "m2"}},
        ]
        ctx = FakeCtx(entries)
        found = lookup_memory_id(ctx, obs_id)
        self.assertEqual(found["details"]["status"], "ok")
        self.assertIn("SOURCE EVIDENCE TEXT", found["text"])
        invalid = execute_recall(ctx, {"id": "BAD"}, FakeRuntime())
        self.assertEqual(invalid["details"]["status"], "invalid_id")
        result = execute_recall(ctx, {"id": obs_id}, FakeRuntime())
        self.assertEqual(result["details"]["memoryId"], obs_id)
        missing = execute_recall(ctx, {"id": "0123456789ab"}, FakeRuntime())
        self.assertEqual(missing["details"]["status"], "not_found")


if __name__ == "__main__":
    unittest.main()
