# observational-memory (PiG Python extension)

Port of `pi-observational-memory` (v3.1.4) with **pi-vcc** deterministic compaction folded in.
One extension, one settings namespace (`observational-memory`), three compaction modes:

| Mode | Behaviour | Worker LLM calls |
| --- | --- | --- |
| `hybrid` (default) | VCC deterministic transcript + OM memory ledger summary, separated by `---` | Observer/reflector/dropper for background memory; VCC transcript is deterministic |
| `memory` | OM observation/reflection ledger summary only (original OM behaviour) | Yes (observer / reflector / dropper) |
| `vcc` | VCC deterministic transcript compaction only; observer/reflector/dropper disabled | Zero |

## Architecture (domain-driven vertical slices)

```
observational-memory/
├── observational_memory.py     # composition root: def new_extension() -> pig_sdk.Extension
├── om_kernel/                  # shared, slice-agnostic primitives
│   ├── settings.py             # Config schema, load_config(cwd), threshold resolvers
│   ├── text.py                 # token estimates, timestamps, hashing, clipping
│   ├── entries.py              # PiG session entry helpers, serialization, recall source rendering
│   ├── workers.py              # child agent session runner for observer/reflector/dropper
│   └── runtime.py              # Runtime state, model resolution, notifications, debug log
├── om_slices/
│   ├── memory/                 # OM ledger: records, fold/projection, progress, coverage,
│   │                           #   prompts, agents, pipeline, triggers, compaction catch-up
│   ├── vcc/                    # VCC: content/normalize, shell/commands/commits/extract,
│   │                           #   brief/rank/format/summary, cut/compile, tree branch summary
│   ├── recall/                 # #N global index, search/BM25, drill-down, touched, OM lookup,
│   │                           #   request normalization, unified `recall` tool
│   ├── compaction/             # session_before_compact dispatcher (memory/vcc/hybrid),
│   │                           #   proactive trigger on agent_settled
│   └── commands/               # /om:status and /om:view
├── .sbeads/                    # issue tracker workspace (om-j95 epic and children)
└── README.md
```

Every Python file is kept at or below 400 lines. Hooks registered exactly once:

- `session_before_compact` — `om_slices/compaction/hook.py` (mode dispatcher)
- `session_before_tree` — `om_slices/vcc/tree.py` (branch summaries)
- `agent_start`, `turn_end`, `agent_settled`, `session_shutdown` — `om_slices/memory/triggers.py`
  (single `agent_settled` handler runs idle consolidation and then the compaction trigger)
- `session_compact`, `session_compact_failed` — composition root (VCC follow-up prompt delivery)
- tool `recall` — `om_slices/recall/tool.py`
- commands `om:status`, `om:view` — `om_slices/commands/`

## Settings

Settings live under the `observational-memory` key in `~/.pig/agent/settings.json` and/or
`<project>/.pig/settings.json` (project overrides agent). Unknown/invalid values are ignored.

```json
{
  "observational-memory": {
    "compactionMode": "hybrid",
    "model": "miayam/main",
    "workerModels": {
      "observer": "miayam/main",
      "reflector": "miayam/reviewer",
      "dropper": "miayam/main",
      "summarizer": "miayam/reviewer"
    },
    "fallbackModel": "miayam/reviewer",
    "consolidateWhenIdle": false
  }
}
```

### Settings reference and defaults

| Key | Default | Meaning |
| --- | --- | --- |
| `compactionMode` | `"hybrid"` | `hybrid` \| `memory` \| `vcc` |
| `observeAfterTokens` | `10000` | Observer threshold (source tokens / real delta) |
| `reflectAfterTokens` | `20000` | Reflector threshold (observed tokens) |
| `observerChunkMaxTokens` | `null` (auto ~20% window) | Max observer chunk tokens |
| `compactAfterTokens` | `81000` | Proactive compaction threshold (calibrated mode), measured on actual context tokens |
| `compactAfterTokensMode` | `"calibrated"` | `calibrated` \| `ratio` |
| `compactAfterTokensRatio` | `0.68` | Ratio threshold of the context window when mode is `ratio`, measured on actual context tokens |
| `compactionMaxRetainedTokens` | `null` (50% window / 60k fallback) | Retained tail budget for OM cut |
| `compactionSummaryMaxTokens` | `null` (12.5% window / 8k fallback) | Summary budget (hybrid splits this between VCC and memory) |
| `compactionCatchUpMaxChunks` | `2` | Observer catch-up chunks before compaction cut |
| `workerMemoryMaxTokens` | `null` (25% window / 16k fallback) | Worker prior-memory prompt budget |
| `observationsPoolMaxTokens` | `20000` | Visible observation pool budget |
| `observationsPoolTargetTokens` | `10000` (or half max pool) | Dropper active pool target |
| `agentMaxTurns` | `16` | Worker agent loop max turns |
| `agentMaxTokens` | `32000` | Worker max output tokens per run |
| `model` | `null` | Default worker model target `provider/model` or `{provider,id,thinking}`; unset uses session model |
| `workerModels` | `{}` | Per-role targets: `observer`, `reflector`, `dropper`, `summarizer`; unset falls back to `model` then session model |
| `fallbackModel` | `null` | Optional retry model target |
| `consolidateWhenIdle` | `false` | Run memory workers on `agent_settled` instead of turn end |
| `showWorkerNotifications` | `true` | Worker/catch-up notifications (when UI available) |
| `passive` | `false` | Disable automatic memory workers and auto-compaction trigger; manual/Pi compaction, commands, recall still work. Env override: `PIG_OBSERVATIONAL_MEMORY_PASSIVE=1` |
| `debugLog` | `false` | Append JSONL debug events to `/tmp/observational-memory-debug.log` |
| `vccBudgetRatio` | `0.4` | Hybrid mode: share of summary budget given to VCC transcript |
| `vccKeepUserTurns` | `1` | VCC smart-keep tail user turns (`/compact keep:N` overrides) |
| `smartKeepTail` | `true` | Keep a whole user-turn tail when near a smart-keep boundary |
| `summarizeBranches` | `true` | Handle `session_before_tree` branch summaries with VCC |
| `trackCommands` | `[]` | Command prefixes/names shown in VCC "Tracked Commands" section |
| `skipCustomTypes` | `[]` | `custom_message` custom types omitted from VCC summaries and recall |
| `skipForProviders` | `[]` | Provider ids where VCC compaction delegates to PiG native compaction |
| `vccBriefBudgetTokens` | `1100` | Target brief transcript budget |
| `vccBriefCeilingTokens` | `2000` | Hard ceiling for brief transcript |
| `vccBriefTokensPerBlock` | `15` | Per-block token estimate used when budgeting blocks |

`piAutoCompactionEnabled` is derived from PiG's top-level `compaction.enabled` setting.

### Compaction trigger timing

Both `calibrated` (`compactAfterTokens`) and `ratio` (`compactAfterTokensRatio`) thresholds
are compared against the **actual current context tokens**:
`ctx.get_context_usage().tokens` when available, else the last valid assistant
`usage.totalTokens` plus estimates of appended entries (and the compaction summary/kept
entries when no assistant turn follows the last compaction). Observed source tokens remain
diagnostic only (`/om:status` shows both) because they exclude system prompt/tools, memory
records and the unobserved observer tail.

The OM proactive trigger runs on `agent_settled` when the session is idle. To also compact
mid-run *before* PiG's default host limit (`contextWindow - reserveTokens`, 239.6k = 93.6%
of 256k), set PiG's host reserve to `(1 - ratio) * contextWindow` via `modelOverrides`:

```json
{
  "compaction": {
    "enabled": true,
    "modelOverrides": {
      "miayam/main": { "reserveTokens": 81920 }
    }
  }
}
```

Then PiG itself raises `session_before_compact` at `256000 - 81920 = 174080` tokens (68%),
and the single OM dispatcher writes the hybrid/VCC/memory summary. Do not run a second
mid-run trigger (`ctx.compact` from `turn_end`); there is one dispatcher, and
`compact_hook_in_flight` / `compact_in_flight` plus the context-below-threshold check
prevent double compactions. `/om:status` prints the resolved host auto-compact threshold.

### Models

Each worker role (`observer`, `reflector`, `dropper`, `summarizer`) can use its own
model via `workerModels`; `model` provides a default override; anything unset uses the
session's active model. `thinking` may be set on a target object
(`{"provider":"miayam","id":"main","thinking":"low"}`). `fallbackModel` is used when the
primary model is unavailable.

## Commands

- `/om:status` — mode, memory counts (recorded/dropped/active/visible + drift), activity
  thresholds, pool usage, worker model targets, in-flight workers/compaction, last errors,
  last compaction stats and pending VCC follow-up.
- `/om:view [full]` — prints reflection/observation summary lines (visible projection by
  default, `full` for all recorded memory). Attempts clipboard copy via PiG's clipboard API,
  reports success/failure, and clips long TUI notifications; prints in headless mode.

## `recall` tool

Registered once as `recall`. Returns text plus structured details, capped at 50 KB UTF-8.

- `id`: 12 lowercase hex observation/reflection id from compacted memory, `/om:view`, or a
  previous recall result. Resolves memory lines and source evidence (observations,
  reflections, missing/non-source markers). Invalid ids produce a clear `invalid_id` message.
- `query`: keyword search (case-insensitive; regex fallback protected against nested
  quantifiers), ranked with a BM25-style score, 5 per page, current turn excluded.
- `range`: `[from, to]` (also repairs `"10-20"`, `"10 to 20"`, `"#7"`, reversed pairs),
  20 per page.
- `expand`: `[N, ...]` full entries (includes paired tool results and extension messages
  attached to the same `#N`).
- `mode: "touched"`: files worked on with entry indices, 5 per page.
- `query: "#N:path"`: drill into file content of a content-bearing tool call in entry `#N`
  (`:full`, `:offset:limit` supported).
- `scope`: `"lineage"` (default active path) or `"all"` (edited/retried branches). When the
  active path has no results in lineage scope, recall falls back to `all` with a note.
- `page`: 1-based paging for search/range/touched.

Argument repair runs in `prepare_arguments` (`om_slices/recall/request.py`): numeric strings,
`#N` indices, single expand/range values, reversed ranges, case-normalized enums, scope in
mode, dropped unknown params named in output (`Ignored: ...`). One action runs per call,
precedence: drill-down, touched, expand, range, search, recent (last 25 entries).

## Dev loop

```bash
cd ~/.pig/agent/extensions/observational-memory
# validate manifest/factory/tools (expect valid:true, definition.form=factory, language=python)
pig install ~/.pig/agent/extensions/observational-memory --validate-only --json
# load into a session
pig -e ~/.pig/agent/extensions/observational-memory
# headless smoke test
pig -p 'hello' --no-session -e ~/.pig/agent/extensions/observational-memory --model miayam/main
# after editing while a session is running
pig reload
# offline syntax/import checks (SDK path provides pig_sdk)
PYTHONPATH="$PWD:$HOME/.pig/state/pigsdk/sdk-py-56c370fe6b6106c4" /usr/bin/python3 -m py_compile observational_memory.py om_kernel/*.py om_slices/*/*.py
# replay actual vs observed trigger thresholds on recorded sessions
PYTHONPATH="$PWD:$HOME/.pig/state/pigsdk/sdk-py-56c370fe6b6106c4" /usr/bin/python3 benchmarks/replay_trigger.py --recent 4
```

## Benchmarks

See [BENCHMARK.md](BENCHMARK.md) for the reproducible offline benchmark
(`benchmarks/benchmark.py`), memory/vcc/hybrid results, recall precision probes,
budget calibration decisions, and the final parity audit.

## Limitations / notes

- `hybrid` is the default; set `compactionMode` to `memory` for original OM ledger-only
  ownership or `vcc` for deterministic transcript compaction with zero worker LLM calls.
- OM and VCC both own `session_before_compact`; the dispatcher guarantees a single handler.
- `vcc` mode disables observer/reflector/dropper consolidation; `/om:view` and memory-id
  recall still read existing ledger entries.
- VCC transcript sections: `Files And Changes`, `Commits`, `Tracked Commands`,
  `User Messages`, plus ranked brief transcript separated from memory by `---`.
- Recall numbering (`#N`) is session-global and stable across branches; extension messages
  without their own `#N` attach to a neighbour's index as `[ext:<type>]`.
- PiG requires the factory return annotation (`def new_extension() -> pig_sdk.Extension`)
  and the extension name to match the source directory name (`observational-memory`).
