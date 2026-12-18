# Benchmark and parity notes

Reproduce with:

```bash
cd ~/.pig/agent/extensions/observational-memory
/usr/bin/python3 benchmarks/benchmark.py
```

`benchmarks/benchmark.py` is an offline, deterministic benchmark. It builds a
48-turn fixture (153 session entries) with:

- source turns containing file writes (`src/module_N.py`), 8 `git commit` runs,
  8 `npm test` runs, and three unique recall probes;
- six synthetic observation records and one reflection record with source ids
  and coverage markers;
- a prior full-fold compaction entry so normal projections include reflections.

It runs the real `session_before_compact` dispatcher once per mode (median of
5 runs) and makes no network or model calls.

## Results (default settings, `trackCommands: ["npm"]`)

| Mode | Summary tokens | Latency (median) | Hook model calls | Memory records retained | VCC sections |
| --- | ---: | ---: | ---: | ---: | --- |
| `memory` | 453 | 0.22 ms | 0 | 6 | none |
| `vcc` | 4297 | 38.3 ms | 0 | 0 | Files, Commits, Tracked Commands, User Messages + brief transcript |
| `hybrid` | 4820 | 37.9 ms | 0 | 8 | same as `vcc`, appended after memory part |

Completeness checks on the produced summaries:

| Mode | Files | Commits | Tracked commands | User messages | Memory part | VCC part | Separator |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `memory` | yes | via observations only | — | via observations only | yes | no | n/a |
| `vcc` | yes | yes | yes | yes | no | yes | yes |
| `hybrid` | yes | yes | yes | yes | yes | yes | yes |

All three modes keep 0 LLM calls inside the compaction hook itself:

- `vcc` is fully deterministic and disables the background consolidation
  workers, so a `vcc` session has zero worker LLM calls overall.
- `memory` and `hybrid` use the background observer/reflector/dropper for
  ongoing ledger maintenance (model calls happen when thresholds trip), while
  the compaction hook renders the already-recorded ledger deterministically.

## Recall precision

Against the fixture's rendered index, keyword search for each probe:
`zephyr_marker_alpha`, `quartz_marker_beta`, `nebula_marker_gamma` returns the
expected containing entry as the top hit (3/3 probes; 2 total matches each
because the marker appears in both the turn and its observation/assistant text).

## Budget calibration decisions

- `vccBudgetRatio` stays at **0.4**. With the default summary budget (8k
  fallback, 12.5% of a 256k window = 32k), VCC uses ~4.3k tokens here and
  hybrid retains the full memory part (4820 / 8000 = 60% used), so both parts
  fit without clipping. If VCC alone would exceed the summary budget, the
  hybrid flow drops only the memory part when the remaining budget is below
  `MIN_MEMORY_BUDGET_TOKENS` (32) rather than returning a broken mixed summary.
- `vccBriefBudgetTokens=1100`, `vccBriefCeilingTokens=2000`, per-block 15,
  `vccKeepUserTurns=1`, `smartKeepTail=true`, smart tail caps 5k/25k are kept
  at pi-vcc defaults. On this fixture smart-keep retains the last 25k-token
  tail (`firstKeptEntryId = u44`) and summarizes the prefix.
- `compactAfterTokens=81000` / `compactAfterTokensMode="calibrated"` and
  `compactAfterTokensRatio=0.68` are kept at OM defaults, but both thresholds
  are now compared against **actual context tokens** (usage or anchor+estimate
  fallback), not observed source tokens. Previously `observed_tokens_since_last_compaction`
  excluded system/tools (~28-49k), memory records and the unobserved tail
  (~0-36k), so `ratio=0.68` only fired around 86-94% actual context.
  `benchmarks/replay_trigger.py` reproduces this on recorded sessions: actual
  context first crossed 174,080 tokens at 68-70% while recorded compactions ran
  at 221-241k (86.5-94.3%) via PiG's host limit.
- Mid-run trigger uses **Option B**: PiG host `compaction.modelOverrides` reserve
  `(1 - 0.68) * 256000 = 81920`, making `contextWindow - reserveTokens` equal
  `174080` (68%). Host raises `session_before_compact`; the single OM dispatcher
  writes the hybrid/VCC/memory summary. No `ctx.compact` is called from
  `turn_end` (Option A remains an experiment), and a single dispatcher plus
  `compact_hook_in_flight`/`compact_in_flight`/context-drop guards prevent
  double compactions. With PiG's default reserve 16,384 the host limit stays
  239,616 (93.6%).
- `compactionSummaryMaxTokens` raw window split remains 12.5% of the context
  window with 8k fallback; retained-tail budget remains 50% of window with 60k
  fallback.

## Policy verification

Offline tests (`tests/test_routing_policy.py`) verify:

- per-role `workerModels` resolution is cached per stage (observer, reflector,
  dropper, summarizer no longer share one cached model); unconfigured roles
  fall back to `model`, then the session model, with a warning when a configured
  model is missing;
- `fallbackModel` is rejected with the explicit
  `identical to the effective primary model` reason when it equals the effective
  primary (including a per-role primary), resolves when distinct, and reports
  not found for unknown models;
- `PIG_OBSERVATIONAL_MEMORY_PASSIVE=1` marks config passive and suppresses
  consolidation launches;
- `debugLog` writes one JSONL record per event with `time`, `event`, and data,
  and is silent when disabled.

## Final audit

- All Python files are ≤ 400 lines (see `wc -l` below at close time).
- `pig install ... --validate-only --json` reports `valid: true`, tool `recall`,
  commands `om:status`/`om:view`, and the composition root registers each hook
  exactly once.
- Live RPC smoke sessions in `memory`, `vcc`, and `hybrid` modes saved
  compaction entries with `details.type == "om.folded"`, matching `mode`,
  valid `firstKeptEntryId`, non-empty summaries, and hybrid statistics
  `summaryTokens: {total, memory, vcc}`.
- `recall` returned non-error results for memory id, keyword query, range/expand
  and `mode: "touched"` during the live hybrid smoke run.
- `/om:status` and `/om:view` rendered expected output in live RPC sessions;
  `pig reload` staged SDKs successfully.
- No open P0/P1 bugs; all epic child tasks are closed.
