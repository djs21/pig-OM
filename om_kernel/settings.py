"""Configuration for the observational-memory extension.

One schema under the ``observational-memory`` key of PiG's settings files
(global ``~/.pig/agent/settings.json`` plus project ``.pig/settings.json``),
with environment overrides for passive mode. Includes the VCC compaction
settings folded into the same namespace (no separate pi-vcc config file).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

SETTINGS_KEY = "observational-memory"
PASSIVE_ENV = "PIG_OBSERVATIONAL_MEMORY_PASSIVE"

THINKING_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
COMPACT_AFTER_MODES = ("calibrated", "ratio")
COMPACTION_MODES = ("hybrid", "memory", "vcc")

COMPACT_RETAINED_FALLBACK_TOKENS = 60_000
COMPACT_RETAINED_CONTEXT_RATIO = 0.5
COMPACT_SUMMARY_FALLBACK_TOKENS = 8_000
COMPACT_SUMMARY_CONTEXT_RATIO = 0.125
WORKER_MEMORY_FALLBACK_TOKENS = 16_000
WORKER_MEMORY_CONTEXT_RATIO = 0.25
OBSERVER_CHUNK_FALLBACK_TOKENS = 60_000
OBSERVER_CHUNK_MIN_TOKENS = 256
OBSERVER_CHUNK_CONTEXT_RATIO = 0.2


@dataclass(frozen=True)
class ModelTarget:
    provider: str
    id: str
    thinking: str | None = None


@dataclass(frozen=True)
class Config:
    compaction_mode: str = "hybrid"

    # Memory worker loop (pi-observational-memory parity).
    observe_after_tokens: int = 10_000
    reflect_after_tokens: int = 20_000
    observer_chunk_max_tokens: int | None = None
    compact_after_tokens: int = 81_000
    compact_after_tokens_mode: str = "calibrated"
    compact_after_tokens_ratio: float = 0.68
    compaction_max_retained_tokens: int | None = None
    compaction_summary_max_tokens: int | None = None
    compaction_catch_up_max_chunks: int = 2
    worker_memory_max_tokens: int | None = None
    observations_pool_max_tokens: int = 20_000
    observations_pool_target_tokens: int = 10_000
    agent_max_turns: int = 16
    agent_max_tokens: int = 32_000

    # Per-role model overrides; None means "use model, else the session model".
    model: ModelTarget | None = None
    worker_models: dict[str, ModelTarget] = field(default_factory=dict)
    fallback_model: ModelTarget | None = None

    consolidate_when_idle: bool = False
    show_worker_notifications: bool = True
    passive: bool = False
    debug_log: bool = False
    pi_auto_compaction_enabled: bool = True

    # VCC deterministic transcript compaction.
    vcc_budget_ratio: float = 0.4
    vcc_keep_user_turns: int = 1
    smart_keep_tail: bool = True
    summarize_branches: bool = True
    track_commands: list[str] = field(default_factory=list)
    skip_custom_types: list[str] = field(default_factory=list)
    skip_for_providers: list[str] = field(default_factory=list)
    vcc_brief_budget_tokens: int = 1100
    vcc_brief_ceiling_tokens: int = 2000
    vcc_brief_tokens_per_block: int = 15


def _agent_dir() -> Path:
    env = os.environ.get("PIG_CODING_AGENT_DIR")
    if env:
        return Path(env).expanduser()
    home = os.environ.get("PIG_HOME")
    if home:
        return Path(home).expanduser() / "agent"
    return Path.home() / ".pig" / "agent"


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _ratio(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if 0.0 < number < 1.0 else None


def _thinking(value: Any) -> str | None:
    return value if isinstance(value, str) and value in THINKING_LEVELS else None


def _model_target(value: Any) -> ModelTarget | None:
    if isinstance(value, str) and "/" in value:
        provider, model_id = value.split("/", 1)
        return ModelTarget(provider.strip(), model_id.strip()) if provider.strip() and model_id.strip() else None
    if not isinstance(value, dict):
        return None
    provider = value.get("provider")
    model_id = value.get("id")
    if not isinstance(provider, str) or not provider or not isinstance(model_id, str) or not model_id:
        return None
    return ModelTarget(provider, model_id, _thinking(value.get("thinking")))


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    seen: list[str] = []
    for item in value:
        if isinstance(item, str) and item.strip() and item.strip() not in seen:
            seen.append(item.strip())
    return seen


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


def _namespaced(path: Path) -> dict[str, Any]:
    nested = _read_json(path).get(SETTINGS_KEY)
    return nested if isinstance(nested, dict) else {}


def _pi_compaction_enabled(path: Path) -> bool | None:
    raw = _read_json(path).get("compaction")
    if isinstance(raw, dict) and isinstance(raw.get("enabled"), bool):
        return raw["enabled"]
    return None


def host_compaction_settings(cwd: str | None = None) -> dict[str, Any]:
    """PiG host `compaction` settings merged global then project (top-level key)."""
    paths = [_agent_dir() / "settings.json"]
    if cwd:
        paths.append(Path(cwd).expanduser() / ".pig" / "settings.json")
    merged: dict[str, Any] = {}
    overrides: dict[str, dict[str, Any]] = {}
    for path in paths:
        raw = _read_json(path).get("compaction")
        if not isinstance(raw, dict):
            continue
        for key, value in raw.items():
            if key != "modelOverrides":
                merged[key] = value
        model_overrides = raw.get("modelOverrides")
        if isinstance(model_overrides, dict):
            for key, value in model_overrides.items():
                if isinstance(key, str) and isinstance(value, dict):
                    existing = dict(overrides.get(key) or {})
                    existing.update(value)
                    overrides[key] = existing
    if overrides:
        merged["modelOverrides"] = overrides
    return merged


def resolve_host_compaction_policy(
    cwd: str | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    context_window: int | None = None,
) -> dict[str, Any]:
    raw = host_compaction_settings(cwd)
    enabled = raw.get("enabled") if isinstance(raw.get("enabled"), bool) else True
    reserve = _positive_int(raw.get("reserveTokens")) or 16_384
    keep = _positive_int(raw.get("keepRecentTokens")) or 20_000
    model_key = f"{provider}/{model}" if provider and model else None
    overridden = False
    overrides = raw.get("modelOverrides")
    if model_key and isinstance(overrides, dict) and isinstance(overrides.get(model_key), dict):
        entry = overrides[model_key]
        model_reserve = _positive_int(entry.get("reserveTokens"))
        if model_reserve is not None:
            reserve = model_reserve
            overridden = True
        model_keep = _positive_int(entry.get("keepRecentTokens"))
        if model_keep is not None:
            keep = model_keep
            overridden = True
    threshold = None
    percent = None
    if isinstance(context_window, int) and context_window > 0:
        threshold = max(0, context_window - reserve)
        percent = threshold / context_window * 100
    return {
        "enabled": enabled,
        "reserveTokens": reserve,
        "keepRecentTokens": keep,
        "modelKey": model_key,
        "overridden": overridden,
        "threshold": threshold,
        "percent": percent,
    }


def _env_passive() -> bool | None:
    raw = os.environ.get(PASSIVE_ENV)
    if raw is None:
        return None
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    return None


def _apply(cfg: Config, raw: dict[str, Any]) -> Config:
    updates: dict[str, Any] = {}

    for key, attr in (
        ("observeAfterTokens", "observe_after_tokens"),
        ("reflectAfterTokens", "reflect_after_tokens"),
        ("compactAfterTokens", "compact_after_tokens"),
        ("agentMaxTurns", "agent_max_turns"),
        ("agentMaxTokens", "agent_max_tokens"),
        ("observationsPoolMaxTokens", "observations_pool_max_tokens"),
        ("vccBriefBudgetTokens", "vcc_brief_budget_tokens"),
        ("vccBriefCeilingTokens", "vcc_brief_ceiling_tokens"),
        ("vccBriefTokensPerBlock", "vcc_brief_tokens_per_block"),
    ):
        normalized = _positive_int(raw.get(key))
        if normalized is not None:
            updates[attr] = normalized

    for key, attr in (
        ("observerChunkMaxTokens", "observer_chunk_max_tokens"),
        ("compactionMaxRetainedTokens", "compaction_max_retained_tokens"),
        ("compactionSummaryMaxTokens", "compaction_summary_max_tokens"),
        ("workerMemoryMaxTokens", "worker_memory_max_tokens"),
    ):
        normalized = _positive_int(raw.get(key))
        if normalized is not None:
            updates[attr] = normalized

    pool_target = _positive_int(raw.get("observationsPoolTargetTokens"))
    max_pool = updates.get("observations_pool_max_tokens", cfg.observations_pool_max_tokens)
    if pool_target is not None and pool_target < max_pool:
        updates["observations_pool_target_tokens"] = pool_target
    elif pool_target is None:
        updates["observations_pool_target_tokens"] = max_pool // 2

    catch_up = raw.get("compactionCatchUpMaxChunks")
    if isinstance(catch_up, int) and not isinstance(catch_up, bool) and catch_up >= 0:
        updates["compaction_catch_up_max_chunks"] = catch_up

    mode = raw.get("compactionMode")
    if isinstance(mode, str) and mode in COMPACTION_MODES:
        updates["compaction_mode"] = mode

    after_mode = raw.get("compactAfterTokensMode")
    if isinstance(after_mode, str) and after_mode in COMPACT_AFTER_MODES:
        updates["compact_after_tokens_mode"] = after_mode

    for key, attr in (
        ("compactAfterTokensRatio", "compact_after_tokens_ratio"),
        ("vccBudgetRatio", "vcc_budget_ratio"),
    ):
        ratio = _ratio(raw.get(key))
        if ratio is not None:
            updates[attr] = ratio

    for key, attr in (
        ("consolidateWhenIdle", "consolidate_when_idle"),
        ("showWorkerNotifications", "show_worker_notifications"),
        ("passive", "passive"),
        ("debugLog", "debug_log"),
        ("smartKeepTail", "smart_keep_tail"),
        ("summarizeBranches", "summarize_branches"),
    ):
        if isinstance(raw.get(key), bool):
            updates[attr] = raw[key]

    keep_turns = raw.get("vccKeepUserTurns")
    if isinstance(keep_turns, int) and not isinstance(keep_turns, bool) and keep_turns >= 0:
        updates["vcc_keep_user_turns"] = keep_turns

    model = _model_target(raw.get("model"))
    if model is not None:
        updates["model"] = model
    fallback = _model_target(raw.get("fallbackModel"))
    if fallback is not None:
        updates["fallback_model"] = fallback

    worker_models = raw.get("workerModels")
    if isinstance(worker_models, dict):
        parsed = dict(cfg.worker_models)
        for role in ("observer", "reflector", "dropper", "summarizer"):
            target = _model_target(worker_models.get(role))
            if target is not None:
                parsed[role] = target
        updates["worker_models"] = parsed

    for key, attr in (
        ("trackCommands", "track_commands"),
        ("skipCustomTypes", "skip_custom_types"),
        ("skipForProviders", "skip_for_providers"),
    ):
        if isinstance(raw.get(key), list):
            updates[attr] = _string_list(raw.get(key))

    return replace(cfg, **updates) if updates else cfg


def load_config(cwd: str | None = None) -> Config:
    global_path = _agent_dir() / "settings.json"
    project_path = Path(cwd or os.getcwd()).expanduser() / ".pig" / "settings.json"

    cfg = Config()
    cfg = _apply(cfg, _namespaced(global_path))
    cfg = _apply(cfg, _namespaced(project_path))

    passive = _env_passive()
    if passive is not None:
        cfg = replace(cfg, passive=passive)

    auto = _pi_compaction_enabled(project_path)
    if auto is None:
        auto = _pi_compaction_enabled(global_path)
    if auto is not None:
        cfg = replace(cfg, pi_auto_compaction_enabled=auto)
    return cfg


def resolve_compact_after_tokens(cfg: Config, context_window: int | None) -> int:
    if cfg.compact_after_tokens_mode == "ratio" and isinstance(context_window, int) and context_window > 0:
        return max(1, int(context_window * cfg.compact_after_tokens_ratio))
    return cfg.compact_after_tokens


def resolve_compaction_max_retained_tokens(cfg: Config, context_window: int | None) -> int:
    if cfg.compaction_max_retained_tokens is not None and cfg.compaction_max_retained_tokens > 0:
        return cfg.compaction_max_retained_tokens
    if isinstance(context_window, int) and context_window > 0:
        return max(1, int(context_window * COMPACT_RETAINED_CONTEXT_RATIO))
    return COMPACT_RETAINED_FALLBACK_TOKENS


def resolve_compaction_summary_max_tokens(cfg: Config, context_window: int | None) -> int:
    if cfg.compaction_summary_max_tokens is not None and cfg.compaction_summary_max_tokens > 0:
        return cfg.compaction_summary_max_tokens
    if isinstance(context_window, int) and context_window > 0:
        return max(1, int(context_window * COMPACT_SUMMARY_CONTEXT_RATIO))
    return COMPACT_SUMMARY_FALLBACK_TOKENS


def resolve_worker_memory_max_tokens(cfg: Config, context_window: int | None) -> int:
    if cfg.worker_memory_max_tokens is not None and cfg.worker_memory_max_tokens > 0:
        return cfg.worker_memory_max_tokens
    if isinstance(context_window, int) and context_window > 0:
        return max(1, int(context_window * WORKER_MEMORY_CONTEXT_RATIO))
    return WORKER_MEMORY_FALLBACK_TOKENS


def resolve_observer_chunk_max_tokens(cfg: Config, context_window: int | None) -> int:
    if cfg.observer_chunk_max_tokens is not None and cfg.observer_chunk_max_tokens > 0:
        return max(OBSERVER_CHUNK_MIN_TOKENS, cfg.observer_chunk_max_tokens)
    if isinstance(context_window, int) and context_window > 0:
        return max(OBSERVER_CHUNK_MIN_TOKENS, int(context_window * OBSERVER_CHUNK_CONTEXT_RATIO))
    return OBSERVER_CHUNK_FALLBACK_TOKENS
