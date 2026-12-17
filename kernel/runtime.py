"""Per-extension runtime state, model resolution and helpers."""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from typing import Any

import pig_sdk

from .settings import Config, ModelTarget, load_config
from .text import now_timestamp

MAX_NOTIFY_ERROR_CHARS = 200


@dataclass
class ResolvedModel:
    model: dict[str, Any]
    thinking: str | None = None
    fallback_used: bool = False
    primary_failure: str | None = None

    @property
    def label(self) -> str:
        return f"{self.model.get('provider', '?')}/{self.model.get('id', '?')}"


def format_notify_error(message: str) -> str:
    flat = " ".join(str(message).split())
    return flat[:MAX_NOTIFY_ERROR_CHARS] + "…" if len(flat) > MAX_NOTIFY_ERROR_CHARS else flat


def safe_has_ui(ctx: Any) -> bool:
    try:
        return bool(ctx.has_ui())
    except Exception:
        return False


def notify(ctx: Any, message: str, level: str = "info") -> None:
    if not safe_has_ui(ctx):
        return
    try:
        ctx.notify(message, level)
    except Exception:
        pass


def debug_log(cfg: Config, event: str, data: dict[str, Any] | None = None) -> None:
    if not cfg.debug_log:
        return
    try:
        record = {"time": now_timestamp(), "event": event, **(data or {})}
        with open("/tmp/observational-memory-debug.log", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:
        pass


def detached_ctx(ext: Any) -> Any:
    return pig_sdk.Context(ext)


class Runtime:
    def __init__(self, ext: Any):
        self.ext = ext
        self.config: Config = Config()
        self.consolidation_in_flight = False
        self.consolidation_phase: str | None = None
        self.consolidation_abort = threading.Event()
        self.consolidation_thread: threading.Thread | None = None
        self.compact_in_flight = False
        self.compact_hook_in_flight = False
        self.resolve_failure_notified = False
        self.last_observer_error: str | None = None
        self.last_reflector_error: str | None = None
        self.last_dropper_error: str | None = None
        self.observer_empty_backoff: dict[str, Any] | None = None
        self.pending_followup_prompt: str | None = None
        self.last_compaction_stats: dict[str, Any] | None = None
        self.shutdown = threading.Event()

    # -- config ----------------------------------------------------------------------------
    def ensure_config(self, cwd: str | None) -> Config:
        self.config = load_config(cwd)
        return self.config

    # -- model resolution ------------------------------------------------------------------
    def resolve_role_model(self, ctx: Any, role: str) -> tuple[ResolvedModel | None, str]:
        cfg = self.config
        target = cfg.worker_models.get(role) or cfg.model
        fallback_used = False
        primary_failure: str | None = None
        model: dict[str, Any] | None = None

        if target is not None:
            model = self._lookup_model(ctx, target)
            if model is None:
                msg = f"configured model {target.provider}/{target.id} not found"
                notify(ctx, f"Observational memory: {msg}, using session model", "warning")
                primary_failure = msg
        if model is None:
            model = self._session_model(ctx)
        if model is None:
            return None, "no model available (session has no model and no observational-memory model configured)"

        thinking = target.thinking if target else None
        if not thinking and cfg.model is not None:
            thinking = cfg.model.thinking
        return ResolvedModel(model=model, thinking=thinking or "low", fallback_used=fallback_used, primary_failure=primary_failure), ""

    def resolve_fallback_model(self, ctx: Any, role: str | None = None) -> tuple[ResolvedModel | None, str]:
        target = self.config.fallback_model
        if target is None:
            return None, "no fallback model configured"
        model = self._lookup_model(ctx, target)
        if model is None:
            return None, f"fallback model {target.provider}/{target.id} not found"
        primary_target = (self.config.worker_models.get(role) if role else None) or self.config.model
        configured_primary = self._lookup_model(ctx, primary_target) if primary_target else None
        effective_primary = configured_primary or self._session_model(ctx)
        if effective_primary is not None and (
            effective_primary.get("provider") == target.provider and effective_primary.get("id") == target.id
        ):
            return None, f"fallback model {target.provider}/{target.id} is identical to the effective primary model"
        thinking = target.thinking or (self.config.model.thinking if self.config.model else None) or "low"
        return ResolvedModel(model=model, thinking=thinking, fallback_used=False), ""

    def _lookup_model(self, ctx: Any, target: ModelTarget) -> dict[str, Any] | None:
        try:
            found = ctx.model_registry.find(target.provider, target.id)
            return found if isinstance(found, dict) else None
        except Exception:
            return None

    def _session_model(self, ctx: Any) -> dict[str, Any] | None:
        try:
            info = ctx.get_model_info()
            if isinstance(info, dict) and info.get("id"):
                return info
        except Exception:
            pass
        try:
            info = ctx.model
            return info if isinstance(info, dict) else None
        except Exception:
            return None

    def worker_thinking(self, res: ResolvedModel, role: str) -> str | None:
        cfg = self.config
        target = cfg.worker_models.get(role) or cfg.model
        if target is not None and target.thinking:
            return target.thinking
        if res.fallback_used and cfg.fallback_model and cfg.fallback_model.thinking:
            return cfg.fallback_model.thinking
        if cfg.model and cfg.model.thinking:
            return cfg.model.thinking
        return res.thinking or "low"

    # -- notifications / errors ------------------------------------------------------------
    def notify_worker(self, ctx: Any, message: str, level: str = "info") -> None:
        if self.config.show_worker_notifications:
            notify(ctx, message, level)

    def record_stage_error(self, ctx: Any, phase: str, error: Any) -> str:
        message = str(error)
        if phase == "observer":
            self.last_observer_error = message
        elif phase == "reflector":
            self.last_reflector_error = message
        elif phase == "dropper":
            self.last_dropper_error = message
        notify(ctx, f"Observational memory: {phase} failed: {format_notify_error(message)}", "warning")
        return message

    # -- background consolidation ----------------------------------------------------------
    def abort_consolidation(self) -> bool:
        if not self.consolidation_in_flight:
            return False
        self.consolidation_abort.set()
        return True

    def launch_consolidation(self, ctx: Any, work: Any) -> threading.Thread:
        self.consolidation_in_flight = True
        self.consolidation_phase = None
        self.consolidation_abort = threading.Event()
        self.last_observer_error = None
        self.last_reflector_error = None
        self.last_dropper_error = None
        abort_event = self.consolidation_abort

        def runner() -> None:
            error_message: str | None = None
            try:
                work(abort_event)
            except Exception as exc:
                error_message = str(exc)
                notify(ctx, f"Observational memory: consolidation failed: {format_notify_error(error_message)}", "warning")
            finally:
                self.consolidation_in_flight = False
                self.consolidation_phase = None
                self.consolidation_thread = None
                if error_message:
                    debug_log(self.config, "consolidation.failed", {"error": error_message})

        thread = threading.Thread(target=runner, name="om-consolidation", daemon=True)
        self.consolidation_thread = thread
        thread.start()
        return thread

    # -- misc ------------------------------------------------------------------------------
    def session_metadata(self, ctx: Any) -> dict[str, str]:
        result: dict[str, str] = {}
        try:
            sid = ctx.session_manager.get_session_id()
            if isinstance(sid, str):
                result["sessionId"] = sid
        except Exception:
            pass
        try:
            path = ctx.session_manager.get_session_file()
            if isinstance(path, str):
                result["sessionFile"] = path
        except Exception:
            pass
        return result

    def context_window(self, ctx: Any) -> int | None:
        try:
            info = ctx.get_model_info()
            window = info.get("contextWindow") if isinstance(info, dict) else None
            return int(window) if isinstance(window, int) and window > 0 else None
        except Exception:
            return None

    def provider_id(self, ctx: Any) -> str | None:
        try:
            info = ctx.get_model_info()
            if isinstance(info, dict) and isinstance(info.get("provider"), str):
                return info["provider"]
        except Exception:
            pass
        return None
