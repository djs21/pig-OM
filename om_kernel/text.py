"""Small shared text utilities: ids, token estimates, timestamps, clipping."""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from typing import Any


def hash_id(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", "replace")).hexdigest()[:12]


def estimate_string_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def observation_line_token_count(observation: dict[str, Any]) -> int:
    line = f"[{observation['id']}] {observation['timestamp']} [{observation['relevance']}] {observation['content']}"
    return estimate_string_tokens(line)


def message_content_chars(content: Any) -> int:
    if isinstance(content, str):
        return len(content)
    if not isinstance(content, list):
        return 0
    total = 0
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind == "text":
            total += len(part.get("text") or "") if isinstance(part.get("text"), str) else 0
        elif kind == "thinking":
            total += len(part.get("thinking") or "") if isinstance(part.get("thinking"), str) else 0
        elif kind == "toolCall":
            args = part.get("arguments", part.get("input"))
            if isinstance(args, str):
                arg_len = len(args)
            else:
                try:
                    arg_len = len(json.dumps(args or {}, ensure_ascii=False))
                except Exception:
                    arg_len = 0
            total += len(part.get("name") or "") + arg_len
        elif kind == "toolResult":
            inner = part.get("content")
            if isinstance(inner, str):
                total += len(inner)
            else:
                try:
                    total += len(json.dumps(inner, ensure_ascii=False))
                except Exception:
                    pass
        elif kind == "image":
            total += 4800
        elif isinstance(part.get("text"), str):
            total += len(part["text"])
    return total


def estimate_message_content_tokens(content: Any, chars_per_token: float = 4.0) -> int:
    return math.ceil(message_content_chars(content) / max(chars_per_token, 0.1))


def estimate_message_tokens(message: Any) -> int:
    if not isinstance(message, dict):
        return 0
    total = estimate_message_content_tokens(message.get("content"))
    if isinstance(message.get("summary"), str):
        total += estimate_string_tokens(message["summary"])
    return total


def estimate_entry_tokens(entry: dict[str, Any]) -> int:
    kind = entry.get("type")
    if kind == "message" and isinstance(entry.get("message"), dict):
        return estimate_message_tokens(entry["message"])
    if kind == "custom_message":
        content = entry.get("content")
        if isinstance(content, str):
            return estimate_string_tokens(content)
        if isinstance(content, list):
            return sum(estimate_string_tokens(b.get("text") or "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    if kind == "branch_summary" and isinstance(entry.get("summary"), str):
        return estimate_string_tokens(entry["summary"])
    return 0


def _parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        if isinstance(value, (int, float)):
            seconds = value / 1000.0 if value > 1e11 else float(value)
            return datetime.fromtimestamp(seconds)
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone()
            return parsed
    except Exception:
        return None
    return None


def fmt_local(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


def format_timestamp(value: Any) -> str:
    parsed = _parse_dt(value)
    return fmt_local(parsed) if parsed else "????-??-?? ??:??"


def format_recall_timestamp(*values: Any) -> str:
    for value in values:
        parsed = _parse_dt(value)
        if parsed is not None:
            return fmt_local(parsed)
    return "Unknown time"


def now_timestamp() -> str:
    return fmt_local(datetime.now())


def timestamp_ms(value: Any) -> float:
    parsed = _parse_dt(value)
    return parsed.timestamp() * 1000.0 if parsed else float("inf")


def clip(text: str, max_chars: int = 200) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    end = cut if cut > max_chars * 0.6 else max_chars
    return text[:end]


def clip_sentence(text: str, max_chars: int = 200) -> str:
    if len(text) <= max_chars:
        return text
    window = text[:max_chars]
    matches = list(re.finditer(r"[.!?](?:\s|$)", window))
    if matches:
        end = matches[-1].start() + 1
        if end >= max_chars * 0.5:
            return text[:end]
    return clip(text, max_chars)


def first_line(text: str, max_chars: int = 200) -> str:
    return clip((text.split("\n") or [""])[0], max_chars)


def truncate_record_content(content: str, max_chars: int = 10_000) -> str:
    if len(content) <= max_chars:
        return content
    dropped = len(content) - max_chars
    return f"{content[:max_chars]} … [truncated {dropped} chars]"


def safe_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return ""


def word_count(text: str) -> int:
    return len(re.findall(r"[^\W_]+", text, re.UNICODE))


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ANSI_RE.sub("", text)
    return _CTRL_RE.sub("", text)
