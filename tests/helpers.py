"""Shared synthetic PiG context/session fixtures for offline tests."""
from __future__ import annotations

import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
try:
    import pig_sdk  # noqa: F401
except Exception:
    for candidate in glob.glob(os.path.expanduser("~/.pig/state/pigsdk/sdk-py-*")):
        if candidate not in sys.path:
            sys.path.insert(0, candidate)

from om_kernel.runtime import Runtime  # noqa: E402
from om_kernel.settings import Config  # noqa: E402


class FakeSM:
    def __init__(self, entries):
        self._entries = entries

    def get_cwd(self):
        return "/tmp/proj"

    def get_entries(self):
        return list(self._entries)

    def get_branch(self):
        return list(self._entries)

    def get_session_id(self):
        return "test-session"

    def get_session_file(self):
        return None


class FakeCtx:
    def __init__(self, entries=None, branch=None, *, ui=True, idle=True, usage=None, model_window=256000):
        self.entries = list(entries or [])
        self.branch = list(branch) if branch is not None else list(self.entries)
        self.ui = ui
        self.idle = idle
        self.usage = usage
        self.model_window = model_window
        self.cwd = "/tmp/proj"
        self.notifications = []
        self.copied = []
        self.compact_calls = []
        self.sent_user_messages = []
        self.copy_fail = False
        self.compact_error = None
        self.session_manager = FakeSM(self.entries)

    def get_entries(self):
        return list(self.entries)

    def get_branch(self):
        return list(self.branch)

    def has_ui(self):
        return self.ui

    def notify(self, message, level="info"):
        self.notifications.append((level, message))

    def copy_to_clipboard(self, text):
        if self.copy_fail:
            raise RuntimeError("no clipboard")
        self.copied.append(text)

    def is_idle(self):
        return self.idle

    def is_cancelled(self):
        return False

    def get_context_usage(self):
        return self.usage

    def get_model_info(self):
        return {"provider": "miayam", "id": "main", "contextWindow": self.model_window}

    def compact(self, **kwargs):
        if self.compact_error:
            raise self.compact_error
        self.compact_calls.append(kwargs)

    def send_user_message(self, prompt):
        self.sent_user_messages.append(prompt)


class FakeRuntime(Runtime):
    def __init__(self, cfg=None):
        super().__init__(FakeExt())
        self.config = cfg or Config()
        self.ensure_calls = 0

    def ensure_config(self, cwd):
        self.ensure_calls += 1
        return self.config


class FakeExt:
    def __init__(self):
        self.handlers = {}
        self.tools = []
        self.commands = {}

    def on_event(self, event, handler):
        self.handlers.setdefault(event, []).append(handler)
        return lambda: None

    def tool(self, *args, **kwargs):
        self.tools.append((args, kwargs))

    def command(self, name, description, handler, **kwargs):
        self.commands[name] = (description, handler)


def user(eid, text, parent=None):
    return {
        "type": "message",
        "id": eid,
        "parentId": parent,
        "message": {"role": "user", "content": [{"type": "text", "text": text}], "timestamp": 1700000000000},
    }


def assistant(eid, text, calls=None, parent=None):
    parts = [{"type": "text", "text": text}] if text else []
    for index, (name, args) in enumerate(calls or []):
        parts.append({"type": "toolCall", "id": f"call_{eid}_{index}", "name": name, "arguments": args})
    return {
        "type": "message",
        "id": eid,
        "parentId": parent,
        "message": {"role": "assistant", "content": parts, "timestamp": 1700000000000},
    }


def tool_result(eid, call_id, name, text, parent=None, nested=None):
    message = {
        "role": "toolResult",
        "toolCallId": call_id,
        "toolName": name,
        "content": [{"type": "text", "text": text}],
        "timestamp": 1700000000000,
    }
    if nested is not None:
        message["nestedCalls"] = nested
    return {"type": "message", "id": eid, "parentId": parent, "message": message}
