"""Recall request normalization and action precedence."""
from __future__ import annotations

import json
import re
from typing import Any

from .drill import parse_drill_down

DROPPED_KEY = "_vccDropped"
KNOWN_PARAMS = {"query", "range", "expand", "page", "scope", "mode", "id"}
VALID_SCOPES = {"lineage", "all"}
VALID_MODES = {"hybrid", "touched"}
INDEX_TOKEN_RE = re.compile(r"^#?(\d+)$")
INDEX_LIST_RE = re.compile(r"^\s*#?\d+(\s*[,\s]\s*#?\d+)*\s*$")
RANGE_STRING_RE = re.compile(r"^\[?\s*#?(\d+)\s*(?:(?:-|\.\.|,|to)\s*#?(\d+)\s*)?\]?$", re.IGNORECASE)


def to_index(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else None
    if isinstance(value, str):
        match = INDEX_TOKEN_RE.match(value.strip())
        if match:
            return int(match.group(1))
    return None


def index_list(text: str) -> list[int] | None:
    stripped = text.strip()
    if stripped.startswith("["):
        stripped = stripped[1:]
    if stripped.endswith("]"):
        stripped = stripped[:-1]
    if not INDEX_LIST_RE.match(stripped):
        return None
    return [int(token) for token in re.findall(r"\d+", stripped)]


def normalize_recall_scope(scope: Any) -> str:
    return "all" if isinstance(scope, str) and scope.lower() == "all" else "lineage"


def normalize_recall_mode(mode: Any) -> str:
    if isinstance(mode, str) and mode.lower() in VALID_MODES:
        return mode.lower()
    return "hybrid"


def normalize_tool_params(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    params: dict[str, Any] = dict(raw)
    dropped: list[str] = []

    def drop(key: str, why: str) -> None:
        shown = json.dumps(params.get(key), ensure_ascii=False, default=str)
        dropped.append(f"{key} {shown} ({why})")
        params.pop(key, None)

    for key in list(params.keys()):
        if key not in KNOWN_PARAMS and key != DROPPED_KEY:
            drop(key, "not a recall param")

    if "page" in params and params["page"] is not None:
        page = to_index(params["page"])
        if page is not None and page >= 1:
            params["page"] = page
        else:
            drop("page", "not a page number")
    elif params.get("page") is None:
        params.pop("page", None)

    if "expand" in params and params["expand"] is not None:
        value = params["expand"]
        if isinstance(value, list):
            items = [to_index(item) for item in value]
        elif isinstance(value, str):
            items = index_list(value)
        else:
            single = to_index(value)
            items = [single] if single is not None else None
        if isinstance(items, list) and all(item is not None for item in items):
            params["expand"] = items
        else:
            drop("expand", "not #N indices")
    elif params.get("expand") is None:
        params.pop("expand", None)

    if "range" in params and params["range"] is not None:
        value = params["range"]
        pair: list[int | None] | None
        if isinstance(value, list):
            pair = [to_index(item) for item in value]
        elif isinstance(value, str):
            match = RANGE_STRING_RE.match(value.strip())
            if match:
                first = int(match.group(1))
                second = int(match.group(2)) if match.group(2) is not None else first
                pair = [first, second]
            else:
                pair = None
        else:
            pair = [to_index(value)]
        if pair is not None and len(pair) == 1:
            pair = [pair[0], pair[0]]
        if pair is not None and len(pair) == 2 and all(item is not None for item in pair):
            first, second = pair[0], pair[1]
            assert first is not None and second is not None
            params["range"] = [first, second] if first <= second else [second, first]
        else:
            drop("range", "not [from, to]")
    elif params.get("range") is None:
        params.pop("range", None)

    for key in ("scope", "mode"):
        value = params.get(key)
        if isinstance(value, str):
            params[key] = value.strip().lower()

    if params.get("mode") in VALID_SCOPES and "scope" not in params:
        params["scope"] = params["mode"]
        params.pop("mode", None)
    if "scope" in params and params["scope"] not in VALID_SCOPES:
        drop("scope", "use 'lineage' or 'all'")
    if "mode" in params and params["mode"] not in VALID_MODES:
        drop("mode", "use 'touched' or leave it out")
    if "query" in params and not isinstance(params["query"], str):
        drop("query", "not text")
    if "id" in params:
        if not isinstance(params["id"], str):
            drop("id", "not a memory id string")
        elif not params["id"].strip():
            params.pop("id", None)

    if dropped:
        params[DROPPED_KEY] = dropped
    return params


def parse_recall_scope(text: str) -> dict[str, Any]:
    match = re.search(r"\bscope:(lineage|all)\b", text, re.IGNORECASE)
    scope = normalize_recall_scope(match.group(1) if match else None)
    cleaned = re.sub(r"\bscope:(lineage|all)\b", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return {"scope": scope, "text": cleaned}


def parse_tool_request(params: dict[str, Any]) -> dict[str, Any]:
    scope = normalize_recall_scope(params.get("scope"))
    query = params.get("query") if isinstance(params.get("query"), str) else ""
    stripped_query = query.strip()
    raw_expand = params.get("expand") if isinstance(params.get("expand"), list) else []
    indices: list[int] = []
    for item in raw_expand:
        if item not in indices:
            indices.append(item)
    raw_range = params.get("range") if isinstance(params.get("range"), list) else []
    has_range = len(raw_range) > 0
    page_value = params.get("page") if isinstance(params.get("page"), int) else 1
    flags = {
        "query": bool(stripped_query),
        "expand": len(indices) > 0,
        "range": has_range,
        "page": page_value > 1,
        "touched": normalize_recall_mode(params.get("mode")) == "touched",
        "id": bool(params.get("id")),
    }
    dropped_raw = params.get(DROPPED_KEY)
    dropped = [str(item) for item in dropped_raw] if isinstance(dropped_raw, list) and dropped_raw else None

    def make_request(action: dict[str, Any], uses: list[str]) -> dict[str, Any]:
        ignored = []
        for key, enabled in flags.items():
            if not enabled or key in uses:
                continue
            ignored.append("mode" if key == "touched" else key)
        request: dict[str, Any] = {"scope": scope, "action": action}
        if dropped:
            request["dropped"] = dropped
        if ignored:
            request["ignored"] = ignored
        return request

    target = parse_drill_down(stripped_query) if stripped_query else None
    if target is not None:
        return make_request({"kind": "drill", "target": target}, ["query"])
    if flags["touched"]:
        return make_request({"kind": "touched", "page": params.get("page")}, ["touched", "page"])
    if flags["expand"]:
        return make_request({"kind": "expand", "indices": indices}, ["expand"])
    if has_range:
        page = max(1, int(page_value))
        return make_request({"kind": "range", "range": raw_range, "page": page}, ["range", "page"])
    if stripped_query:
        page = max(1, int(page_value))
        return make_request({"kind": "search", "query": query, "page": page}, ["query", "page"])
    return make_request({"kind": "recent", "query": params.get("query")}, [])
