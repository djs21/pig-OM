"""VCC recall search: safe regex fallback, BM25-lite scoring, snippets, touched."""
from __future__ import annotations

import math
import re
import time
from typing import Any

from om_kernel.entries import text_of
from om_kernel.text import clip

from om_slices.vcc.content import (
    extract_paths,
    extract_tool_call_args_text,
    extract_tool_call_text,
    is_content_bearing,
    tool_calls_of,
)

from .index import RECALL_TOOL_NAMES

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "of", "in", "to", "for",
    "with", "on", "at", "from", "by", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "out", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same",
    "so", "than", "too", "very", "just", "about", "it", "its", "that",
    "this", "what", "which", "who", "whom", "these", "those",
}
BM25_K = 1.2
BM25_B = 0.75
BM25_RELATIVE_FLOOR = 0.2
SEARCH_RESULT_CAP = 50
SEARCH_BUDGET_MS = 3000
TOOL_ARGS_BUDGET = 2000
BASE64_RUN_RE = re.compile(r"[A-Za-z0-9+/=]{1000,}")
SNIPPET_LINE_CHARS = 300
EMPTY_SEARCH = {"hits": [], "total_before_cap": 0, "truncated": False}


def _escape_regex(text: str) -> str:
    return re.escape(text)


def _quantifier_at(pattern: str, index: int) -> tuple[int, bool]:
    if index >= len(pattern):
        return 0, False
    char = pattern[index]
    if char in "+*":
        return 1, True
    if char == "{":
        end = pattern.find("}", index)
        body = "" if end == -1 else pattern[index + 1 : end]
        if re.fullmatch(r"\d+(,\d*)?", body):
            return end - index + 1, body.endswith(",")
    return 0, False


def has_nested_quantifier(pattern: str) -> bool:
    groups: list[bool] = []
    in_class = False
    i = 0
    while i < len(pattern):
        char = pattern[i]
        if char == "\\":
            i += 2
            continue
        if in_class:
            if char == "]":
                in_class = False
            i += 1
            continue
        if char == "[":
            in_class = True
            i += 1
            continue
        if char == "(":
            groups.append(False)
            i += 1
            continue
        if char == ")":
            inner = groups.pop() if groups else False
            q_len, unbounded = _quantifier_at(pattern, i + 1)
            if inner and unbounded:
                return True
            if groups:
                groups[-1] = groups[-1] or inner or unbounded
            i += 1 + q_len
            continue
        q_len, unbounded = _quantifier_at(pattern, i)
        if unbounded and groups:
            groups[-1] = True
            i += q_len
            continue
        i += 1
    return False


def safe_regex(pattern: str) -> re.Pattern[str]:
    if has_nested_quantifier(pattern):
        return re.compile(_escape_regex(pattern), re.IGNORECASE)
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return re.compile(_escape_regex(pattern), re.IGNORECASE)


def looks_like_regex(query: str) -> bool:
    return bool(re.search(r"[|*+?{}()\[\]\\^$.]", query))


def query_terms(query: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for token in query.split():
        if token not in seen:
            seen.add(token)
            terms.append(token)
    return terms


def filter_stopwords(terms: list[str]) -> list[str]:
    meaningful = [term for term in terms if term.lower() not in STOPWORDS and len(term) > 1]
    return meaningful or terms


def compile_terms(terms: list[str]) -> list[dict[str, Any]]:
    compiled = []
    for term in terms:
        safe = safe_regex(term)
        compiled.append((term, safe))
    return [{"term": term, "re": pattern} for term, pattern in compiled]


def term_freq(text: str, term: dict[str, Any]) -> int:
    return len(term["re"].findall(text))


def _looks_encoded(run: str) -> bool:
    digits = sum(1 for char in run if "0" <= char <= "9")
    upper = sum(1 for char in run if "A" <= char <= "Z")
    lower = sum(1 for char in run if "a" <= char <= "z")
    size = len(run)
    return digits >= size * 0.05 and upper >= size * 0.15 and lower >= size * 0.15


def _searchable_text(message: dict[str, Any] | None, entry: dict[str, Any]) -> str:
    text = _full_text(message) if isinstance(message, dict) else entry.get("summary", "")
    return BASE64_RUN_RE.sub(lambda match: "…" if _looks_encoded(match.group(0)) else match.group(0), text)


def _tool_call_args_text(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "toolCall":
            continue
        name = str(part.get("name") or "").lower()
        if name in RECALL_TOOL_NAMES:
            continue
        text = extract_tool_call_args_text(part.get("arguments"))
        if text:
            parts.append(text)
    raw = "\n".join(parts)
    return clip(raw, TOOL_ARGS_BUDGET)


def _full_text(message: dict[str, Any]) -> str:
    role = message.get("role")
    if role == "bashExecution":
        return f"{message.get('command') or ''} {message.get('output') or ''}"
    if role == "toolResult" and str(message.get("toolName") or "").lower() in RECALL_TOOL_NAMES:
        return ""
    text = text_of(message.get("content"))
    args_text = _tool_call_args_text(message.get("content"))
    return f"{text}\n{args_text}" if args_text else text


def _clip_line(line: str, at: int) -> str:
    if len(line) <= SNIPPET_LINE_CHARS:
        return line
    start = max(0, min(at - SNIPPET_LINE_CHARS // 2, len(line) - SNIPPET_LINE_CHARS))
    end = start + SNIPPET_LINE_CHARS
    return f"{'…' if start > 0 else ''}{line[start:end]}{'…' if end < len(line) else ''}"


def line_snippet(text: str, regex: re.Pattern[str], context_lines: int = 2) -> str | None:
    lines = text.split("\n")
    match_idx = -1
    match_at = 0
    for index, line in enumerate(lines):
        match = regex.search(line)
        if match:
            match_idx = index
            match_at = match.start()
            break
    if match_idx == -1:
        return None
    start = max(0, match_idx - context_lines)
    end = min(len(lines), match_idx + context_lines + 1)
    slice_lines = [
        _clip_line(line, match_at if start + offset == match_idx else 0)
        for offset, line in enumerate(lines[start:end])
    ]
    parts: list[str] = []
    if start > 0:
        parts.append(f"...({start} lines above)")
    parts.extend(slice_lines)
    if end < len(lines):
        parts.append(f"...({len(lines) - end} lines below)")
    return "\n".join(parts)


def _snippet_regex(terms: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(safe_regex(term).pattern for term in terms), re.IGNORECASE)


def _apply_relative_floor(scored: list[dict[str, Any]], floor: float) -> list[dict[str, Any]]:
    if not scored:
        return scored
    top = scored[0]["score"]
    if top <= 0:
        return scored
    return [item for item in scored if item["score"] >= top * floor]


def _cap_hits(hits: list[dict[str, Any]], cap: int) -> dict[str, Any]:
    total = len(hits)
    capped = hits[:cap] if total > cap else hits
    return {"hits": capped, "total_before_cap": total, "truncated": len(capped) < total}


def _make_budget(budget_ms: int):
    deadline = time.monotonic() + budget_ms / 1000.0

    def check() -> None:
        if time.monotonic() > deadline:
            raise RuntimeError(
                f"Search aborted: query exceeded {budget_ms}ms. Use fewer or more specific words; "
                "for a regex, avoid nested quantifiers such as (a+)+."
            )
    return check


def search_entries_detailed(
    entries: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    query: str | None = None,
    *,
    relative_floor: float = BM25_RELATIVE_FLOOR,
    cap: int = SEARCH_RESULT_CAP,
    budget_ms: int = SEARCH_BUDGET_MS,
) -> dict[str, Any]:
    if not query or not query.strip():
        return {"hits": list(entries), "total_before_cap": len(entries), "truncated": False}
    raw_query = query.strip()
    check = _make_budget(budget_ms)

    if looks_like_regex(raw_query):
        regex = safe_regex(raw_query)
        hits: list[dict[str, Any]] = []
        for index, entry in enumerate(entries):
            check()
            message = messages[index] if index < len(messages) else None
            text = _searchable_text(message, entry)
            files = " ".join(entry.get("files") or [])
            hay = f"{entry.get('role', '')} {text} {files}"
            if regex.search(hay):
                hit = dict(entry)
                hit["snippet"] = line_snippet(text, regex)
                hit["matchCount"] = 1
                hits.append(hit)
        if hits:
            return _cap_hits(hits, cap)

    raw_terms = query_terms(raw_query)
    terms = filter_stopwords(raw_terms)
    snip_re = _snippet_regex(terms)
    docs: list[str] = []
    texts: list[str] = []
    for index, entry in enumerate(entries):
        message = messages[index] if index < len(messages) else None
        text = _searchable_text(message, entry)
        texts.append(text)
        files = " ".join(entry.get("files") or [])
        docs.append(f"{entry.get('role', '')} {text} {files}")

    compiled = compile_terms(terms)
    doc_lens = [len(doc.split()) for doc in docs]
    in_stats = [not bool(entry.get("attached")) for entry in entries]
    df: dict[str, int] = {}
    matched: list[list[dict[str, Any]]] = []
    n_docs = 0
    total_len = 0
    for index, doc in enumerate(docs):
        check()
        if in_stats[index]:
            n_docs += 1
            total_len += doc_lens[index]
        here = []
        for term in compiled:
            if term["re"].search(doc):
                if in_stats[index]:
                    df[term["term"]] = df.get(term["term"], 0) + 1
                here.append(term)
        matched.append(here)
    avg_dl = total_len / max(n_docs, 1)
    scored: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        check()
        here = matched[index]
        if not here:
            continue
        doc = docs[index]
        doc_len = doc_lens[index]
        score = 0.0
        for term in here:
            tf = term_freq(doc, term)
            if tf == 0:
                continue
            doc_freq = df.get(term["term"], 0)
            idf = math.log((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1)
            tf_norm = (tf * (BM25_K + 1)) / (tf + BM25_K * (1 - BM25_B + BM25_B * doc_len / avg_dl))
            score += idf * tf_norm
        hit = dict(entry)
        hit["snippet"] = line_snippet(texts[index], snip_re)
        hit["matchCount"] = len(here)
        scored.append({"hit": hit, "score": score})
    scored.sort(key=lambda item: item["score"], reverse=True)
    effective_count = len({term.lower() for term in terms})
    floored = _apply_relative_floor(scored, relative_floor) if effective_count >= 2 else scored
    return _cap_hits([item["hit"] for item in floored], cap)


def search_entries(entries: list[dict[str, Any]], messages: list[dict[str, Any]], query: str | None = None) -> list[dict[str, Any]]:
    return search_entries_detailed(entries, messages, query)["hits"]


def get_file_indicators(message: dict[str, Any]) -> list[dict[str, Any]]:
    indicators: list[dict[str, Any]] = []
    for call in tool_calls_of(message):
        args = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
        drillable = is_content_bearing(args)
        if not drillable and not (isinstance(args.get("code"), str) and isinstance(args.get("paths"), list)):
            continue
        total_text = extract_tool_call_text(args)
        line_count = len([line for line in total_text.split("\n") if line.strip()])
        for path in extract_paths(args):
            indicators.append({
                "toolName": call.get("name") or "",
                "path": path,
                "lineCount": line_count,
                "drillable": drillable,
            })
    return indicators


def get_touched_files(messages: list[dict[str, Any]], rendered: list[dict[str, Any]]) -> list[dict[str, Any]]:
    touched: dict[str, dict[str, Any]] = {}
    for index, message in enumerate(messages):
        for indicator in get_file_indicators(message):
            rendered_index = rendered[index]["index"] if index < len(rendered) else index
            item = touched.setdefault(indicator["path"], {"path": indicator["path"], "entries": []})
            entry: dict[str, Any] = {"index": rendered_index, "toolName": indicator["toolName"]}
            if not indicator["drillable"]:
                entry["drillable"] = False
            item["entries"].append(entry)
    return list(touched.values())
