"""Shell/heredoc helpers shared by VCC brief and extractors."""
from __future__ import annotations

import re

HEREDOC_OPEN_RE = re.compile(r"""(?<![\w)])<<-?\s*["']?([A-Za-z_]\w*)["']?""")
FILEWRITER_HEREDOC_RE = re.compile(r"(?:^|[|&;]\s*)(?:cat|tee|dd)\b")
SHELL_ON_LINE_RE = re.compile(r"(?:^|[\s;&|(/])(?:bash|sh|zsh|dash|ksh|ssh)(?:\s|$)")
BODY_NOISE_RE = re.compile(
    r"^(?:import\s|from\s+\S+\s+import|require\(|const\s+\w+\s*=\s*require|#|//|\"\"\"|'''|\"use strict\"|use\s+strict|<\?php)"
)
TRIVIAL_LINE_RE = re.compile(
    r"^(?:set\s+[-+]|cd\s+\S+$|export\s+\w+=|(?:source|\.)\s+\S+|pwd$|true$|:$|#)"
)
PIPE_TAIL_RE = re.compile(
    r"\s*\|\s*(?:head|tail|sort|wc|column|tr|cut|awk|uniq|python3|node|bun)(?:\s[^|]*)?$"
)


def heredoc_close_index(lines: list[str], index: int) -> int:
    match = HEREDOC_OPEN_RE.search(lines[index])
    if not match:
        return -1
    term = match.group(1)
    for later in range(index + 1, len(lines)):
        if lines[later].strip() == term:
            return later
    return -1


def in_heredoc_data(command: str):
    lines = command.split("\n")
    offsets: list[int] = []
    at = 0
    for line in lines:
        offsets.append(at)
        at += len(line) + 1
    ranges: list[tuple[int, int]] = []
    index = 0
    while index < len(lines):
        close = heredoc_close_index(lines, index)
        if close >= 0 and not SHELL_ON_LINE_RE.search(lines[index]):
            ranges.append((offsets[index + 1], offsets[close]))
            index = close
        index += 1

    def is_data(pos: int) -> bool:
        return any(start <= pos < end for start, end in ranges)

    return is_data


def clip_preview(text: str, cap: int) -> str:
    return text if len(text) <= cap else text[: cap - 1] + "…"


def strip_cd_prefix(line: str) -> str:
    return re.sub(r"^cd\s+\S+\s*&&\s*", "", line).strip()


def strip_pipe_tail(line: str) -> str:
    current = line
    for _ in range(3):
        stripped = PIPE_TAIL_RE.sub("", current)
        if stripped == current:
            break
        current = stripped
    return current.strip()


def compress_bash(raw: str) -> str:
    """Semantic compression of a bash command for the brief transcript."""
    raw_lines = raw.split("\n")
    without_bodies: list[str] = []
    index = 0
    while index < len(raw_lines):
        line = raw_lines[index]
        without_bodies.append(line)
        close = heredoc_close_index(raw_lines, index)
        if close == -1:
            index += 1
            continue
        want_preview = not FILEWRITER_HEREDOC_RE.search(line)
        preview = ""
        if want_preview:
            for later in range(index + 1, close):
                trimmed = raw_lines[later].strip()
                if trimmed and not BODY_NOISE_RE.search(trimmed):
                    preview = trimmed
                    break
        if preview:
            without_bodies[-1] = f"{line.strip()} {clip_preview(preview, 80)}"
        index = close + 1

    lines = [line.strip() for line in without_bodies if line.strip()]
    if not lines:
        return raw.strip()
    meaningful = []
    for line in lines:
        if TRIVIAL_LINE_RE.search(line):
            continue
        cleaned = strip_pipe_tail(strip_cd_prefix(line))
        if cleaned:
            meaningful.append(cleaned)
    chosen = meaningful if meaningful else [strip_pipe_tail(strip_cd_prefix(lines[0]))]
    chosen = [line for line in chosen if line]
    command = "; ".join(chosen)
    if len(command) > 240:
        return command[:237] + "..."
    return command


def is_trivial_only_bash(raw: str) -> bool:
    trivial = re.compile(
        r"^(?:set\s+[-+]|cd(?:\s+\S+)?$|export\s+\w+=|(?:source|\.)\s+\S+|pwd$|true$|:$|#|ls(?:\s|$)|echo\b|clear$|sleep\b)"
    )
    lines = raw.split("\n")
    kept: list[str] = []
    index = 0
    while index < len(lines):
        kept.append(lines[index])
        close = heredoc_close_index(lines, index)
        if close != -1:
            index = close + 1
        else:
            index += 1
    meaningful = [line.strip() for line in kept if line.strip() and not trivial.search(line.strip())]
    return len(meaningful) == 0
