"""Text adapters for the v10 corpus build: plain prose, chat SFT, and agent traces.

Why this module exists
----------------------
The v9 builder read only the ``text``/``content`` fields.  That silently dropped
``messages`` chat rows (curated ``en``/``mixed``) and treated 11.66GB of agent
trajectories as unusable because 99.4% of them carry ``【系统】``/``【工具结果】``
scaffolding.  The adapters below turn those schemas into clean, role-labelled
transcripts:

- chat: drop ``system``/``developer``/``tool`` turns, label ``user``/``assistant``, and
  repair double-serialized ``\\n`` escapes in prose (never in backtick-bearing docs);
- agent: drop the (single, duplicated) Codex system prompt, keep user/assistant turns,
  strip line-number gutters from tool output, drop pure test-log output, and truncate
  tool output at a line boundary instead of cutting the document.

``split_structured_text`` then packs transcripts into ``max_chars`` chunks while keeping
agent turn headers and fenced code blocks intact; oversized blocks fall back to the
paragraph/sentence splitter from :mod:`scripts.training.build_v9_curriculum_zh_bin`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from scripts.training.build_v9_curriculum_zh_bin import split_text_into_chunks

CHAT_ROLE_LABELS = {"user": "用户", "assistant": "助手"}
CHAT_DROP_ROLES = {
    "system",
    "developer",
    "tool",
    "function",
    "tool_call",
    "tool_result",
    "observation",
}

AGENT_SECTION_NAMES = ("系统", "用户", "助手", "工具调用", "工具结果", "续·承接上文")
_AGENT_SECTION_RE = re.compile(
    r"(?m)^【(" + "|".join(re.escape(name) for name in AGENT_SECTION_NAMES) + r")】[ \t]*"
)
_AGENT_SECTION_SPLIT_RE = re.compile(
    r"(?m)(?=^【(?:" + "|".join(re.escape(name) for name in AGENT_SECTION_NAMES) + r")】)"
)
_CONTINUATION = "续·承接上文"
_TRUNCATION_MARKER = "［工具输出已截断］"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# Double-serialized transcripts carry literal ``\n``/``\t`` escapes inside prose.  Only a
# single (unescaped) backslash is rewritten, and never in documents containing backticks,
# where the escape may be code or a teaching example.
_LITERAL_ESCAPE_RE = re.compile(r"(?<!\\)\\([nrt])")
_ESCAPE_MAP = {"n": "\n", "r": "\r", "t": "\t"}
_LINE_GUTTER_RE = re.compile(r"^\s{0,8}\d{1,6}\|")
_LOG_LINE_RE = re.compile(
    r"(?:^=+ .* =+$"
    r"|\b\d+ passed\b|\bPASSED\b|\bFAILED\b|\bSKIPPED\b|\bXFAIL\b"
    r"|\bcollected \d+"
    r"|^\s*\d{1,3}%\|)"
)
_BOILERPLATE_LINE_RE = re.compile(r"^(?:作者|来源|出处)\s*[：:].*$")
_FENCE_RE = re.compile(r"^\s{0,3}```")


@dataclass(frozen=True)
class AdaptedDoc:
    """One adapted document plus the bookkeeping needed by build statistics."""

    text: str
    kind: str
    script: str = ""
    chars_in: int = 0
    stats: dict[str, int] | None = None


def detect_script(text: str, *, sample_chars: int = 2048, zh_ratio: float = 0.30) -> str:
    """Classify by script, ignoring the (unreliable) ``lang`` metadata.

    Math/LaTeX-heavy Chinese Q&A can have few CJK characters and lands in ``other``;
    callers routing chat data treat ``other`` as Chinese (``script != "en"``).
    """
    sample = text[:sample_chars]
    cjk = 0
    alpha = 0
    for ch in sample:
        if "\u3400" <= ch <= "\u4dbf" or "\u4e00" <= ch <= "\u9fff":
            cjk += 1
        elif ch.isascii() and ch.isalpha():
            alpha += 1
    letters = cjk + alpha
    if letters == 0:
        return "other"
    if cjk / letters >= zh_ratio:
        return "zh"
    if alpha / letters >= 0.95:
        return "en"
    return "other"


def normalize_text(raw: str) -> str:
    """Normalize line endings/blank runs without the v9 literal ``\\n`` rewrite.

    The v9 helper replaced literal ``"\\n"`` sequences with newlines, which corrupts
    code payloads.  JSON parsing already unescapes real newlines, so v10 only normalizes
    CRLF/CR, drops leading boilerplate lines, and collapses blank runs.
    """
    txt = raw.replace("\x00", "").replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in txt.split("\n")]
    while lines and (not lines[0].strip() or _BOILERPLATE_LINE_RE.match(lines[0].strip())):
        lines.pop(0)
    out: list[str] = []
    blank = False
    for line in lines:
        if line.strip():
            out.append(line)
            blank = False
        elif out and not blank:
            out.append("")
            blank = True
    return "\n".join(out).strip()


def unescape_literal_escapes(text: str) -> tuple[str, int]:
    """Turn double-serialized ``\\n``/``\\t`` escapes back into whitespace.

    Returns the rewritten text and the number of escapes replaced.  Documents that
    contain backticks are left untouched (the escape may be code or a teaching example).
    """
    if "`" in text:
        return text, 0
    count = len(_LITERAL_ESCAPE_RE.findall(text))
    if not count:
        return text, 0
    return _LITERAL_ESCAPE_RE.sub(lambda m: _ESCAPE_MAP[m.group(1)], text), count


def message_content_to_text(content: Any) -> str:
    """Flatten an OpenAI-style message ``content`` value into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(part.get("content"), str):
                    parts.append(part["content"])
        return "\n".join(parts)
    return ""


def _chat_transcript(messages: list[Any]) -> tuple[str, str, int, int]:
    parts: list[str] = []
    raw_parts: list[str] = []
    dropped_chars = 0
    unescaped = 0
    for message in messages:
        if isinstance(message, str):
            role, content = "user", message
        elif isinstance(message, dict):
            role = str(message.get("role", "")).strip().lower()
            content = message_content_to_text(message.get("content"))
        else:
            continue
        if role in CHAT_DROP_ROLES:
            dropped_chars += len(content)
            continue
        if not content.strip():
            continue
        content, count = unescape_literal_escapes(content)
        unescaped += count
        parts.append(f"{CHAT_ROLE_LABELS.get(role, role or '内容')}：{content.strip()}")
        raw_parts.append(content)
    return "\n".join(parts), "\n".join(raw_parts), dropped_chars, unescaped


def clean_tool_output(raw: str, *, max_chars: int = 1200, log_ratio: float = 0.45) -> str:
    """Clean and structured-truncate one agent tool result.

    Returns ``""`` when the result is dominated by test-runner logs (no prose/code left).
    """
    text = _ANSI_RE.sub("", raw).strip()
    if not text:
        return ""
    lines = [line.rstrip() for line in text.split("\n")]
    nonempty = [line for line in lines if line.strip()]
    if nonempty:
        log_lines = sum(1 for line in nonempty if _LOG_LINE_RE.search(line))
        if log_lines / len(nonempty) >= log_ratio:
            return ""
        gutter_lines = sum(1 for line in nonempty if _LINE_GUTTER_RE.match(line))
        if gutter_lines / len(nonempty) >= 0.25:
            lines = [
                _LINE_GUTTER_RE.sub("", line) if _LINE_GUTTER_RE.match(line) else line
                for line in lines
            ]
    compact: list[str] = []
    blank = False
    for line in lines:
        if line.strip():
            compact.append(line)
            blank = False
        elif compact and not blank:
            compact.append("")
            blank = True
    text = "\n".join(compact).strip()
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return text[:cut].rstrip() + "\n" + _TRUNCATION_MARKER


def _iter_agent_sections(raw: str):
    matches = list(_AGENT_SECTION_RE.finditer(raw))
    if not matches:
        if raw.strip():
            yield "", raw
        return
    if raw[: matches[0].start()].strip():
        yield "", raw[: matches[0].start()]
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw)
        yield match.group(1), raw[match.end() : end]


def _soft_truncate(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    if cut < max_chars // 2:
        cut = max_chars
    return text[:cut].rstrip() + "…"


def adapt_agent(
    raw: str,
    *,
    max_tool_result_chars: int = 1200,
    max_tool_call_chars: int = 200,
) -> tuple[str, dict[str, int]]:
    """Adapt an agent trajectory part: drop the system prompt, filter/truncate tool output."""
    stats = {
        "system_chars_dropped": 0,
        "tool_calls": 0,
        "tool_results_kept": 0,
        "tool_results_dropped": 0,
        "tool_result_chars": 0,
        "literal_escapes_unescaped": 0,
    }
    parts: list[str] = []
    for name, body in _iter_agent_sections(raw):
        body = body.strip()
        if name == "系统":
            stats["system_chars_dropped"] += len(body)
            continue
        if name == _CONTINUATION:
            continue
        if not body:
            continue
        if name == "用户":
            body, count = unescape_literal_escapes(body)
            stats["literal_escapes_unescaped"] += count
            parts.append("【用户】" + body.strip())
        elif name == "助手":
            body, count = unescape_literal_escapes(body)
            stats["literal_escapes_unescaped"] += count
            parts.append("【助手】" + body.strip())
        elif name == "工具调用":
            call = _soft_truncate(body, max_tool_call_chars)
            if call:
                parts.append("【工具调用】" + call)
                stats["tool_calls"] += 1
        elif name == "工具结果":
            output = clean_tool_output(body, max_chars=max_tool_result_chars)
            if output:
                parts.append("【工具结果】" + output)
                stats["tool_results_kept"] += 1
                stats["tool_result_chars"] += len(output)
            else:
                stats["tool_results_dropped"] += 1
        else:
            parts.append(body)
    return "\n".join(parts), stats


def adapt_record(
    obj: Any,
    adapter: str = "plain",
    *,
    max_tool_result_chars: int = 1200,
    max_tool_call_chars: int = 200,
) -> AdaptedDoc | None:
    """Adapt one raw JSONL record according to the source adapter."""
    if adapter == "chat":
        if not isinstance(obj, dict):
            return None
        messages = obj.get("messages")
        if not isinstance(messages, list):
            return None
        transcript, raw_text, dropped, unescaped = _chat_transcript(messages)
        if not transcript.strip():
            return None
        return AdaptedDoc(
            text=transcript,
            kind="chat",
            script=detect_script(raw_text),
            chars_in=len(raw_text),
            stats={
                "system_chars_dropped": dropped,
                "turns": len(messages),
                "literal_escapes_unescaped": unescaped,
            },
        )
    if adapter == "agent":
        if not isinstance(obj, dict):
            return None
        raw = obj.get("text")
        if not isinstance(raw, str) or not raw.strip():
            return None
        text, stats = adapt_agent(
            raw,
            max_tool_result_chars=max_tool_result_chars,
            max_tool_call_chars=max_tool_call_chars,
        )
        if not text.strip():
            return None
        return AdaptedDoc(
            text=text,
            kind="agent",
            script=detect_script(raw),
            chars_in=len(raw),
            stats=stats,
        )
    if isinstance(obj, dict):
        raw = obj.get("text")
        if not isinstance(raw, str) or not raw.strip():
            raw = obj.get("content")
        text = raw if isinstance(raw, str) else ""
    elif isinstance(obj, str):
        text = obj
    else:
        text = ""
    if not text.strip():
        return None
    return AdaptedDoc(text=text, kind="prose", chars_in=len(text), stats=None)


def _fence_blocks(text: str) -> list[str]:
    """Split text so fenced code blocks stay atomic."""
    blocks: list[str] = []
    buffer: list[str] = []
    in_fence = False
    for line in text.split("\n"):
        if _FENCE_RE.match(line):
            if in_fence:
                buffer.append(line)
                blocks.append("\n".join(buffer))
                buffer = []
                in_fence = False
            else:
                if buffer:
                    blocks.append("\n".join(buffer))
                buffer = [line]
                in_fence = True
        else:
            buffer.append(line)
    if buffer:
        blocks.append("\n".join(buffer))
    return [block for block in blocks if block.strip()]


def split_structured_text(text: str, *, max_chars: int = 6000, min_bytes: int = 20) -> list[str]:
    """Split a document at turn/paragraph/sentence boundaries, never mid-code-fence if avoidable."""
    text = text.strip()
    if not text:
        return []
    blocks: list[str] = []
    for segment in _AGENT_SECTION_SPLIT_RE.split(text):
        segment = segment.strip()
        if not segment:
            continue
        if len(segment) <= max_chars:
            blocks.append(segment)
            continue
        for block in _fence_blocks(segment):
            if len(block) <= max_chars:
                blocks.append(block)
            else:
                blocks.extend(
                    split_text_into_chunks(block, max_chars=max_chars, min_bytes=min_bytes)
                )
    chunks: list[str] = []
    buffer = ""
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if not buffer:
            buffer = block
        elif len(buffer) + 1 + len(block) <= max_chars:
            buffer = buffer + "\n" + block
        else:
            chunks.append(buffer)
            buffer = block
    if buffer:
        chunks.append(buffer)
    merged: list[str] = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        if (
            len(chunk.encode("utf-8", "ignore")) < min_bytes
            and merged
            and len(merged[-1]) + 1 + len(chunk) <= max_chars
        ):
            merged[-1] = merged[-1] + "\n" + chunk
        else:
            merged.append(chunk)
    # v9's tiny-chunk merge (and its paragraph packer) can overflow by a few chars; enforce the
    # hard cap here, falling back to a whitespace/hard cut for unbreakable runs.
    enforced: list[str] = []
    for chunk in merged:
        for piece in _enforce_max_chars(chunk, max_chars):
            if piece:
                enforced.append(piece)
    return enforced


def _enforce_max_chars(chunk: str, max_chars: int) -> list[str]:
    if len(chunk) <= max_chars:
        return [chunk]
    out: list[str] = []
    for piece in split_text_into_chunks(chunk, max_chars=max_chars, min_bytes=0):
        while len(piece) > max_chars:
            cut = piece.rfind(" ", 0, max_chars)
            if cut < max_chars // 2:
                cut = max_chars
            out.append(piece[:cut].strip())
            piece = piece[cut:].strip()
        if piece:
            out.append(piece)
    return out
