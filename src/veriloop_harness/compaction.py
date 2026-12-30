"""Window-aware context compaction & cache-friendly overflow recovery.

Compaction trigger formula (aligned with Harness Lens compaction calculator):
  compact_at(w) = min(floor(0.85 * w), max(1024, w - 32768))

When triggered (or on provider HTTP 400 context-overflow refusal), calls the same frozen model to
produce a structured continuation checkpoint summarizing verified facts, modified files, test results,
and remaining work, while preserving the initial task message and the most recent turns.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

COMPACTION_TRIGGER_RATIO = 0.85
COMPACTION_RESERVE_TOKENS = 32_768
COMPACTION_KEEP_RECENT_TURNS = 4

COMPACTION_PROMPT = (
    "Summarize our progress so far into a concise, factual continuation checkpoint so work can "
    "resume seamlessly without re-reading everything.\n"
    "Include:\n"
    "1. Goal & key task requirements.\n"
    "2. Files inspected and root cause(s) confirmed (with exact file paths and symbol names).\n"
    "3. Edits already applied to disk.\n"
    "4. Commands/tests run and their exact pass/fail results.\n"
    "5. Immediate next steps.\n"
    "Be factual and concise. Do not call tools."
)


def compaction_threshold(context_window: int) -> int:
    """Compute exact token threshold: min(0.85 * w, w - 32768) for any context window w."""
    if context_window <= 0:
        return 0
    return min(int(context_window * COMPACTION_TRIGGER_RATIO), max(1024, context_window - COMPACTION_RESERVE_TOKENS))


def estimate_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Fast conservative char/3.5 token estimate when provider usage is unavailable."""
    chars = 0
    for m in messages:
        chars += len(str(m.get("content") or ""))
        if m.get("tool_calls"):
            chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return max(1, int(chars / 3.5))


def should_compact(*, last_prompt_tokens: int, messages: Sequence[Mapping[str, Any]], context_window: int) -> bool:
    """Return True when reported or estimated prompt size crosses `compaction_threshold(context_window)`."""
    thresh = compaction_threshold(context_window)
    if thresh <= 0:
        return False
    used = max(int(last_prompt_tokens or 0), estimate_messages_tokens(messages))
    return used >= thresh


def _split_recent_boundary(messages: Sequence[Mapping[str, Any]], keep_recent: int = COMPACTION_KEEP_RECENT_TURNS) -> int:
    """Find a clean message index >= 1 to start retained recent turns (never splitting a tool_call/tool pair)."""
    if len(messages) <= 2:
        return len(messages)
    # Candidate cut points: indices of non-tool messages (user or assistant)
    cut = max(1, len(messages) - keep_recent * 2)
    while cut < len(messages) and str(messages[cut].get("role") or "") == "tool":
        cut += 1
    return cut


def shorten_latest_batch(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Reduce only complete, paired text results after a context refusal."""
    start = next((i for i in reversed(range(len(messages))) if messages[i]["role"] == "assistant"), None)
    if start is None:
        return messages, 0
    calls = messages[start].get("tool_calls") or []
    end = start + 1 + len(calls)
    rows = messages[start + 1:end]
    if not calls or len(rows) != len(calls) or any(m["role"] != "user" for m in messages[end:]):
        return messages, 0
    for call, row in zip(calls, rows):
        if (row["role"] != "tool" or not call.get("id") or not call.get("name")
                or row.get("tool_call_id") != call["id"] or row.get("name") != call["name"]
                or not isinstance(row.get("content"), str)):
            return messages, 0

    # Keep short siblings whole and redistribute their unused space to longer results.
    lengths = [len(row["content"]) for row in rows]
    total = sum(lengths)
    remaining = max(128 * len(rows), min(4096, total // 2))
    if total - remaining <= 2 * len(rows):  # Allow for escaped marker newlines.
        return messages, 0
    marker = "\n[Middle omitted for context. Request a narrower result.]\n"
    out = messages.copy()
    for rank, index in enumerate(sorted(range(len(rows)), key=lengths.__getitem__)):
        size = min(lengths[index], remaining // (len(rows) - rank))
        remaining -= size
        if size < lengths[index]:
            row = rows[index]
            body = row["content"]
            head = (size - len(marker)) // 2
            tail = size - len(marker) - head
            out[start + 1 + index] = dict(row, content=body[:head] + marker + body[-tail:])
    return out, total - sum(len(row["content"]) for row in out[start + 1:end])


def compact_conversation(
    *,
    llm: Any,
    system_prompt: str,
    messages: list[dict[str, Any]],
    keep_recent_turns: int = COMPACTION_KEEP_RECENT_TURNS,
    protect_latest_batch: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replace older middle messages with a model-generated `<CONTEXT_SUMMARY>`, preserving task + recent turns."""
    if len(messages) <= 4:
        return messages, {"compacted": False, "reason": "history_too_short"}

    cut = _split_recent_boundary(messages, keep_recent=keep_recent_turns)
    if protect_latest_batch:
        # A long sibling group can move the normal cut past its assistant.
        latest = next((i for i in reversed(range(len(messages))) if messages[i]["role"] == "assistant"), 1)
        cut = min(cut, latest)
        if cut <= 2:  # Replacing a lone checkpoint cannot reduce the message count.
            return messages, {"compacted": False, "reason": "no_older_batch"}
    if cut <= 1 or cut >= len(messages):
        return messages, {"compacted": False, "reason": "no_safe_cut_point"}

    older = messages[1:cut]
    transcript_lines: list[str] = []
    for m in older:
        role = str(m.get("role") or "")
        txt = str(m.get("content") or "")
        if role == "assistant" and m.get("tool_calls"):
            tc_names = ", ".join(f"{tc['name']}({str(tc.get('arguments') or {})[:120]})" for tc in m["tool_calls"])
            transcript_lines.append(f"[ASSISTANT] {txt[:400]} | tools: {tc_names}")
        elif role == "tool":
            transcript_lines.append(f"[TOOL {m.get('name', '')}] {txt[:800]}")
        else:
            transcript_lines.append(f"[{role.upper()}] {txt[:800]}")

    summary_input = "\n".join(transcript_lines)[-40_000:]
    resp = llm.complete(
        system_prompt=system_prompt,
        messages=[
            messages[0],
            {"role": "user", "content": f"Prior session trace to compact:\n\n{summary_input}\n\n{COMPACTION_PROMPT}"},
        ],
        tools=None,
    )
    if resp.error or not resp.text.strip():
        # Deterministic fallback: keep initial task + compact pointer + recent turns
        fallback = "[CONTEXT_COMPACTED: Earlier turns omitted to stay within context window. Re-read files if needed.]"
        compacted = [messages[0], {"role": "user", "content": fallback}] + list(messages[cut:])
        return compacted, {"compacted": True, "mode": "fallback_drop", "usage": resp.usage.to_dict(), "dropped_messages": len(older), "cost_usd": resp.cost_usd}

    checkpoint_msg = {
        "role": "user",
        "content": f"<CONTEXT_SUMMARY>\n{resp.text.strip()}\n</CONTEXT_SUMMARY>\nContinue from this checkpoint.",
    }
    compacted = [messages[0], checkpoint_msg] + list(messages[cut:])
    return compacted, {
        "compacted": True,
        "mode": "llm_summary",
        "dropped_messages": len(older),
        "summary_chars": len(resp.text),
        "cost_usd": resp.cost_usd,
        "usage": resp.usage.to_dict(),
    }


_DIAGNOSTIC = re.compile(
    r"(?im)^(?:\d+: )?[ \t]*(?:Traceback \(most recent call last\)|[\w.]+(?:Error|Exception):"
    r"|FAIL(?:ED)?\b|ERROR\b|Ran \d+ tests?\b|[= ]*\d+ (?:passed|failed|errors?)\b"
    r"|diff --git |--- |\+\+\+ |@@ )"
)


def _lookup(call: Mapping[str, Any], body: str) -> bool:
    if call["name"] == "read":
        return body.startswith("[") and " | lines " in body.split("\n", 1)[0]
    if call["name"] != "bash" or not body.startswith("<returncode>0</returncode>"):
        return False
    command = call["arguments"].get("command", "")
    if not isinstance(command, str) or re.search(r"[\r\n;&|<>$`()]", command):
        return False
    return bool(re.match(r"^\s*(?:cat|head|tail|grep|git grep)\s", command))


def _plan_prune(messages: list[dict[str, Any]]) -> tuple[dict[int, dict[str, Any]], int, int]:
    """Identify matched historical lookups eligible for pruning without applying changes."""
    changes: dict[int, dict[str, Any]] = {}
    saved = newer = 0
    for i in range(len(messages) - 1, -1, -1):
        turn = messages[i]
        if turn["role"] != "assistant":
            continue
        newer += 1
        if newer <= 7:
            continue
        calls = turn.get("tool_calls") or []
        end = i + 1 + len(calls)
        if end > len(messages) or (end < len(messages) and messages[end]["role"] == "tool"):
            continue
        pairs = list(zip(calls, messages[i + 1:end]))
        if any(obs["role"] != "tool" or obs.get("tool_call_id") != call["id"]
               or obs.get("name") != call["name"] for call, obs in pairs):
            continue
        for j, (call, obs) in enumerate(pairs, i + 1):
            body = obs.get("content")
            if obs.get("is_error") or not isinstance(body, str) or len(body) <= 1600:
                continue
            if not _lookup(call, body) or _DIAGNOSTIC.search(body):
                continue
            note = f"\n[Older lookup, {len(body)-400} characters omitted. Repeat a focused lookup for current text.]\n"
            brief = body[:240] + note + body[-160:]
            changes[j] = dict(obs, content=brief)
            saved += len(body) - len(brief)
    if not changes:
        return {}, 0, 0
    first_edit = min(changes)
    tail_chars = 0
    for m in messages[first_edit:]:
        tail_chars += len(str(m.get("content") or ""))
        if m.get("tool_calls"):
            tail_chars += len(json.dumps(m["tool_calls"], ensure_ascii=False))
    return changes, saved, tail_chars


def inspect_prune_probe(
    messages: list[dict[str, Any]],
    completed: int,
    *,
    max_steps: int = 0,
) -> dict[str, int] | None:
    """Return pre-decision prune telemetry if prunable lookups exist at this step."""
    if completed < 1:
        return None
    changes, saved, tail_chars = _plan_prune(messages)
    if not changes:
        return None
    turns_left = max(0, max_steps - completed) if max_steps > 0 else 0
    return {
        "step": completed,
        "tokens_removed": saved // 4,
        "turns_left": turns_left,
        "tokens_after_first_edit": tail_chars // 4,
    }


def prune_observations(
    messages: list[dict[str, Any]],
    completed: int,
    *,
    policy: str = "every_8",
    max_steps: int = 0,
) -> tuple[list[dict[str, Any]], int, int]:
    """Shorten only matched historical lookups according to reviewed `policy`."""
    if policy not in ("every_8", "off", "breakeven"):
        raise ValueError(f"Unsupported prune_policy: {policy!r}")
    if policy == "off" or completed < 1:
        return messages, 0, 0
    if policy == "every_8" and (completed < 8 or completed % 8):
        return messages, 0, 0
    changes, saved, tail_chars = _plan_prune(messages)
    if not changes:
        return messages, 0, 0
    if policy == "breakeven":
        turns_left = max(0, max_steps - completed) if max_steps > 0 else 0
        tokens_removed = saved // 4
        tokens_after = tail_chars // 4
        if not (tokens_removed * turns_left > 3 * tokens_after):
            return messages, 0, 0
    return [changes.get(i, m) for i, m in enumerate(messages)], len(changes), saved
