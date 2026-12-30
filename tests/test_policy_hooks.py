"""Unit tests for reviewed policy hooks (`empty_reply_policy`, `prune_policy`, pre-decision probes)."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from veriloop_harness.agent import HarnessConfig, solve_task
from veriloop_harness.compaction import inspect_prune_probe, prune_observations
from veriloop_harness.llm import LLMResponse, LLMUsage, ToolCall


class _ScriptedLLM:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.model = "scripted-test"
        self.responses = list(responses)
        self.calls = 0

    def complete(self, *, system_prompt, messages, tools=None):
        resp = self.responses[self.calls]
        self.calls += 1
        return resp


def _resp(text: str = "", tool_calls: tuple[ToolCall, ...] = (), finish_reason: str = "stop") -> LLMResponse:
    return LLMResponse(
        text=text,
        tool_calls=tool_calls,
        usage=LLMUsage(input_tokens=100, output_tokens=10),
        cost_usd=0.0001,
        finish_reason=finish_reason,
    )


def test_empty_reply_policy_finish_vs_retry_1_and_retry_2(tmp_path: Path) -> None:
    # Default "finish" accepts empty reply immediately and logs pre-decision probe + finish_reason
    llm0 = _ScriptedLLM([_resp("", finish_reason="MALFORMED_FUNCTION_CALL")])
    r0 = solve_task(
        task_id="t0",
        problem_statement="Fix bug",
        worktree=tmp_path,
        llm=llm0,
        config=HarnessConfig(max_steps=10, use_bwrap=False, empty_reply_policy="finish"),
    )
    assert r0.exit_reason == "completed"
    assert r0.steps == 1
    assert r0.trajectory[0]["empty_reply_probe"] == {
        "step": 1,
        "retries_used": 0,
        "finish_reason": "malformed_call",
    }

    # "retry_1" nudges once and records recovery on non-empty answer
    llm1 = _ScriptedLLM([
        _resp("", finish_reason="stop"),
        _resp("Verified and done.", finish_reason="stop"),
    ])
    r1 = solve_task(
        task_id="t1",
        problem_statement="Fix bug",
        worktree=tmp_path,
        llm=llm1,
        config=HarnessConfig(max_steps=10, use_bwrap=False, empty_reply_policy="retry_1"),
    )
    assert r1.exit_reason == "completed"
    assert r1.steps == 2
    assert r1.final_message == "Verified and done."
    assert r1.trajectory[0]["empty_reply_probe"]["retries_used"] == 0
    assert r1.trajectory[1].get("empty_reply_recovered") is True

    # "retry_2" retries twice, then recovers with a tool call on step 3
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    llm2 = _ScriptedLLM([
        _resp("", finish_reason="stop"),
        _resp("   ", finish_reason="stop"),
        _resp("", tool_calls=(ToolCall(id="c1", name="read", arguments={"path": "a.txt"}),)),
        _resp("All verified.", finish_reason="stop"),
    ])
    r2 = solve_task(
        task_id="t2",
        problem_statement="Inspect a.txt",
        worktree=tmp_path,
        llm=llm2,
        config=HarnessConfig(max_steps=10, use_bwrap=False, empty_reply_policy="retry_2"),
    )
    assert r2.exit_reason == "completed"
    assert r2.steps == 4
    assert r2.trajectory[0]["empty_reply_probe"]["retries_used"] == 0
    assert r2.trajectory[1]["empty_reply_probe"]["retries_used"] == 1
    assert r2.trajectory[2].get("empty_reply_recovered") is True


def _make_prunable_history(old_body_len: int = 4000, recent_turns: int = 8) -> list[dict]:
    msgs: list[dict] = [{"role": "user", "content": "Solve task"}]
    body = "[f.py | lines 1-200 of 200]\n" + ("x" * old_body_len)
    msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": "old1", "name": "read", "arguments": {"path": "f.py"}}]})
    msgs.append({"role": "tool", "tool_call_id": "old1", "name": "read", "content": body, "is_error": False})
    for i in range(recent_turns):
        cid = f"c{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [{"id": cid, "name": "read", "arguments": {"path": f"r{i}.py"}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "name": "read", "content": "ok", "is_error": False})
    return msgs


def test_prune_policy_variants_and_decision_time_probe() -> None:
    msgs = _make_prunable_history(old_body_len=4000, recent_turns=8)
    probe = inspect_prune_probe(msgs, completed=8, max_steps=30)
    assert probe is not None
    assert probe["step"] == 8
    assert probe["turns_left"] == 22
    assert probe["tokens_removed"] > 0
    assert probe["tokens_after_first_edit"] > 0

    # every_8 prunes at step 8, not at step 9
    _, c8, s8 = prune_observations(msgs, completed=8, policy="every_8", max_steps=30)
    assert c8 == 1 and s8 > 3000
    _, c9, _ = prune_observations(msgs, completed=9, policy="every_8", max_steps=30)
    assert c9 == 0

    # off never prunes
    _, coff, _ = prune_observations(msgs, completed=8, policy="off", max_steps=30)
    assert coff == 0

    # breakeven prunes when tokens_removed * turns_left > 3 * tokens_after_first_edit
    _, c_high, _ = prune_observations(msgs, completed=9, policy="breakeven", max_steps=30)
    assert c_high == 1
    _, c_low, _ = prune_observations(msgs, completed=29, policy="breakeven", max_steps=30)
    assert c_low == 0


def test_invalid_policy_raises(tmp_path: Path) -> None:
    llm = _ScriptedLLM([_resp("done")])
    with pytest.raises(ValueError, match="empty_reply_policy"):
        solve_task(
            task_id="bad1",
            problem_statement="x",
            worktree=tmp_path,
            llm=llm,
            config=HarnessConfig(empty_reply_policy="unknown", use_bwrap=False),
        )
    with pytest.raises(ValueError, match="prune_policy"):
        solve_task(
            task_id="bad2",
            problem_statement="x",
            worktree=tmp_path,
            llm=llm,
            config=HarnessConfig(prune_policy="unknown", use_bwrap=False),
        )


def test_require_source_change_gate_nudges_once_on_scratch_only_diff(tmp_path: Path) -> None:
    import subprocess
    from veriloop_harness.strategy import has_source_change

    assert not has_source_change("")
    assert not has_source_change("diff --git a/repro.py b/repro.py\n+++ b/repro.py\n+print(1)\n")
    assert not has_source_change("diff --git a/tests/test_a.py b/tests/test_a.py\n+++ b/tests/test_a.py\n+x\n")
    assert has_source_change("diff --git a/pkg/core.py b/pkg/core.py\n+++ b/pkg/core.py\n+x\n")

    # Git repo where turn 1 finishes with only a scratch file -> nudged once -> turn 2 edits pkg/core.py -> allowed
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t.local"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=tmp_path, check=True)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "core.py").write_text("X = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)
    (tmp_path / "repro.py").write_text("assert False\n", encoding="utf-8")

    llm = _ScriptedLLM([
        _resp("Done (only created repro.py)."),
        _resp("", tool_calls=(ToolCall(id="e1", name="edit", arguments={"path": "pkg/core.py", "oldText": "X = 1", "newText": "X = 2"}),)),
        _resp("Applied fix in pkg/core.py."),
    ])
    r = solve_task(
        task_id="src_gate",
        problem_statement="Fix X in pkg/core.py",
        worktree=tmp_path,
        llm=llm,
        config=HarnessConfig(max_steps=10, use_bwrap=False, require_source_change=True),
    )
    assert r.exit_reason == "completed"
    assert r.steps == 3
    assert "X = 2" in r.patch
    assert r.trajectory[0]["finish_allowed"] is False
    assert "No production source file" in r.trajectory[0]["reject_feedback"]

