"""Comprehensive unit tests for veriloop-harness v0.2.0 (tools, compaction, protocols, ATIF-v1.7, loop)."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess

from veriloop_harness.agent import HarnessConfig, solve_task
from veriloop_harness.compaction import compact_conversation, compaction_threshold
from veriloop_harness.llm import GeminiClient, LLMResponse, LLMUsage, OpenAIChatClient, ToolCall
from veriloop_harness.sandbox import scrubbed_env
from veriloop_harness.tools import collapse_carriage_returns, execute_tool, shape_output


def _init_git_repo(tmp_path: Path) -> Path:
    wt = tmp_path / "repo"
    wt.mkdir()
    (wt / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=wt, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=wt, check=True)
    subprocess.run(["git", "add", "."], cwd=wt, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=wt, check=True)
    return wt


def test_scrubbed_env_zero_secrets(tmp_path: Path) -> None:
    # Verify symlinked venv python preserves venv bin/ on PATH (does not collapse to /usr/bin)
    venv_bin = tmp_path / "my_venv" / "bin"
    venv_bin.mkdir(parents=True)
    (tmp_path / "my_venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    py_link = venv_bin / "python"
    py_link.symlink_to("/usr/bin/python3")

    env = scrubbed_env(python_exe=py_link, worktree=tmp_path)
    assert env["PATH"].startswith(str(venv_bin) + ":")
    assert env["VIRTUAL_ENV"] == str(tmp_path / "my_venv")
    for k in env:
        for bad in ("KEY", "TOKEN", "SECRET", "PASS", "AUTH"):
            assert bad not in k.upper()


def test_tools_read_edit_write_aliases_and_atomicity(tmp_path: Path) -> None:
    wt = _init_git_repo(tmp_path)
    # Read with alias `file_path`
    r = execute_tool("read", {"file_path": "calc.py"}, worktree=wt, use_bwrap=False)
    assert not r.is_error
    assert "1: def add(a, b):" in r.output
    assert "2:     return a - b" in r.output

    # Atomic multi-edit failure must leave file unchanged and show closest lines
    bad = execute_tool(
        "edit",
        {
            "file_path": "calc.py",
            "edits": [
                {"old_string": "return a - b", "new_string": "return a + b"},
                {"old_string": "def nonexistent_fn():", "new_string": "pass"},
            ],
        },
        worktree=wt,
        use_bwrap=False,
    )
    assert bad.is_error
    assert "file unchanged" in bad.output
    assert "return a - b" in (wt / "calc.py").read_text(encoding="utf-8")

    # Successful edit with aliases
    ok = execute_tool(
        "edit",
        {"file_path": "calc.py", "old_string": "return a - b", "new_string": "return a + b"},
        worktree=wt,
        use_bwrap=False,
    )
    assert not ok.is_error
    assert "2:     return a + b" in ok.output

    # Write new file
    w = execute_tool("write", {"path": "sub/helper.py", "content": "X = 42\n"}, worktree=wt, use_bwrap=False)
    assert not w.is_error
    assert (wt / "sub" / "helper.py").read_text(encoding="utf-8") == "X = 42\n"


def test_bash_output_shaping_and_cr_collapse(tmp_path: Path) -> None:
    wt = _init_git_repo(tmp_path)
    assert collapse_carriage_returns("10%\r50%\r100%\ndone") == "100%\ndone"

    long_txt = "\n".join(f"line-{i:04d} " + ("x" * 40) for i in range(500))
    shaped = shape_output(long_txt, limit=1200, full_path=tmp_path / "full.log")
    assert "truncated" in shaped
    assert "full.log" in shaped
    assert "line-0000" in shaped
    assert "line-0499" in shaped

    res = execute_tool(
        "bash",
        {"cmd": "python3 -c \"print('ok-bash')\""},
        worktree=wt,
        use_bwrap=False,
    )
    assert not res.is_error
    assert "ok-bash" in res.output


def _chat_client():
    oc = OpenAIChatClient(model="test-m", base_url="http://localhost:8000/v1", api_key="k")
    return oc


def test_message_builders() -> None:
    oc = _chat_client()
    built = oc._build_messages(
        "sys",
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "step by step thought",
                "tool_calls": [{"id": "c1", "name": "read", "arguments": {"path": "a.py"}, "raw_arguments": '{"path":"a.py"}'}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "1: ok"},
        ],
    )
    assert built[0]["role"] == "system"
    assert built[2]["reasoning_content"] == "step by step thought"
    assert built[2]["tool_calls"][0]["function"]["name"] == "read"
    assert built[3]["role"] == "tool"

    gc = GeminiClient(model="gemini-3-flash-preview", api_key="k")
    contents = gc._build_contents(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "raw_model_parts": [{"functionCall": {"name": "read", "args": {"path": "a.py"}}, "thoughtSignature": "sig123"}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "read", "content": "1: ok"},
            {"role": "tool", "tool_call_id": "c2", "name": "bash", "content": "0"},
        ]
    )
    assert contents[1]["parts"][0]["thoughtSignature"] == "sig123"
    # Parallel tool responses batched into one user turn
    assert contents[2]["role"] == "user"
    assert len(contents[2]["parts"]) == 2


def test_compaction_threshold_and_summary() -> None:
    assert compaction_threshold(262_144) == 222_822
    assert compaction_threshold(1_048_576) == 891_289

    class _DummySummaryLLM:
        model = "mock"

        def complete(self, *, system_prompt, messages, tools=None):
            return LLMResponse(
                text="Checkpoint: inspected calc.py, need to change - to +.",
                usage=LLMUsage(input_tokens=100, output_tokens=20),
                cost_usd=0.001,
            )

    msgs = [{"role": "user", "content": "Fix calc.py"}]
    for i in range(8):
        msgs.append({"role": "assistant", "content": f"step {i}", "tool_calls": [{"id": f"c{i}", "name": "read", "arguments": {"path": "calc.py"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "read", "content": f"out {i}"})

    compacted, info = compact_conversation(llm=_DummySummaryLLM(), system_prompt="sys", messages=msgs, keep_recent_turns=2)
    assert info["compacted"] is True
    assert compacted[0]["content"] == "Fix calc.py"
    assert "<CONTEXT_SUMMARY>" in compacted[1]["content"]
    # First retained recent message must never be an orphaned tool message
    assert compacted[2]["role"] != "tool"


def test_solve_task_parallel_tools_and_atif_export(tmp_path: Path) -> None:
    wt = _init_git_repo(tmp_path)

    class _MockToolLLM:
        model = "mock-flash"
        reasoning_effort = "high"

        def __init__(self) -> None:
            self.n = 0

        def complete(self, *, system_prompt, messages, tools=None) -> LLMResponse:
            self.n += 1
            if self.n == 1:
                # Parallel read + bash check
                return LLMResponse(
                    text="Inspecting calc.py",
                    reasoning_content="Let me read calc.py first.",
                    tool_calls=(
                        ToolCall(id="tc_1", name="read", arguments={"path": "calc.py"}),
                        ToolCall(id="tc_2", name="bash", arguments={"command": "python3 -c 'import calc; print(calc.add(2, 3))'"}),
                    ),
                    usage=LLMUsage(input_tokens=200, cached_tokens=50, output_tokens=40, thinking_tokens=10),
                    cost_usd=0.0005,
                )
            if self.n == 2:
                # Premature finish with empty diff -> must be rejected when require_non_empty_diff=True
                return LLMResponse(
                    text="Done!",
                    usage=LLMUsage(input_tokens=300, output_tokens=10),
                    cost_usd=0.0002,
                )
            if self.n == 3:
                return LLMResponse(
                    text="Applying fix",
                    tool_calls=(ToolCall(id="tc_3", name="edit", arguments={"path": "calc.py", "oldText": "return a - b", "newText": "return a + b"}),),
                    usage=LLMUsage(input_tokens=400, output_tokens=30),
                    cost_usd=0.0003,
                )
            return LLMResponse(
                text="Fixed add(a, b) in calc.py.",
                usage=LLMUsage(input_tokens=500, output_tokens=20),
                cost_usd=0.0002,
            )

    atif_file = tmp_path / "trajectory.json"
    res = solve_task(
        task_id="demo-1",
        repo="demo/repo",
        problem_statement="Fix add(a, b) to add instead of subtract.",
        worktree=wt,
        llm=_MockToolLLM(),
        config=HarnessConfig(max_steps=10, use_bwrap=False, require_non_empty_diff=True),
        atif_out=atif_file,
    )
    assert res.exit_reason == "completed"
    assert res.steps == 4
    assert "+    return a + b" in res.patch
    assert atif_file.is_file()
    atif = json.loads(atif_file.read_text(encoding="utf-8"))
    assert atif["schema_version"] == "ATIF-v1.7"
    assert atif["agent"]["name"] == "veriloop-harness"
    assert atif["steps"][0]["step_id"] == 1
    assert atif["steps"][0]["source"] == "user"
    assert atif["steps"][1]["reasoning_content"] == "Let me read calc.py first."
    assert len(atif["steps"][1]["tool_calls"]) == 2
    assert len(atif["steps"][1]["observation"]["results"]) == 2


def test_page_ranges_and_byte_cursor(tmp_path):
    from veriloop_harness.tools import TOOL_SCHEMAS, READ_MAX_BYTES, tool_read

    path = tmp_path / "rows"
    def page(**args):
        return tool_read(tmp_path, {"filename": "rows", **args})

    schema = TOOL_SCHEMAS[1]["function"]["parameters"]["properties"]["limit"]
    assert "250" in schema["description"] and "2000" in schema["description"]
    path.write_text("")
    assert page().output == "[rows | 0 lines]"
    path.write_text("a\n" * 2000 + "last")
    assert page().output == page(limit=None).output
    assert "lines 1-250 of 2001" in page().output and "offset=251" in page().output
    assert "lines 251-500" in page(offset="251").output
    assert page(limit=2000).output == page(limit=3000).output
    assert "offset=2001" in page(limit=2000).output
    assert page(offset=2001.0).output.endswith("2001: last")
    assert page(offset=2002).is_error
    assert "lines 1-1 " in page(offset=-2, limit=0).output
    for bad in (True, 0.5, float("inf"), {}, "2.1", "x"):
        assert page(offset=bad).is_error and page(limit=bad).is_error
    row = "é" * (READ_MAX_BYTES // 4)
    path.write_text(row + "\n" + row + "\n\nend")
    assert page().output.splitlines()[1] == "1: " + row
    assert "offset=2" in page().output
    assert page(offset=2).output.endswith("3: \n4: end")
    path.write_text(row * 3 + "\nend")
    assert "offset=2" in page().output and row * 3 in page().output


def test_history_preserves_evidence_and_siblings():
    from veriloop_harness.compaction import prune_observations

    shell = "<returncode>0</returncode>\n<output>\n" + "x" * 2000 + "\n"
    calls = []
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "tool_calls": calls}]
    for i, (cmd, suffix) in enumerate([
        ("cat a", ""), ("grep a b", "Traceback (most recent call last):"),
        ("head a", "@@ -1 +1 @@"), ("cat b", "2 passed"), ("cat a | head", ""),
        ("run tests", ""), ("cat c", "ValueError: bad"), ("cat d", ""),
    ]):
        calls.append({"id": str(i), "name": "bash", "arguments": {"command": cmd}})
        messages.append(dict(role="tool", name="bash", tool_call_id=str(i),
                             content=shell + suffix, is_error=i == 7))
    messages.extend([{"role": "assistant"}, {"role": "user"}] * 7)
    assert prune_observations(messages, 7)[0] is messages
    out, count, saved = prune_observations(messages, 8)
    assert count == 1 and saved == len(shell) - len(out[2]["content"])
    assert messages[2]["content"] == shell and out[3:] == messages[3:]
    for step in (12, 20, 28):
        unchanged, count, saved = prune_observations(messages, step)
        assert unchanged is messages and (count, saved) == (0, 0)
    for step in (8, 16):
        unchanged, count, saved = prune_observations(out, step)
        assert unchanged is out and (count, saved) == (0, 0)
    messages[3]["tool_call_id"] = "wrong"
    assert prune_observations(messages, 8)[0] is messages
    messages[3]["tool_call_id"] = "1"
    assert prune_observations(messages[:-2], 8)[1] == 0
    for size, expected in [(1600, 0), (1601, 1)]:
        messages[2]["content"] = shell[:size]
        assert prune_observations(messages, 16)[1] == expected


class _Script:
    model = "mock"

    def __init__(self, responses):
        self.responses = iter(responses)
        self.history = []

    def complete(self, *, system_prompt, messages, tools=None):
        self.history.append(list(messages))
        return next(self.responses)


def _turn(*calls):
    return LLMResponse("", LLMUsage(), 0, tool_calls=calls, reasoning_content="reason",
                       raw_model_parts=({"thoughtSignature": "sig"},))


def test_pruning_schedule_and_original_trace(tmp_path):
    path = tmp_path / "source"
    path.write_text("except ValueError:\n" * 300)
    call = ToolCall("same", "read", {"path": "source"})
    script = _Script([_turn(call)] * 32 + [LLMResponse("done", LLMUsage(), 0)])
    trace = tmp_path / "trace"
    result = solve_task(task_id="pages", problem_statement="inspect", llm=script,
                        worktree=tmp_path, config=HarnessConfig(max_steps=0), atif_out=trace)
    original = script.history[7][2]["content"]
    assert len(original) > 1600
    assert result.exit_reason == "completed" and result.steps == 33
    events = {8: 1, 16: 8, 24: 8, 32: 8}
    assert [(t["step"], t["pruning"]["count"]) for t in result.trajectory
            if "pruning" in t] == list(events.items())
    expected = 0
    for n, history in enumerate(script.history[1:], 1):
        previous = script.history[n - 1]
        assert (history[:len(previous)] != previous) == (n in events)
        expected += events.get(n, 0)
        assert history[1]["raw_model_parts"][0]["thoughtSignature"] == "sig"
        assert history[1]["reasoning_content"] == "reason"
        rows = [m["content"] for m in history if m["role"] == "tool"]
        assert all("offset=251" in row for row in rows)
        assert len(rows) == n
        assert all("Older lookup" in row for row in rows[:expected])
        assert rows[expected:] == [original] * (n - expected)
    assert script.history[8][2] is script.history[32][2]
    report = json.loads(trace.read_text())
    assert report["extra"]["pruned_count"] == 25
    assert report["extra"]["removed_chars"] == 25 * (len(original) - len(rows[0]))
    assert report["extra"]["removed_chars"] == sum(t.get("pruning", {}).get("removed_chars", 0)
                                                   for t in result.trajectory) > 0
    assert [s["observation"]["results"][0]["content"] for s in report["steps"]
            if "observation" in s] == [original] * 32
    assert len([s for s in report["steps"] if s["source"] == "user"]) == 2


def test_bounded_pruning_stops_before_next_request(tmp_path):
    (tmp_path / "source").write_text("x" * 2000)
    turns = [_turn(ToolCall(str(i), "read", {"path": "source"})) for i in range(30)]
    for cap, expected in [(8, []), (30, [8, 16, 24])]:
        script = _Script(turns)
        result = solve_task(task_id="bounded", problem_statement="inspect", llm=script,
                            worktree=tmp_path, config=HarnessConfig(max_steps=cap))
        assert result.exit_reason == "max_steps_reached" and len(script.history) == cap
        assert [t["step"] for t in result.trajectory if "pruning" in t] == expected
        assert [n for n, (old, new) in enumerate(zip(script.history, script.history[1:]), 1)
                if new[:len(old)] != old] == expected


def test_deferred_read_and_window_pressure(tmp_path):
    (tmp_path / "source").write_text("x" * 2000)
    short = _turn(ToolCall("a", "read", {"path": "missing"}))
    long = _turn(ToolCall("b", "read", {"path": "source"}))
    done = LLMResponse("done", LLMUsage(), 0)
    turns = [short, long] + [short] * 14
    script = _Script(turns + [done])
    result = solve_task(task_id="sparse", problem_statement="inspect", llm=script, worktree=tmp_path)
    assert [t["step"] for t in result.trajectory if "pruning" in t] == [16]
    assert script.history[15][4]["content"] == script.history[2][4]["content"]
    assert "Older lookup" in script.history[16][4]["content"]

    pressure = LLMResponse("", LLMUsage(input_tokens=250000), 0, tool_calls=long.tool_calls)
    script = _Script(turns[:11] + [pressure, LLMResponse("checkpoint", LLMUsage(input_tokens=17), 0.01), done])
    result = solve_task(task_id="pressure", problem_statement="inspect", llm=script, worktree=tmp_path)
    assert result.exit_reason == "completed" and result.compactions == 1
    assert [t["step"] for t in result.trajectory if "compaction" in t] == [12]
    assert not any("pruning" in t for t in result.trajectory)
    assert result.input_tokens == 250017 and result.cost_usd == 0.01
    assert "checkpoint" in script.history[-1][1]["content"]
    assert script.history[-1][-1]["content"] == script.history[2][4]["content"]


def test_repair_guidance_order_and_countdown(tmp_path):
    from veriloop_harness.strategy import step_nudge

    assert "localized" in step_nudge(step=10, max_steps=30, edited=False)
    assert not step_nudge(step=10, max_steps=30, edited=True)
    assert not step_nudge(step=10, max_steps=0, edited=False)
    assert not step_nudge(step=30, max_steps=30, edited=True, repeated=True)
    assert "2 turns" in step_nudge(step=28, max_steps=30, edited=False, repeated=True)
    read = ToolCall("r", "read", {"path": "a"})
    edit = ToolCall("e", "edit", {"path": "a", "oldText": "x", "newText": "y"})
    check = ToolCall("b", "bash", {"command": "true"})
    for calls, reminder in [((edit, check), False), ((check, edit, read), True)]:
        (tmp_path / "a").write_text("x")
        # Change evidence between the first two lookups and repeat the failed edit.
        script = _Script([_turn(read), _turn(*calls), _turn(read), _turn(edit), _turn(edit),
                          _turn(edit), LLMResponse("ok", LLMUsage(), 0)])
        solve_task(task_id="repair", problem_statement="fix", llm=script, worktree=tmp_path,
                   config=HarnessConfig(max_steps=0, use_bwrap=False))
        assert ("Rerun the focused" in script.history[2][-1]["content"]) == reminder
        assert [m["tool_call_id"] for m in script.history[2][4:4+len(calls)]] == [c.id for c in calls]
        assert "Same evidence" in script.history[5][-1]["content"]
        assert script.history[6][-1]["role"] == "tool"


def test_summary_usage_and_budget(tmp_path):
    call = ToolCall("r", "read", {"path": "missing"})
    usage = LLMUsage(input_tokens=20, cached_tokens=10, output_tokens=3, thinking_tokens=2)
    for overflow in (True, False):
        responses = [_turn(call)] * 5
        if overflow:
            responses.append(LLMResponse("", LLMUsage(), 0, error="overflow", is_context_overflow=True))
        else:
            responses[-1] = LLMResponse("", LLMUsage(input_tokens=5000), 0, tool_calls=(call,))
        responses.append(LLMResponse("" if overflow else "summary", usage, 0.01))
        result = solve_task(task_id="usage", problem_statement="inspect", llm=_Script(responses),
                            worktree=tmp_path, config=HarnessConfig(context_window=4096, cost_limit_usd=0.01))
        assert result.exit_reason == "cost_limit_reached" and result.compactions == 1
        assert result.total_tokens == (25 if overflow else 5025)
        assert result.cached_tokens == 10 and result.cost_usd == 0.01


_REVIEW_HINT = (
    "Which requirements did these checks cover? Inspect or test any gaps, "
    "fix remaining issues, then summarize the results and any blocked checks."
)


def test_completion_review_is_advisory(tmp_path):
    from veriloop_harness.strategy import build_system_prompt, step_nudge

    prompt = build_system_prompt()
    assert "Compare each requirement with the final result and available checks" in prompt
    assert "finish immediately" not in prompt
    for cap, step in [(0, 3), (30, 28), (30, 30)]:
        hint = step_nudge(step=step, max_steps=cap, edited=True, passed=True, repeated=True)
        assert hint == ("" if step == cap else _REVIEW_HINT)

    for cap in (0, 1):
        result = solve_task(task_id="review", problem_statement="report", worktree=tmp_path,
                            llm=_Script([LLMResponse("done", LLMUsage(), 0)]),
                            config=HarnessConfig(max_steps=cap, use_bwrap=False))
        assert result.exit_reason == "completed" and result.steps == 1


def test_passing_summary_advice_is_conditional_and_once(tmp_path):
    from veriloop_harness.strategy import passing_summary

    assert passing_summary("Ran 2 tests in 0.12s\n\nOK")
    assert passing_summary("=== 2 passed, 1 warning in 0.12s ===")
    for text in ("0 passed in 0.1s", "1 failed, 2 passed in 1s", "1 passed in 1s\nerror", "OK"):
        assert not passing_summary(text)
    (tmp_path / "a").write_text("x")
    check = ToolCall("c", "bash", {"command": "echo '1 passed in 0.1s'"})
    edit = ToolCall("e", "edit", {"path": "a", "oldText": "x", "newText": "y"})
    fail = ToolCall("f", "bash", {"command": "false"})
    write = ToolCall("w", "write", {"path": "other", "content": "z"})
    read = ToolCall("r", "read", {"path": "a"})
    script = _Script([_turn(write, check), _turn(edit, fail, check), _turn(check, read), _turn(check),
                      _turn(check), LLMResponse("done", LLMUsage(), 0)])
    result = solve_task(task_id="test", problem_statement="fix", llm=script, worktree=tmp_path,
                        config=HarnessConfig(max_steps=0, use_bwrap=False))
    hint = {"role": "user", "content": _REVIEW_HINT}
    assert [history.count(hint) for history in script.history] == [0, 0, 0, 0, 1, 1]
    assert script.history[4][-1] == hint
    assert result.steps == 6 and result.exit_reason == "completed"


def _chunk(kind, body):
    import zlib
    return len(body).to_bytes(4, "big") + kind + body + zlib.crc32(kind + body).to_bytes(4, "big")


def _pixel(width=1, height=1, rows=b"\x00\x42", extra=b""):
    import struct
    import zlib
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + extra
            + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(b"IEND", b""))


def _photo():
    from base64 import b64decode
    return b64decode(
        "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0a"
        "HBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/wAALCAABAAIBAREA/8QAFAABAAAAAAAA"
        "AAAAAAAAAAAACP/EABQQAQAAAAAAAAAAAAAAAAAAAAD/2gAIAQEAAD8AP7//2Q=="
    )


def test_image_capture_limits_and_invalid_inputs(tmp_path):
    import os
    from veriloop_harness.images import MAX_IMAGE_BYTES

    root = tmp_path / "root"
    root.mkdir()

    def read(name, **kwargs):
        return execute_tool("view_file", {"filePath": str(name)}, worktree=root, allow_images=True, **kwargs)

    path = root / "image.PNG"
    exact = _pixel(extra=_chunk(b"tEXt", b"k\0" + b"x" * (MAX_IMAGE_BYTES - len(_pixel()) - 14)))
    path.write_bytes(exact)
    result = read(path)
    assert len(exact) == MAX_IMAGE_BYTES and result.image.data == exact
    assert len(repr(result)) < 500 and len(repr(result.image)) < 150
    assert read(path, image_slot=False).is_error
    for bad in (exact + b"x", b"", b"text", _photo(), _pixel()[:-1], _pixel()[:-1] + b"x",
                _pixel(0), _pixel(4097), _pixel(2049, 2048), _pixel(rows=b"\x05x"),
                _pixel(rows=b"x" * 100000), _pixel(extra=_chunk(b"acTL", b"12345678"))):
        path.write_bytes(bad)
        assert read(path).is_error and read(path).image is None
    for name, data in (("a.jpg", _pixel()), ("a.jpeg", _photo()[:-2]), ("a.gif", b"GIF89a"),
                       ("b.jpg", _photo()[:-4] + b"\xff\xd9"), ("c.jpg", b"\xff\xd8\xff\xd9")):
        (root / name).write_bytes(data)
        assert read(name).is_error
    (tmp_path / "outside.png").write_bytes(_pixel())
    (root / "link.png").symlink_to(tmp_path / "outside.png")
    (root / "parent").symlink_to(tmp_path)
    os.mkfifo(root / "pipe.png")
    for name in ("missing.png", "link.png", "parent/outside.png", "../outside.png",
                 tmp_path / "outside.png", "pipe.png", "bad\0.png"):
        assert read(name).is_error


@contextmanager
def _wire_endpoint(byte_limit=None):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    captured, replies = [], []

    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            captured.append(json.loads(raw))
            if byte_limit is not None and len(raw) > byte_limit:
                status, message = 400, "context_length_exceeded"
            else:
                status, message = replies.pop(0) if replies else (400, "unexpected request")
            body = {"error": message}
            if status == 200 and "choices" in message:
                body = message
            elif status == 200:
                body = {"choices": [{"message": message}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", captured, replies
        finally:
            server.shutdown()
            thread.join()


def test_headless_image_delivery(tmp_path, monkeypatch, capsys):
    from base64 import b64encode
    from veriloop_harness.cli import main

    files = {"tiny.png": _pixel(), "bad.png": b"broken", "photo.jpg": _photo(),
             "extra.png": _pixel(), "note": b"hello"}
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    task = tmp_path / "task"
    task.write_text("inspect")
    report, trace = tmp_path / "report", tmp_path / "trace"
    monkeypatch.setenv("LOCAL_TEST_KEY", "dummy")
    calls = [{"id": str(i), "type": "function", "function": {
        "name": "read", "arguments": json.dumps({"path": name}, indent=2)
    }} for i, name in enumerate(files)]
    echo = " data:image/png;base64," + b64encode(_pixel()).decode()
    with _wire_endpoint() as (url, captured, replies):
        baseline = None
        for mode, code, detail, fatal in [
            ("", 0, "", False), ("text", 0, "", False), ("Text, IMAGE", 0, "", False),
            ("image", 400, "unrelated failure", False), ("image", 404, "route unavailable", False),
            ("image", 413, "image width exceeds the maximum", False),
            ("image", 415, "", False), ("image", 422, "无法处理", False),
            ("image", 400, "opaque", True),
        ]:
            captured.clear()
            replies.append((200, {"reasoning_content": "inspect", "tool_calls": calls}))
            replies.append((code, detail + echo) if code else (200, {"tool_calls": calls[-1:]}))
            replies.append((404, "still unavailable" + echo) if fatal else (200, {"content": "done"}))
            args = ["exec", "--task-file", str(task), "--workspace", str(tmp_path), "--model", "mock",
                    "--base-url", url, "--api-key-env", "LOCAL_TEST_KEY",
                    "--atif-out", str(trace), "--json-out", str(report), "--max-steps", "3"]
            rc = main(args + (["--input-modalities", mode] if mode else []))
            assert rc == int(fatal) and len(captured) == 3
            wire = captured[1]["messages"]
            assert wire[2]["reasoning_content"] == "inspect" and wire[2]["tool_calls"] == calls
            assert [m["tool_call_id"] for m in wire[3:8]] == [c["id"] for c in calls]
            assert all(m["role"] == "tool" and isinstance(m["content"], str) for m in wire[3:8])
            assert "1: hello" in wire[7]["content"] and wire[8]["role"] == "user"
            if not mode:
                baseline = captured.copy()
            if mode in ("", "text"):
                assert captured == baseline and "image content omitted" in wire[3]["content"]
                assert "2 turns" in wire[8]["content"] and "base64," not in json.dumps(captured)
            else:
                parts = wire[8]["content"]
                assert len(parts) == 5 and "2 turns" in parts[-1]["text"]
                assert "omitted" in wire[4]["content"] and "batch full" in wire[6]["content"]
                for pos, mime, data in [(0, "png", _pixel()), (2, "jpeg", _photo())]:
                    assert parts[pos]["text"].endswith(f"call {pos}")
                    assert parts[pos+1] == {"type": "image_url", "image_url": {
                        "url": f"data:image/{mime};base64," + b64encode(data).decode()}}
                assert "base64," not in json.dumps(captured[2:])
            exported = json.loads(trace.read_text())
            assert exported["schema_version"] == "ATIF-v1.7"
            assert [s["step_id"] for s in exported["steps"]] == list(range(1, len(exported["steps"])+1))
            assert exported["final_metrics"]["total_prompt_tokens"] == (10 if fatal else 20 if code else 30)
            streams = capsys.readouterr()
            logs = trace.read_text() + report.read_text() + streams.out + streams.err
            assert "base64," not in logs
            assert all(b64encode(data).decode() not in logs for data in (_pixel(), _photo()))
            assert json.loads(report.read_text())["exit_reason"] == ("llm_error:http_404" if fatal else "completed")
            if code:
                retry = captured[2]["messages"]
                assert retry[:-1] == wire[:-1] and retry[-1]["role"] == "user"
                assert retry[-1]["content"].startswith(parts[-1]["text"])
                assert retry[-1]["content"].count("Images omitted") == trace.read_text().count("Images omitted") == 1


def test_image_http_controls():
    client = _chat_client()
    client.max_retries = 0
    with _wire_endpoint() as (url, captured, replies):
        client.base_url = url
        for content, code in [("task", 400), ([{"type": "text", "text": "task"}], 404)]:
            replies.append((code, "opaque"))
            response = client.complete(system_prompt="", messages=[{"role": "user", "content": content}])
            assert response.error == f"http_{code}:" + json.dumps({"error": "opaque"})
            assert not response.is_context_overflow
        pixels = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}]
        for code in (401, 403, 429, 503, 400):
            replies.append((code, "context_length_exceeded private"))
            response = client.complete(system_prompt="", messages=[{"role": "user", "content": pixels}])
            assert response.is_context_overflow == (code == 400)
            assert response.error == f"http_{code}:" + ("context_overflow" if code == 400 else "image_request")
        assert len(captured) == 7


def test_repeated_refusals_then_overflow(tmp_path):
    from base64 import b64encode
    from unittest.mock import patch
    from veriloop_harness.tools import read_image

    (tmp_path / "note").write_text("hello")
    trace = tmp_path / "trace"
    batches = []
    for name in ("a", "b", "c"):
        (tmp_path / f"{name}.png").write_bytes(_pixel())
        calls = [{"id": name + str(i), "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"filename": path})
        }} for i, path in enumerate((f"{name}.png", "note"))]
        batches.append((200, {"tool_calls": calls}))

    client = _chat_client()
    cfg = HarnessConfig(max_steps=0, allow_images=True, max_overflow_retries=1)
    done = (200, {"content": "done"})
    with _wire_endpoint() as (url, captured, replies):
        client.base_url = url
        replies.extend([batches[0], (400, "opaque"), batches[1], (404, "no route"), batches[2],
                        (400, "context_length_exceeded"), (200, {"content": "checkpoint"}), done])
        with patch("veriloop_harness.tools.read_image", wraps=read_image) as capture:
            result = solve_task(task_id="recovery", problem_statement="inspect", worktree=tmp_path,
                                llm=client, config=cfg, atif_out=trace)
            assert capture.call_count == 2
        assert result.exit_reason == "completed" and result.steps == 4 and result.compactions == 1
        assert sum("overflow_compaction" in e for e in result.trajectory) == 1
        assert sum("image_omission" in e for e in result.trajectory) == 2
        assert len(captured) == 8 and [i for i, r in enumerate(captured) if "tools" not in r] == [6]
        assert [i for i, r in enumerate(captured) if "base64," in json.dumps(r)] == [1, 3]
        assert "Text-only mode for the rest" in captured[4]["messages"][-1]["content"]
        assert "text-only" in captured[5]["messages"][-2]["content"]
        assert captured[7]["messages"][-3:] == captured[5]["messages"][-3:]
        assert "checkpoint" in json.dumps(captured[7])
        exported = json.loads(trace.read_text())
        assert exported["final_metrics"]["total_prompt_tokens"] == result.input_tokens == 50
        assert exported["final_metrics"]["total_completion_tokens"] == result.output_tokens == 10
        groups = [step for step in exported["steps"] if "tool_calls" in step]
        assert len(groups) == 3
        for name, group in zip("abc", groups):
            ids = [item["source_call_id"] for item in group["observation"]["results"]]
            assert ids == [call["tool_call_id"] for call in group["tool_calls"]] == [name+"0", name+"1"]
        durable = trace.read_text() + json.dumps(result.to_dict()) + json.dumps(captured[4:])
        assert "base64," not in durable and b64encode(_pixel()).decode() not in durable
        replies.extend([batches[0], done])
        solve_task(task_id="fresh", problem_statement="inspect", worktree=tmp_path, llm=client, config=cfg)
        assert len(captured) == 10 and "base64," in json.dumps(captured[-1])


def test_pending_images_and_compaction(tmp_path):
    (tmp_path / "a.png").write_bytes(_pixel())
    image = ToolCall("r", "read_file", {"filename": "a.png"})
    siblings = [ToolCall(str(i), "read", {"path": str(i)}) for i in range(9)]
    done = LLMResponse("done", LLMUsage(), 0)
    overflow = LLMResponse("", LLMUsage(), 0.001, error="overflow", is_context_overflow=True)
    summary = LLMResponse("checkpoint", LLMUsage(input_tokens=8), 0.01)
    for proactive in (False, True):
        group = LLMResponse("", LLMUsage(input_tokens=5000 if proactive else 0), 0,
                            tool_calls=(image, *siblings))
        script = _Script([_turn(siblings[0]), group] + ([] if proactive else [overflow]) + [summary, done])
        script.supports_image_parts = True
        result = solve_task(task_id="batch", problem_statement="inspect", llm=script, worktree=tmp_path,
                            config=HarnessConfig(max_steps=5, allow_images=True, context_window=4096))
        assert result.steps == 3 and result.compactions == 1 and result.exit_reason == "completed"
        assert result.cost_usd == (0.01 if proactive else 0.011)
        assert result.input_tokens == (5008 if proactive else 8)
        assert "base64," not in json.dumps(script.history[-2]) and "a.png" not in json.dumps(script.history[-2])
        final = script.history[-1]
        assert final[-12]["role"] == "assistant"
        assert [m["tool_call_id"] for m in final[-11:-1]] == ["r"] + [c.id for c in siblings]
        assert json.dumps(final).count("base64,") == 1
        if not proactive:
            assert script.history[-3][-12:] == final[-12:]

    for retries, cost, expected in [(0, 0, "llm_error"), (1, 0.001, "cost_limit_reached"), (1, 0, "completed")]:
        script = _Script([_turn(image), overflow, done])
        script.supports_image_parts = True
        result = solve_task(task_id="retry", problem_statement="inspect", llm=script, worktree=tmp_path,
                            config=HarnessConfig(max_steps=0, allow_images=True, max_overflow_retries=retries,
                                                 cost_limit_usd=cost))
        assert result.exit_reason.startswith(expected) and result.compactions == 0
        assert len(script.history) == (3 if expected == "completed" else 2)
        assert json.dumps(script.history).count("base64,") == 1
        assert len([item for item in result.trajectory if "actions" in item]) == 1

    script = _Script([_turn(image), done])
    solve_task(task_id="unknown", problem_statement="inspect", llm=script, worktree=tmp_path,
               config=HarnessConfig(allow_images=True))
    assert "text-only" in script.history[-1][-1]["content"]


def test_image_rereads_compare_content_and_expire(tmp_path):
    path = tmp_path / "screen.png"
    path.write_bytes(_pixel())
    call = ToolCall("same", "read", {"path": path.name})

    class UpdatingScript(_Script):
        supports_image_parts = True

        def complete(self, **kwargs):
            if len(self.history) == 1:
                path.write_bytes(_pixel(rows=b"\x00\x43"))
            return super().complete(**kwargs)

    script = UpdatingScript([_turn(call)] * 10 + [LLMResponse("done", LLMUsage(), 0)])
    result = solve_task(task_id="repeat", problem_statement="inspect", llm=script, worktree=tmp_path,
                        config=HarnessConfig(max_steps=0, allow_images=True))
    assert result.steps == 11
    first, changed, same = [turn[-1]["content"] for turn in script.history[1:4]]
    assert len(first) == len(changed) == 2 and first[1] != changed[1]
    assert "Same evidence" in same[-1]["text"]
    assert all(json.dumps(turn).count("base64,") == 1 for turn in script.history[1:])
    assert "base64," not in json.dumps(result.to_dict())


def test_refusal_accounting_and_limits(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from veriloop_harness import agent

    (tmp_path / "a.png").write_bytes(_pixel())
    read = _turn(ToolCall("r", "read", {"path": "a.png"}))
    refusal = LLMResponse("", LLMUsage(12, 3, 4, 2), 0.01, error="image_rejected")
    done = LLMResponse("done", LLMUsage(), 0)
    for cost, timeout, expected in [(0, 0, "completed"), (0.01, 0, "cost_limit_reached"), (0, 1, "task_timeout")]:
        script = _Script([read, refusal, done])
        script.supports_image_parts = True
        monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=lambda: len(script.history) // 2))
        cfg = HarnessConfig(max_steps=2, allow_images=True, max_overflow_retries=0,
                            cost_limit_usd=cost, task_timeout_sec=timeout)
        result = solve_task(task_id="limits", problem_statement="inspect", llm=script, worktree=tmp_path, config=cfg)
        assert result.exit_reason == expected and result.cost_usd == 0.01
        assert (result.input_tokens, result.cached_tokens, result.output_tokens, result.thinking_tokens) == (12, 3, 4, 2)
        assert len(script.history) == (3 if expected == "completed" else 2)
        assert json.dumps(script.history).count("base64,") == 1

    older = _turn(*(ToolCall(str(i), "read", {"path": "note"}) for i in range(5)))
    overflow = LLMResponse("", LLMUsage(), 0, error="overflow", is_context_overflow=True)
    summary = LLMResponse("checkpoint", LLMUsage(input_tokens=5), 0.02)
    for limit in (0, 0.02):
        script = _Script([older, read, overflow, summary, refusal, done])
        script.supports_image_parts = True
        cfg = HarnessConfig(max_steps=3, allow_images=True, max_overflow_retries=1, cost_limit_usd=limit)
        result = solve_task(task_id="reverse", problem_statement="inspect", llm=script, worktree=tmp_path, config=cfg)
        assert result.compactions == 1
        if limit:
            assert result.exit_reason == "cost_limit_reached" and len(script.history) == 4
        else:
            assert result.exit_reason == "completed" and result.steps == 3 and result.cost_usd == 0.03
            assert script.history[2][-1] == script.history[4][-1]
            assert "Images omitted" in script.history[5][-1]["content"]


def test_cutoff_never_dispatches_or_finishes_at_cap(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from veriloop_harness import agent

    def unexpected(*args, **kwargs):
        raise AssertionError("discarded reply was admitted")

    monkeypatch.setattr(agent, "execute_tool", unexpected)
    monkeypatch.setattr(agent, "pre_finish_check", unexpected)
    write = ToolCall("w", "write", {"path": "bad", "content": "partial"})
    trace = tmp_path / "trace"
    for reason in ("Length", " MAX_TOKENS "):
        for calls in ((), (write,), (write, ToolCall("r", "read", {"path": "bad"}))):
            for cfg, expected in [
                (HarnessConfig(max_steps=1), "max_steps_reached"),
                (HarnessConfig(cost_limit_usd=0.01), "cost_limit_reached"),
                (HarnessConfig(task_timeout_sec=1), "task_timeout"),
            ]:
                reply = LLMResponse("fragment" if not calls else "", LLMUsage(10, 2, 3, 4),
                                    0.01, calls, finish_reason=reason)
                script = _Script([reply])
                monkeypatch.setattr(agent, "time", SimpleNamespace(monotonic=lambda: len(script.history)))
                result = solve_task(task_id="cap", problem_statement="task", worktree=tmp_path,
                                    llm=script, config=cfg, atif_out=trace)
                assert result.exit_reason == expected and result.final_message == ""
                assert result.steps == 1 and result.cost_usd == 0.01 and result.total_tokens == 17
                assert result.trajectory[0]["discarded_calls"] == len(calls)
                steps = json.loads(trace.read_text())["steps"]
                assert len(steps) == 2 and steps[1]["metrics"]["completion_tokens"] == 7
                assert "fragment" not in trace.read_text() and not (tmp_path / "bad").exists()


def test_cutoff_resets_only_on_accepted_reply(tmp_path):
    wt = _init_git_repo(tmp_path)
    cut = LLMResponse("", LLMUsage(), 0, finish_reason="length")
    edit = _turn(ToolCall("e", "edit", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"}))
    reads = _turn(*(ToolCall(str(i), "read", {"path": "calc.py"}) for i in range(5)))
    overflow = LLMResponse("", LLMUsage(), 0, error="overflow", is_context_overflow=True)
    summary = LLMResponse("checkpoint", LLMUsage(20), 0.02)
    done = LLMResponse("done", LLMUsage(), 0, finish_reason="lengthy")
    cfg = HarnessConfig(max_steps=0, max_overflow_retries=1)
    script = _Script([cut, reads, cut, edit, done])
    result = solve_task(task_id="progress", problem_statement="task", worktree=wt, llm=script, config=cfg)
    assert result.exit_reason == "completed" and result.steps == 5 and "a + b" in result.patch
    assert [json.dumps(m).count("Output limit") for m in script.history] == [0, 1, 0, 1, 0]

    failed = _turn(ToolCall("missing", "read", {"path": "absent"}))
    script = _Script([cut, failed, cut, done])
    result = solve_task(task_id="failed", problem_statement="task", worktree=wt, llm=script, config=cfg)
    assert result.exit_reason == "completed" and result.trajectory[1]["actions"][0]["is_error"]

    trace = tmp_path / "trace"
    script = _Script([reads, failed, cut, overflow, summary, cut, cut, done])
    result = solve_task(task_id="first", problem_statement="task", worktree=wt, llm=script, config=cfg,
                        atif_out=trace)
    assert result.exit_reason == "llm_error:output_truncated" and result.steps == 4
    assert result.compactions == 1 and result.cost_usd == 0.02 and "a + b" in result.patch
    assert [json.dumps(m).count("Output limit") for m in script.history] == [0, 0, 0, 1, 0, 1]
    assert trace.read_text().count("Output limit") == 1
    result = solve_task(task_id="second", problem_statement="task", worktree=wt, llm=script, config=cfg)
    assert result.exit_reason == "completed" and result.final_message == "done" and result.steps == 2

    script = _Script([done, cut, cut])
    result = solve_task(task_id="stale", problem_statement="task", worktree=tmp_path, llm=script,
                        config=HarnessConfig(require_non_empty_diff=True))
    assert result.final_message == "" and result.exit_reason == "llm_error:output_truncated"
    feedback = script.history[-1][-1]["content"]
    assert "currently empty" in feedback and "Output limit" in feedback


def test_native_cutoff_signed_history(tmp_path, monkeypatch):
    from io import BytesIO

    rejected = {"thoughtSignature": "discard-me", "functionCall": {
        "name": "write", "args": {"path": "bad", "content": "partial"}}}
    accepted = {"thoughtSignature": "retain-me", "functionCall": {"name": "read", "args": {"path": "note"}}}
    (tmp_path / "note").write_text("evidence")
    responses = iter([("MAX_TOKENS", rejected), ("STOP", accepted), ("STOP", {"text": "done"})])
    requests = []

    def respond(req, timeout):
        requests.append(json.loads(req.data))
        reason, part = next(responses)
        return BytesIO(json.dumps({
            "candidates": [{"finishReason": reason, "content": {"parts": [part]}}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3, "thoughtsTokenCount": 4},
        }).encode())

    monkeypatch.setattr("urllib.request.urlopen", respond)
    result = solve_task(task_id="native", problem_statement="task", worktree=tmp_path,
                        llm=GeminiClient(model="mock", api_key="dummy", max_retries=0))
    assert result.steps == 3 and result.total_tokens == 57 and result.thinking_tokens == 12
    assert result.final_message == "done" and not (tmp_path / "bad").exists()
    from veriloop_harness.strategy import OUTPUT_LIMIT_HINT

    assert "discard-me" not in json.dumps(requests)
    assert [[m["role"] for m in req["contents"]] for req in requests] == [
        ["user"], ["user"], ["user", "model", "user"]]
    assert requests[1]["contents"][0]["parts"] == [{"text": "task"}, {"text": OUTPUT_LIMIT_HINT}]
    assert requests[2]["contents"][0] == requests[0]["contents"][0]
    assert all(req["generationConfig"] == requests[0]["generationConfig"] for req in requests)
    assert requests[2]["contents"][-1]["parts"][0]["functionResponse"]["name"] == "read"
    assert requests[-1]["contents"][-2]["parts"] == [accepted]
    assert "evidence" in json.dumps(requests[-1]["contents"][-1]["parts"][0]["functionResponse"])


def test_headless_cutoff_recovery(tmp_path, monkeypatch):
    from base64 import b64encode
    from veriloop_harness.cli import main

    def call(key, name, raw):
        return {"type": "function", "id": key, "function": {"name": name, "arguments": raw}}

    def reply(reason, text, calls=()):
        message = {"content": text, "reasoning_content": text + "-reason", "tool_calls": calls}
        return 200, {"choices": [{"finish_reason": reason, "message": message}],
                     "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 20},
                               "completion_tokens": 10}}

    monkeypatch.setenv("LOCAL_TEST_KEY", "dummy")
    task, trace, report = (tmp_path / name for name in ("task", "trace", "report"))
    task.write_text("inspect")
    (tmp_path / "a.png").write_bytes(_pixel())
    reads = [call("a", "read", '{"path": "a.png"}'), call("b", "read", '{"path": "task"}')]
    rejected = [call("discard1", "write", '{"path":"bad","content":"partial"}'),
                call("discard2", "write", '{"path":')]
    with _wire_endpoint() as (url, captured, replies):
        for mode in ("prose", "batch", "terminal", "refused", "refused-terminal"):
            captured.clear()
            terminal = mode.endswith("terminal")
            refused = mode.startswith("refused")
            uri = "data:image/png;base64," + b64encode(_pixel()).decode()
            output = tmp_path / mode
            write = call("w", "write", json.dumps({"path": mode, "content": "ok"}))
            cutoff = reply("length", "fragment", [] if mode == "prose" else rejected)
            replies.extend([reply("tool_calls", "inspect", reads), cutoff])
            if refused:
                replies.append((415, uri))
            replies.extend([cutoff] if terminal else [reply("tool_calls", "save", [write]), reply("stop", "done")])
            rc = main(["exec", "--task-file", str(task), "--workspace", str(tmp_path), "--model", "mock",
                       "--base-url", url, "--api-key-env", "LOCAL_TEST_KEY", "--input-modalities", "text,image",
                       "--atif-out", str(trace), "--json-out", str(report), "--max-output-tokens", "256"])
            result, atif = json.loads(report.read_text()), json.loads(trace.read_text())
            n = 3 if terminal else 4
            assert rc == int(terminal) and len(captured) == n + refused and result["steps"] == n and not replies
            assert result["exit_reason"] == ("llm_error:output_truncated" if terminal else "completed")
            assert result["final_message"] == ("" if terminal else "done")
            assert not (tmp_path / "bad").exists()
            assert all(req["model"] == "mock" and "temperature" not in req and
                       req["max_completion_tokens"] == 256 and req["tools"] == captured[0]["tools"]
                       for req in captured)
            steps = atif["steps"]
            assert "base64," not in json.dumps([result, atif])
            assert json.dumps(captured).count("base64,") == 2
            retry = captured[2]["messages"]
            parts = retry[-1]["content"]
            assert parts[:-1] == captured[1]["messages"][-1]["content"]
            assert parts[1] == {"type": "image_url", "image_url": {"url": uri}}
            assert parts[-1] == {"type": "text", "text": steps[3]["message"]}
            if refused:
                fallback = captured[3]["messages"]
                assert fallback[:-1] == retry[:-1]
                assert fallback[-1]["content"].count("Images omitted") == 1
                assert fallback[-1]["content"].count(steps[3]["message"]) == 1
                assert "base64," not in json.dumps(fallback)
            assert retry[:-1] == captured[1]["messages"][:-1]
            assert [m["tool_call_id"] for m in retry[-3:-1]] == ["a", "b"]
            assert retry[-1]["role"] == "user" and "Output limit" in steps[3]["message"]
            for marker in ("fragment", "discard1", "discard2"):
                assert marker not in json.dumps([captured, result, atif])
            if terminal:
                assert not output.exists()
            else:
                assert output.read_text() == "ok"
                assert captured[-1]["messages"][-2]["tool_calls"] == [write]
                assert captured[-1]["messages"][-1]["tool_call_id"] == "w"
                assert "Output limit" not in json.dumps(captured[-1])
            assert [s["step_id"] for s in steps] == list(range(1, n + 3 + refused))
            assert [r["source_call_id"] for s in steps for r in s.get("observation", {}).get("results", [])] == (
                ["a", "b"] if terminal else ["a", "b", "w"])
            for step in ([steps[2], steps[-1]] if terminal else [steps[2]]):
                assert step["source"] == "agent" and step["metrics"]["completion_tokens"] == 10
                assert "tool_calls" not in step and "observation" not in step
            assert result["total_tokens"] == 110 * n and result["cached_tokens"] == 20 * n
            assert atif["final_metrics"] == {
                "total_prompt_tokens": 100 * n, "total_cached_tokens": 20 * n,
                "total_completion_tokens": 10 * n, "total_cost_usd": result["cost_usd"]}
            assert round(sum(s.get("metrics", {}).get("cost_usd", 0) for s in steps), 6) == result["cost_usd"]


def test_visual_cutoff_checkpoint_and_expiry(tmp_path):
    path = tmp_path / "a.png"
    image = ToolCall("a", "read", {"path": path.name})
    other = ToolCall("b", "read", {"path": path.name})
    siblings = [ToolCall(str(i), "read", {"path": "absent"}) for i in range(9)]
    group = _turn(image, *siblings, other)
    cut = LLMResponse("", LLMUsage(5000), 0, finish_reason="length")
    summary = LLMResponse("checkpoint", LLMUsage(20), 0.02)
    done = LLMResponse("done", LLMUsage(), 0)

    class ChangingFile(_Script):
        supports_image_parts = True

        def complete(self, **kwargs):
            if len(self.history) == 2:
                path.write_bytes(_pixel(rows=b"\x00\x43"))
            return super().complete(**kwargs)

    for limit, replacement, expected in [
        (0.02, cut, "cost_limit_reached"),
        (0, cut, "llm_error:output_truncated"),
        (0, _turn(ToolCall("fresh", "read", {"path": path.name})), "completed"),
    ]:
        path.write_bytes(_pixel())
        script = ChangingFile([_turn(siblings[0]), group, cut, summary, replacement, done])
        trace = tmp_path / "trace"
        result = solve_task(task_id="visual", problem_statement="inspect", llm=script, worktree=tmp_path,
                            config=HarnessConfig(max_steps=0, allow_images=True, context_window=4096,
                                                 cost_limit_usd=limit), atif_out=trace)
        assert result.exit_reason == expected and result.compactions == 1 and result.cost_usd == 0.02
        assert "base64," not in json.dumps(script.history[3]) + trace.read_text()
        assert trace.read_text().count("Output limit") == int(not limit)
        if limit:
            assert len(script.history) == 4 and result.steps == 3
            continue
        before, retry = script.history[2], script.history[4]
        assert before[-13:-1] == retry[-13:-1]
        original = before[-1]["content"]
        assert len(original) == 4 and retry[-1]["content"][:-1] == original
        assert "Output limit" in retry[-1]["content"][-1]["text"]
        if expected == "completed":
            fresh = script.history[5][-1]["content"]
            assert len(fresh) == 2 and fresh[1] != original[1] and "fresh" in fresh[0]["text"]
        else:
            assert len(script.history) == 5


def test_cutoff_during_text_fallback_keeps_redaction(tmp_path):
    (tmp_path / "a.png").write_bytes(_pixel())
    script = _Script([
        _turn(ToolCall("a", "read", {"path": "a.png"})),
        LLMResponse("", LLMUsage(), 0, error="image_rejected"),
        LLMResponse("", LLMUsage(), 0, finish_reason="MAX_TOKENS"),
        LLMResponse("", LLMUsage(), 0, error="http_400:data:image/png;base64,echo"),
    ])
    script.supports_image_parts = True
    result = solve_task(task_id="fallback", problem_statement="inspect", llm=script, worktree=tmp_path,
                        config=HarnessConfig(allow_images=True))
    assert result.exit_reason == "llm_error:http_400" and result.steps == 3
    assert "base64," not in json.dumps([script.history[2:], result.to_dict()])
    assert "Images omitted" in script.history[-1][-1]["content"]
    assert "Output limit" in script.history[-1][-1]["content"]


def test_latest_text_batch_survives_compaction(tmp_path):
    from dataclasses import replace

    (tmp_path / "prior").write_text("earlier evidence")
    (tmp_path / "current").write_text("x" * 950 + "TAIL_MARK")
    old = _turn(ToolCall("old", "read", {"path": "prior"}))
    reads = [ToolCall(str(i), "read", {"path": "current"}) for i in range(8)]
    check = ToolCall("check", "bash", {"command": "echo run >> runs; printf '%900s' x; echo 'Traceback: detail'; exit 1"})
    batch = _turn(*reads, check)
    overflow = LLMResponse("", LLMUsage(), 0, error="overflow", is_context_overflow=True)
    done = LLMResponse("done", LLMUsage(), 0)
    for reactive in (False, True):
        for cap in (0, 4):
            (tmp_path / "runs").write_text("")
            summary = LLMResponse("" if cap else "checkpoint", LLMUsage(20), 0.01)
            script = _Script([old, batch, *([overflow] if reactive else []), summary, done])
            config = HarnessConfig(max_steps=cap, use_bwrap=False, context_window=262144 if reactive else 16384)
            result = solve_task(task_id="wide", problem_statement="inspect", llm=script,
                                worktree=tmp_path, config=config)
            assert result.exit_reason == "completed" and result.compactions == 1 and result.steps == 3
            assert result.total_tokens == 20 and result.cost_usd == 0.01
            assert (tmp_path / "runs").read_text() == "run\n"
            prompt, retry = script.history[-2:]
            assert "earlier evidence" in prompt[-1]["content"] and "current" not in prompt[-1]["content"]
            assert retry[0] == prompt[0] == {"role": "user", "content": "inspect"}
            assert ("CONTEXT_COMPACTED" if cap else "CONTEXT_SUMMARY") in retry[1]["content"]
            assert retry[2]["raw_model_parts"] == list(batch.raw_model_parts)
            assert [m["tool_call_id"] for m in retry[3:12]] == [c.id for c in batch.tool_calls]
            assert all(m["content"].endswith("TAIL_MARK") for m in retry[3:11])
            assert retry[11]["is_error"] and retry[11]["content"].index("Traceback: detail") > 800
            assert len(retry) == 12 + bool(cap)
            if cap:
                assert retry[-1]["content"].startswith("2 turns remaining")
            if reactive:
                assert retry[2:] == script.history[2][3:]

    # A discarded reply leaves the batch pending. Charge its checkpoint before retry.
    cutoff = replace(done, finish_reason="length", usage=LLMUsage(9000))
    for limit in (0, 0.01):
        script = _Script([old, batch, cutoff, summary, done])
        result = solve_task(task_id="retry", problem_statement="inspect", llm=script, worktree=tmp_path,
                            config=HarnessConfig(context_window=40960, use_bwrap=False, cost_limit_usd=limit))
        assert result.total_tokens == 9020 and result.compactions == 1
        if limit:
            assert result.exit_reason == "cost_limit_reached" and len(script.history) == 4
        else:
            assert result.exit_reason == "completed" and script.history[-1][2:-1] == script.history[2][3:]
            assert "Output limit" in script.history[-1][-1]["content"]


def test_headless_text_batch_overflow(tmp_path, monkeypatch):
    from veriloop_harness.cli import main

    def call(key, name, **args):
        return {"id": key, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}

    monkeypatch.setenv("LOCAL_TEST_KEY", "dummy")
    task, trace, report, runs = (tmp_path / name for name in ("task", "trace", "report", "runs"))
    task.write_text("inspect")
    (tmp_path / "old").write_text("older evidence" + "o" * 9000)
    (tmp_path / "short").write_text("small")
    calls = [call(str(i), "read", path="current") for i in range(9)]
    calls += [call("small", "read", path="short"),
              call("check", "bash", command="printf x >> runs; cat current; echo ' diagnostic'; exit 1")]
    message = {"content": "inspect files", "reasoning_content": "compare tails", "tool_calls": calls}
    follow = call("next", "bash", command="printf y >> runs")
    for prior, width, limit in [(False, 9000, 18000), (True, 9000, 18000),
                                (True, 900, 18000), (False, 9000, 8000)]:
        for cap in (0, 3 + prior):
            runs.write_text("")
            (tmp_path / "current").write_text("x" * width + "TAIL")
            with _wire_endpoint(limit) as (url, captured, replies):
                if prior:
                    replies.append((200, {"tool_calls": [call("prior", "read", path="old")]}))
                replies.append((200, {"choices": [{"message": message, "finish_reason": None}],
                                      "usage": {"prompt_tokens": 10, "completion_tokens": 2}}))
                if prior:
                    replies.append((200, {"content": "checkpoint"}))
                replies.extend([(200, {"tool_calls": [follow]}), (200, {"content": "done"})])
                rc = main(["exec", "--task-file", str(task), "--workspace", str(tmp_path), "--model", "mock",
                           "--base-url", url, "--api-key-env", "LOCAL_TEST_KEY", "--max-output-tokens", "256",
                           "--max-steps", str(cap), "--atif-out", str(trace), "--json-out", str(report)])

            result, atif = json.loads(report.read_text()), json.loads(trace.read_text())
            summaries = [r for r in captured if "tools" not in r]
            assert len(summaries) == result["compactions"] == int(prior)
            if prior:
                assert "older evidence" in str(summaries) and "current" not in str(summaries)
            actions = [r for r in captured if "tools" in r][1 + prior:]
            sizes = [len(json.dumps(r, ensure_ascii=False).encode()) for r in actions]
            assert sizes[0] > limit
            group = actions[0]["messages"][2 + 2 * prior:]
            assert group[0] == {"role": "assistant", **message}
            assert [m["tool_call_id"] for m in group[1:12]] == [c["id"] for c in calls]
            assert len(group) == 12 + bool(cap)
            if cap:
                assert group[-1]["content"].startswith("2 turns remaining")
            if prior:
                assert actions[1]["messages"][3:] == group
                assert "checkpoint" in actions[1]["messages"][2]["content"]
            trim = width == 9000
            assert (sizes[int(prior)] > limit) == trim
            assert sum("overflow_trim_chars" in t for t in result["trajectory"]) == int(trim)
            retry = actions[int(prior) + int(trim)]["messages"][2 + prior:]
            assert retry[0] == group[0] and retry[10] == group[10] and retry[12:] == group[12:]
            assert [m["tool_call_id"] for m in retry[1:12]] == [c["id"] for c in calls]
            if trim:
                assert sum(len(m["content"]) for m in retry[1:12]) <= 4096
                for m in retry[1:10]:
                    assert m["content"].startswith("[current |") and m["content"].endswith("TAIL")
                    assert "Middle omitted" in m["content"]
                assert retry[11]["content"].startswith("<returncode>1</returncode>")
                assert "TAIL diagnostic" in retry[11]["content"]
            else:
                assert retry == group

            if limit == 8000:
                assert sizes[1] > limit and len(actions) == 2 and rc == 1
                assert result["exit_reason"].startswith("llm_error:http_400") and not result["final_message"]
                assert runs.read_text() == "x" and len(replies) == 2
                continue
            assert rc == 0 and not replies and result["exit_reason"] == "completed"
            assert len(actions) == 2 + prior + trim and max(sizes[-2:]) <= limit
            assert actions[-1]["messages"][2 + prior:-2] == retry
            assert actions[-1]["messages"][-1]["tool_call_id"] == "next"
            assert runs.read_text() == "xy" and result["final_message"] == "done"
            assert result["steps"] == 3 + prior
            assert atif["schema_version"] == "ATIF-v1.7"
            assert [s["step_id"] for s in atif["steps"]] == list(range(1, len(atif["steps"]) + 1))
            observations = [o for s in atif["steps"] for o in s.get("observation", {}).get("results", [])]
            assert [o["source_call_id"] for o in observations] == ["prior"] * prior + [c["id"] for c in calls] + ["next"]
            assert [o["content"] for o in observations[int(prior):-1]] == [m["content"] for m in group[1:12]]
            assert observations[-2]["extra"]["is_error"]
            billed = result["steps"] + prior
            assert result["total_tokens"] == 12 * billed and result["cost_usd"] == round(0.000011 * billed, 6)
            assert atif["final_metrics"] == {"total_prompt_tokens": 10 * billed, "total_completion_tokens": 2 * billed,
                                             "total_cached_tokens": 0, "total_cost_usd": result["cost_usd"]}


def test_shorten_latest_batch_boundaries():
    from veriloop_harness.compaction import shorten_latest_batch

    task = {"role": "user", "content": "task"}
    assistant = {"role": "assistant", "tool_calls": [{"id": "a", "name": "read"}]}
    row = {"role": "tool", "name": "read", "tool_call_id": "a", "content": '界"\n' * 1000}
    for suffix in ([], [row], [assistant], [assistant, row, row],
                   [assistant, dict(row, content=[])], [assistant, dict(row, name="other")],
                   [assistant, dict(row, tool_call_id="b")], [assistant, dict(row, content="tiny")],
                   [assistant, row, {"role": "assistant", "tool_calls": []}, task]):
        history = [task, *suffix]
        unchanged, saved = shorten_latest_batch(history)
        assert unchanged is history and saved == 0

    for count in (1, 70):
        calls = [{"id": str(i), "name": "read"} for i in range(count)]
        rows = [dict(row, tool_call_id=c["id"]) for c in calls]
        history = [task, dict(assistant, tool_calls=calls), *rows, task]
        original = json.dumps(history)
        reduced, saved = shorten_latest_batch(history)
        assert json.dumps(history) == original and reduced[-1] == task
        assert saved == count * (3000 - (1500 if count == 1 else 128))
        assert [r["tool_call_id"] for r in reduced[2:-1]] == [c["id"] for c in calls]
        for r in reduced[2:-1]:
            assert r["content"].startswith('界"\n') and r["content"].endswith('界"\n')
            assert "Middle omitted" in r["content"]


def test_metered_batch_retries(tmp_path):
    from dataclasses import replace

    (tmp_path / "large").write_text("a" * 10000)
    calls = [ToolCall(str(i), "read", {"path": "large"}) for i in range(5)]
    parts = tuple({"functionCall": {"name": c.name, "args": c.arguments}, "thoughtSignature": c.id}
                  for c in calls)
    batch = replace(_turn(*calls), raw_model_parts=parts)
    old = _turn(ToolCall("prior", "read", {"path": "large"}))
    refusal = LLMResponse("", LLMUsage(10, 3, 2, 1), 0.01, error="overflow", is_context_overflow=True)
    checkpoint = LLMResponse("checkpoint", LLMUsage(20, 5, 4, 2), 0.02)
    done = LLMResponse("done", LLMUsage(), 0)
    for retries, limit, expected, attempts in [
        (0, 0, "llm_error:overflow", 3), (1, 0, "llm_error:overflow", 5),
        (3, 0.03, "cost_limit_reached", 4), (3, 0.04, "cost_limit_reached", 5),
        (2, 0, "completed", 6),
    ]:
        script = _Script([old, batch, refusal, checkpoint, refusal, done])
        trace = tmp_path / "trace"
        result = solve_task(task_id="budget", worktree=tmp_path, llm=script, problem_statement="inspect",
                            config=HarnessConfig(max_steps=4, max_overflow_retries=retries, cost_limit_usd=limit),
                            atif_out=trace)
        assert result.exit_reason == expected and len(script.history) == attempts
        units = 1 + 2 * (attempts >= 4) + (attempts >= 5)
        assert result.total_tokens == 13 * units and result.thinking_tokens == units
        assert json.loads(trace.read_text())["final_metrics"] == {
            "total_prompt_tokens": 10 * units, "total_completion_tokens": 3 * units,
            "total_cached_tokens": 3 * units - (attempts >= 4), "total_cost_usd": 0.01 * units}
    retry = script.history[-1]
    contents = GeminiClient(model="mock", api_key="dummy")._build_contents(retry)
    assert [m["role"] for m in contents] == ["user", "model", "user"]
    assert contents[1]["parts"] == list(parts)
    replies = contents[2]["parts"]
    assert replies[-1]["text"].startswith("2 turns remaining")
    assert [p["functionResponse"]["response"]["output"] for p in replies[:-1]] == [
        m["content"] for m in retry[3:-1]]
    assert all("Middle omitted" in m["content"] for m in retry[3:-1])


def test_trim_state_across_image_omission_and_cutoff(tmp_path):
    (tmp_path / "a.png").write_bytes(_pixel())
    (tmp_path / "large").write_text("a" * 10000)
    read = ToolCall("text", "read", {"path": "large"})
    batch = _turn(ToolCall("img", "read", {"path": "a.png"}), read)
    refusal = LLMResponse("", LLMUsage(), 0, error="overflow", is_context_overflow=True)
    cutoff = LLMResponse("", LLMUsage(), 0, finish_reason="length")
    script = _Script([batch, refusal, refusal, cutoff, refusal])
    script.supports_image_parts = True
    result = solve_task(task_id="mixed", worktree=tmp_path, llm=script, problem_statement="inspect",
                        config=HarnessConfig(max_steps=0, allow_images=True))
    assert result.exit_reason == "llm_error:text_retry_failed"
    assert json.dumps(script.history).count("base64,") == 1
    assert script.history[1][:-1] == script.history[2][:-1]
    assert "Images omitted" in script.history[2][-1]["content"]
    assert "Middle omitted" in script.history[3][-2]["content"]
    assert script.history[3][:-1] == script.history[4][:-1]
    assert "Output limit" in script.history[4][-1]["content"]
    assert sum("overflow_trim_chars" in e for e in result.trajectory) == 1

    script = _Script([_turn(read), refusal, _turn(read), refusal, LLMResponse("summary", LLMUsage(), 0),
                      refusal, LLMResponse("done", LLMUsage(), 0)])
    result = solve_task(task_id="fresh", worktree=tmp_path, llm=script, problem_statement="inspect",
                        config=HarnessConfig(max_steps=0, max_overflow_retries=3))
    assert result.exit_reason == "completed" and result.steps == 3 and result.compactions == 1
    assert sum("overflow_trim_chars" in e for e in result.trajectory) == 2


def test_headless_lookup_prefix(tmp_path, monkeypatch):
    from veriloop_harness.cli import main

    task, trace = tmp_path / "task", tmp_path / "trace"
    task.write_text("inspect")
    (tmp_path / "long").write_text("except ValueError:\n" * 300)
    (tmp_path / "short").write_text("pass\n")
    monkeypatch.setenv("LOCAL_TEST_KEY", "dummy")
    for long_steps, events in [
        (range(1, 30), {8: [1], 16: list(range(2, 10)), 24: list(range(10, 18))}),
        ({2}, {16: [2]}),
        (set(), {}),
    ]:
        with _wire_endpoint() as (url, requests, replies):
            calls = []
            for i in range(1, 30):
                path = "long" if i in long_steps else "short"
                call = {"id": str(i), "type": "function", "function": {
                    "name": "read", "arguments": json.dumps({"path": path}, indent=2)}}
                calls.append(call)
                replies.append((200, {"reasoning_content": "inspect", "tool_calls": [call]}))
            replies.append((200, {"content": "done"}))
            assert main(["exec", "--task-file", str(task), "--workspace", str(tmp_path),
                         "--model", "mock", "--base-url", url, "--api-key-env", "LOCAL_TEST_KEY",
                         "--atif-out", str(trace), "--max-steps", "30"]) == 0
            assert len(requests) == 30 and not replies

        originals = []
        saved = 0
        for n, (before, after) in enumerate(zip(requests, requests[1:]), 1):
            assert before["tools"] == after["tools"]
            old, new = before["messages"], after["messages"]
            changed = []
            for a, b in zip(old, new):
                if a == b:
                    continue
                assert a["role"] == "tool" and b == dict(a, content=b["content"])
                full, brief = a["content"], b["content"]
                assert len(full) > 1600 and len(brief) < len(full)
                assert brief.startswith(full[:240]) and brief.endswith(full[-160:])
                assert "Older lookup" in brief and "offset=251" in brief
                changed.append(int(a["tool_call_id"]))
                saved += len(full) - len(brief)
            assert changed == events.get(n, [])
            assistant, result, *feedback = new[len(old):]
            assert assistant["tool_calls"] == [calls[n - 1]] and assistant["reasoning_content"] == "inspect"
            assert result["role"] == "tool" and result["tool_call_id"] == str(n)
            assert all(m["role"] == "user" for m in feedback)
            assert (len(result["content"]) > 1600) == (n in long_steps)
            originals.append((str(n), result["content"]))

        report = json.loads(trace.read_text())
        assert report["extra"]["exit_reason"] == "completed" and report["extra"]["compactions"] == 0
        assert report["extra"]["pruned_count"] == sum(map(len, events.values()))
        assert report["extra"]["removed_chars"] == saved
        assert report["final_metrics"]["total_prompt_tokens"] == 300
        assert report["final_metrics"]["total_completion_tokens"] == 60
        assert [(r["source_call_id"], r["content"]) for s in report["steps"]
                for r in s.get("observation", {}).get("results", [])] == originals


def test_headless_completion_review(tmp_path, monkeypatch):
    from veriloop_harness.cli import main

    task, trace = tmp_path / "task", tmp_path / "trace"
    task.write_text("Change x to y")
    (tmp_path / "a").write_text("x")
    (tmp_path / "check.py").write_text(
        "import unittest, pathlib\n"
        "class Check(unittest.TestCase):\n"
        "    def test_value(self):\n"
        "        self.assertEqual(pathlib.Path('a').read_text(), 'y')\n"
    )
    monkeypatch.setenv("LOCAL_TEST_KEY", "dummy")

    def call(cid, name, **args):
        return {"id": cid, "type": "function", "function": {
            "name": name, "arguments": json.dumps(args)}}

    edit = call("e", "edit", path="a", oldText="x", newText="y")
    check = "python3 -m unittest check"
    with _wire_endpoint() as (url, requests, replies):
        replies.extend([
            (200, {"tool_calls": [edit, call("a", "bash", command=check)]}),
            (200, {"tool_calls": [call("b", "bash", command=check)]}),
            (200, {"content": "done"}),
        ])
        assert main(["exec", "--task-file", str(task), "--workspace", str(tmp_path),
                     "--model", "mock", "--base-url", url, "--api-key-env", "LOCAL_TEST_KEY",
                     "--atif-out", str(trace), "--max-steps", "0"]) == 0
        assert len(requests) == 3 and not replies

    assert all("temperature" not in r for r in requests)
    first, second, last = [r["messages"] for r in requests]
    assert first[0]["role"] == "system"
    assert "Compare each requirement" in first[0]["content"]
    assert second[:len(first)] == first and last[:len(second)] == second
    assert [m["role"] for m in second[len(first):]] == ["assistant", "tool", "tool", "user"]
    assert [m["tool_call_id"] for m in second[-3:-1]] == ["e", "a"]
    assert second[-1]["content"] == _REVIEW_HINT
    assert [m["role"] for m in last[len(second):]] == ["assistant", "tool"]
    assert last[-1]["tool_call_id"] == "b"
    assert all("Ran 1 test" in m["content"] and "OK" in m["content"] for m in (second[-2], last[-1]))

    report = json.loads(trace.read_text())
    steps = report["steps"]
    assert [s["source"] for s in steps] == ["user", "agent", "user", "agent", "agent"]
    assert steps[2]["message"] == _REVIEW_HINT
    assert [r["source_call_id"] for s in steps
            for r in s.get("observation", {}).get("results", [])] == ["e", "a", "b"]
    assert report["final_metrics"]["total_prompt_tokens"] == 30
    assert report["final_metrics"]["total_completion_tokens"] == 6
    assert report["extra"]["exit_reason"] == "completed"
