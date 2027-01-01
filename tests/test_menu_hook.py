"""Unit tests for fixed_schemas_v1 + independent allowed_tools E=3 harness hooks."""

from __future__ import annotations

import json
from pathlib import Path
import sys

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from veriloop_harness.agent import HarnessConfig, solve_task
from veriloop_harness.llm import GeminiClient, LLMResponse, LLMUsage, ToolCall
from veriloop_harness.tools import (
    MENU_UNAVAILABLE_ERROR,
    TOOL_INVENTORY,
    TOOL_SCHEMAS,
    canonical_tool_schemas_bytes,
    canonical_tool_schemas_sha256,
)


def _first_candidate_table() -> tuple[str, ...]:
    """32-entry verified table for `((READ_EDIT if quiet else FULL) if window else FULL)` with edit/pass mask."""
    from itertools import product

    out = []
    for window, quiet, unedited, _repeated, passed in product((False, True), repeat=5):
        if window and quiet and unedited and not passed:
            out.append("READ_EDIT")
        else:
            out.append("FULL")
    return tuple(out)


def test_fixed_schemas_v1_and_step13_menu_enforcement_and_step14_reset(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "app.py").write_text("X = 1\n", encoding="utf-8")
    marker = wt / "should_not_run.txt"

    seen_calls: list[tuple[bytes, tuple[str, ...] | None]] = []
    u = LLMUsage(100, 50, 20, 0)

    class SpyLLM:
        model = "fake-gemini"

        def __init__(self) -> None:
            self.turn = 0

        def complete(self, *, system_prompt, messages, tools=None, allowed_tools=None):
            self.turn += 1
            seen_calls.append((canonical_tool_schemas_bytes(tools or ()), tuple(allowed_tools) if allowed_tools is not None else None))
            # Turns 1..12: distinct non-repeated read/bash calls (no edits) -> step 13 is window=True, quiet=True, unedited=True!
            if self.turn <= 12:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(
                            id=f"c_{self.turn}",
                            name="read",
                            arguments={"path": "app.py", "offset": 1, "limit": self.turn},
                            raw_arguments="{}",
                        )
                    ],
                    usage=u,
                    cost_usd=0.0,
                    finish_reason="stop",
                )
            # Turn 13 (READ_EDIT active!): emit 3 sibling calls: bash pytest (blocked check!), bash touch (blocked non-check!), read (allowed!)
            if self.turn == 13:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(id="c13_a", name="bash", arguments={"command": "pytest -q"}, raw_arguments="{}"),
                        ToolCall(id="c13_b", name="bash", arguments={"command": f"echo bad > {marker}"}, raw_arguments="{}"),
                        ToolCall(id="c13_c", name="read", arguments={"path": "app.py"}, raw_arguments="{}"),
                    ],
                    usage=u,
                    cost_usd=0.0,
                    finish_reason="stop",
                )
            # Turn 14 (reset to FULL!): bash succeeds!
            if self.turn == 14:
                return LLMResponse(
                    text="",
                    tool_calls=[
                        ToolCall(id="c14", name="bash", arguments={"command": "echo reset_ok"}, raw_arguments="{}"),
                    ],
                    usage=u,
                    cost_usd=0.0,
                    finish_reason="stop",
                )
            return LLMResponse(text="Done", tool_calls=[], usage=u, cost_usd=0.0, finish_reason="stop")

    table = _first_candidate_table()
    res = solve_task(
        task_id="t_menu",
        problem_statement="fix",
        worktree=wt,
        llm=SpyLLM(),
        config=HarnessConfig(max_steps=30, use_bwrap=False, menu_table=table),
    )
    assert res.exit_reason == "completed"
    assert res.steps == 15
    # Exact fixed_schemas_v1 invariant: identical schema bytes on EVERY turn!
    expected_bytes = canonical_tool_schemas_bytes(TOOL_SCHEMAS)
    expected_sha = canonical_tool_schemas_sha256(TOOL_SCHEMAS)
    assert all(b == expected_bytes for b, _ in seen_calls)
    # Step 1..12 FULL, Step 13 READ_EDIT, Step 14..15 FULL
    assert all(a == TOOL_INVENTORY for _, a in seen_calls[:12])
    assert seen_calls[12][1] == ("read", "edit")
    assert seen_calls[13][1] == TOOL_INVENTORY
    assert seen_calls[14][1] == TOOL_INVENTORY
    # Zero side effects from blocked bash call on step 13
    assert not marker.exists()
    # Menu observations record exact blocked_calls=2 and blocked_checks=1 on step 13
    assert len(res.menu_observations) == 15
    obs13 = res.menu_observations[12]
    assert obs13["step"] == 13
    assert obs13["retry"] == 0
    assert obs13["state"] == [True, True, True, False, False]
    assert obs13["allowed_tools"] == "READ_EDIT"
    assert obs13["schemas_sha256"] == expected_sha
    assert obs13["blocked_calls"] == 2
    assert obs13["blocked_checks"] == 1
    # Step 13 denied calls received fixed MENU_UNAVAILABLE_ERROR
    act13 = res.trajectory[12]["actions"]
    assert act13[0]["obs_excerpt"] == MENU_UNAVAILABLE_ERROR and act13[0]["is_error"] is True
    assert act13[1]["obs_excerpt"] == MENU_UNAVAILABLE_ERROR and act13[1]["is_error"] is True
    assert act13[2]["is_error"] is False


def test_gemini_client_validated_tool_config_keeps_tools_identical(monkeypatch) -> None:
    captured_bodies: list[dict] = []

    class DummyResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {
                    "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "ok"}]}}],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2},
                }
            ).encode("utf-8")

    import urllib.request

    def fake_urlopen(req, timeout=0):
        captured_bodies.append(json.loads(req.data.decode("utf-8")))
        return DummyResp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = GeminiClient(model="gemini-3.1-flash-lite", api_key="dummy")
    client.complete(system_prompt="sys", messages=[{"role": "user", "content": "hi"}], tools=TOOL_SCHEMAS, allowed_tools=TOOL_INVENTORY)
    client.complete(system_prompt="sys", messages=[{"role": "user", "content": "hi"}], tools=TOOL_SCHEMAS, allowed_tools=("read", "edit"))
    client.complete(system_prompt="sys", messages=[{"role": "user", "content": "hi"}], tools=TOOL_SCHEMAS)

    assert len(captured_bodies) == 3
    # tools (`functionDeclarations`) stay 100% byte-identical across ALL three calls!
    assert captured_bodies[0]["tools"] == captured_bodies[1]["tools"] == captured_bodies[2]["tools"]
    assert captured_bodies[0]["toolConfig"] == {
        "functionCallingConfig": {"mode": "VALIDATED", "allowedFunctionNames": ["bash", "read", "edit", "write"]}
    }
    assert captured_bodies[1]["toolConfig"] == {
        "functionCallingConfig": {"mode": "VALIDATED", "allowedFunctionNames": ["read", "edit"]}
    }
    assert "toolConfig" not in captured_bodies[2]
