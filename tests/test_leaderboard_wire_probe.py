"""End-to-end local wire-probe simulating `harness-hub/harness-leaderboard`'s OpenAI metering proxy & ATIF-v1.7 validator.

Zero external network or API spend: spins up an in-process localhost HTTP server implementing
`/v1/chat/completions`, runs the real headless CLI (`python3 -m veriloop_harness.cli exec`), and asserts:
  1. Exact OpenAI Chat Completions wire contract (`tools` with 4 canonical tools, `reasoning_effort`,
     `max_completion_tokens`, NO forced `temperature`, `Authorization: Bearer ...` header).
  2. `reasoning_content` preserved verbatim across multi-turn tool calls.
  3. Inference API key scrubbed from child `bash` environment (`env` sees ZERO `HLB_VERILOOP_API_KEY`).
  4. Background daemon started in `bash` survives tool exit without blocking.
  5. HTTP 400 context-overflow refusal triggers same-model compaction and retries cleanly.
  6. Emitted `trajectory.json` satisfies Harbor ATIF-v1.7 schema invariants.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any


def test_harness_leaderboard_wire_probe_and_atif(tmp_path: Path) -> None:
    wt = tmp_path / "workspace"
    wt.mkdir()
    (wt / "app.py").write_text("VALUE = 1\n", encoding="utf-8")

    captured_requests: list[dict[str, Any]] = []
    captured_auth: list[str] = []
    state = {"call_idx": 0}

    class _MockMeterHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)
            captured_auth.append(self.headers.get("Authorization") or "")
            state["call_idx"] += 1
            idx = state["call_idx"]

            # Turn 1: issue parallel read + bash (checking key scrubbing & background daemon survival!)
            if idx == 1:
                payload = {
                    "id": "cmpl-1",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "Inspecting workspace and checking env isolation.",
                                "reasoning_content": "First read app.py and test bash background job.",
                                "tool_calls": [
                                    {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": json.dumps({"file_path": "app.py"})}},
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {
                                            "name": "bash",
                                            "arguments": json.dumps(
                                                {
                                                    "cmd": "echo KEY_LEN=${#HLB_VERILOOP_API_KEY}; nohup python3 -c 'import time; time.sleep(0.6)' > /tmp/vlh_bg_test.log 2>&1 & echo BG_STARTED"
                                                }
                                            ),
                                        },
                                    },
                                ],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 500,
                        "prompt_tokens_details": {"cached_tokens": 100},
                        "completion_tokens": 80,
                        "completion_tokens_details": {"reasoning_tokens": 20},
                    },
                }
                self._send_json(200, payload)
                return

            # Turn 2: edit app.py
            if idx == 2:
                payload = {
                    "id": "cmpl-2",
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "Updating VALUE to 2.",
                                "reasoning_content": "Change VALUE = 1 to VALUE = 2.",
                                "tool_calls": [
                                    {
                                        "id": "call_3",
                                        "type": "function",
                                        "function": {
                                            "name": "edit",
                                            "arguments": json.dumps({"path": "app.py", "old_string": "VALUE = 1", "new_string": "VALUE = 2"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 50},
                }
                self._send_json(200, payload)
                return

            # Turn 3: simulate strict provider HTTP 400 context overflow -> must trigger compaction (call 4) + retry (call 5)!
            if idx == 3:
                self._send_json(400, {"error": {"message": "maximum context length exceeded (prompt is too long)"}})
                return

            # Turn 4: compaction summary call (tools must be omitted!)
            if idx == 4:
                payload = {
                    "id": "cmpl-compact",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Checkpoint: updated app.py VALUE from 1 to 2.",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 600, "completion_tokens": 30},
                }
                self._send_json(200, payload)
                return

            # Turn 5: final completion after compaction retry
            payload = {
                "id": "cmpl-5",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Updated app.py VALUE to 2 and verified cleanly.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 450, "completion_tokens": 25},
            }
            self._send_json(200, payload)

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = HTTPServer(("127.0.0.1", 0), _MockMeterHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        atif_out = tmp_path / "logs" / "trajectory.json"
        pkg_src = Path(__file__).resolve().parents[1] / "src"
        env = dict(os.environ)
        if not env.get("PYTHONPATH"):
            env["PYTHONPATH"] = str(pkg_src)
        env["HLB_VERILOOP_API_KEY"] = "hlb-secret-wire-token-999"

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "veriloop_harness.cli",
                "exec",
                "--workspace",
                str(wt),
                "--protocol",
                "openai",
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "deepseek-ai/DeepSeek-V4.1-Flash",
                "--api-key-env",
                "HLB_VERILOOP_API_KEY",
                "--effort",
                "high",
                "--context-window",
                "262144",
                "--max-output-tokens",
                "65536",
                "--input-modalities",
                "text",
                "--atif-out",
                str(atif_out),
            ],
            input="Change VALUE in app.py from 1 to 2.\n",
            text=True,
            capture_output=True,
            env=env,
            timeout=30,
        )
    finally:
        server.shutdown()
        server.server_close()

    assert proc.returncode == 0, f"CLI failed: {proc.stderr}"
    assert (wt / "app.py").read_text(encoding="utf-8") == "VALUE = 2\n"

    # 1. Wire-probe assertions
    assert len(captured_requests) == 5
    assert all(a == "Bearer hlb-secret-wire-token-999" for a in captured_auth)
    r1 = captured_requests[0]
    assert r1["model"] == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert r1["reasoning_effort"] == "high"
    assert r1["max_completion_tokens"] == 65536
    assert "temperature" not in r1  # Never force temperature!
    assert [t["function"]["name"] for t in r1["tools"]] == ["bash", "read", "edit", "write"]

    # 2. reasoning_content preserved on Turn 2 AND key scrubbed from bash output!
    r2 = captured_requests[1]
    asst_turn1 = next(m for m in r2["messages"] if m["role"] == "assistant")
    assert asst_turn1["reasoning_content"] == "First read app.py and test bash background job."
    bash_tool_msg = next(m for m in r2["messages"] if m["role"] == "tool" and m["tool_call_id"] == "call_2")
    assert "KEY_LEN=0" in bash_tool_msg["content"]
    assert "BG_STARTED" in bash_tool_msg["content"]
    assert "hlb-secret-wire-token-999" not in bash_tool_msg["content"]

    # 3. Overflow compaction call (call 4) sent WITHOUT tools, and Turn 5 has <CONTEXT_SUMMARY>
    r4_compact = captured_requests[3]
    assert "tools" not in r4_compact
    r5_retry = captured_requests[4]
    assert any("<CONTEXT_SUMMARY>" in str(m.get("content") or "") for m in r5_retry["messages"])

    # 4. Strict Harbor ATIF-v1.7 trajectory assertions
    assert atif_out.is_file()
    atif = json.loads(atif_out.read_text(encoding="utf-8"))
    assert atif["schema_version"] == "ATIF-v1.7"
    assert atif["agent"]["name"] == "veriloop-harness"
    assert atif["agent"]["model_name"] == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert [s["step_id"] for s in atif["steps"]] == list(range(1, len(atif["steps"]) + 1))
    assert atif["steps"][0]["source"] == "user"
    assert atif["steps"][1]["reasoning_content"] == "First read app.py and test bash background job."
    assert atif["steps"][1]["reasoning_effort"] == "high"
    assert atif["extra"]["exit_reason"] == "completed"
    assert atif["extra"]["compactions"] == 1
