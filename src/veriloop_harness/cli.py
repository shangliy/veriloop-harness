"""Headless CLI entrypoint for `veriloop-harness` (compatible with Harbor & Harness Leaderboard)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from . import HARNESS_GEN, __version__
from .agent import HarnessConfig, solve_task
from .llm import GeminiClient, OpenAIChatClient


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="veriloop-harness", description="Single-model autonomous coding-agent harness.")
    ap.add_argument("--version", action="version", version=f"veriloop-harness {__version__} ({HARNESS_GEN})")
    sub = ap.add_subparsers(dest="command")

    p_exec = sub.add_parser("exec", help="Run headlessly on a task prompt from stdin or --task-file.")
    p_exec.add_argument("--workspace", default=".", help="Workspace directory (default: current working directory).")
    p_exec.add_argument("--task-file", default="", help="Read task prompt from file instead of stdin.")
    p_exec.add_argument("--protocol", choices=["openai", "gemini"], default="openai", help="Model wire protocol.")
    p_exec.add_argument("--base-url", default="https://api.openai.com/v1", help="OpenAI-compatible API base URL.")
    p_exec.add_argument("--model", required=True, help="Model ID.")
    p_exec.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding the inference API key.")
    p_exec.add_argument("--key-file", default="", help="Optional path to a local API key file.")
    p_exec.add_argument("--effort", default="", help="Optional reasoning effort (e.g., low, medium, high, max).")
    p_exec.add_argument("--context-window", type=int, default=262_144, help="Model context window in tokens.")
    p_exec.add_argument("--max-output-tokens", type=int, default=0, help="Optional max output tokens (0 = provider default).")
    p_exec.add_argument("--input-modalities", default="text", help="Comma-separated modalities (e.g. text or text,image).")
    p_exec.add_argument("--max-steps", type=int, default=0, help="Max agent turns (0 = unlimited).")
    p_exec.add_argument("--cost-limit", type=float, default=0.0, help="Optional USD cost cap (0 = unlimited).")
    p_exec.add_argument("--cmd-timeout", type=int, default=300, help="Default bash command timeout in seconds.")
    p_exec.add_argument("--task-timeout", type=int, default=0, help="Optional overall task timeout in seconds (0 = unlimited).")
    p_exec.add_argument("--max-obs-chars", type=int, default=12_000, help="Max bash output chars before shaping.")
    p_exec.add_argument("--prune-policy", choices=["every_8", "off", "breakeven"], default="every_8", help="Observation pruning policy.")
    p_exec.add_argument("--empty-reply-policy", choices=["finish", "retry_1", "retry_2"], default="finish", help="Empty-reply handling policy.")
    p_exec.add_argument("--bwrap", action="store_true", help="Enable bwrap --unshare-net isolation around bash calls.")
    p_exec.add_argument("--atif-out", default="", help="Write Harbor ATIF-v1.7 trajectory JSON to this path.")
    p_exec.add_argument("--json-out", default="", help="Optional path for summary telemetry JSON.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.command != "exec":
        ap.print_help()
        return 0

    task_text = (
        Path(args.task_file).read_text(encoding="utf-8")
        if args.task_file
        else sys.stdin.read()
    )
    if not task_text.strip():
        print("Error: empty task prompt (pass via stdin or --task-file).", file=sys.stderr)
        return 2

    max_out = args.max_output_tokens if args.max_output_tokens > 0 else None
    effort = args.effort.strip() or None
    if args.protocol == "gemini":
        llm = GeminiClient(
            model=args.model,
            key_file=args.key_file or None,
            max_output_tokens=max_out,
            reasoning_effort=effort,
        )
    else:
        llm = OpenAIChatClient(
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            key_file=args.key_file or None,
            reasoning_effort=effort,
            max_output_tokens=max_out,
        )

    modalities = {m.strip().lower() for m in str(args.input_modalities).split(",") if m.strip()}
    cfg = HarnessConfig(
        max_steps=args.max_steps,
        cost_limit_usd=args.cost_limit,
        cmd_timeout_sec=args.cmd_timeout,
        task_timeout_sec=args.task_timeout,
        context_window=args.context_window,
        max_obs_chars=args.max_obs_chars,
        prune_policy=args.prune_policy,
        empty_reply_policy=args.empty_reply_policy,
        use_bwrap=bool(args.bwrap),
        allow_images=("image" in modalities),
        require_non_empty_diff=False,
    )
    res = solve_task(
        task_id=Path(args.workspace).resolve().name,
        problem_statement=task_text,
        worktree=Path(args.workspace).resolve(),
        llm=llm,
        config=cfg,
        atif_out=args.atif_out or None,
    )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if res.final_message:
        print(res.final_message)
    return 0 if not res.exit_reason.startswith("llm_error:") else 1


if __name__ == "__main__":
    raise SystemExit(main())
