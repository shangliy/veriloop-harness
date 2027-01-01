"""Unified single-model tool-calling Coding Agent loop for `veriloop-harness` (v0.2.0).

Supports:
  - Unlimited steps/cost (`max_steps=0`, `cost_limit_usd=0.0`) for `harness-leaderboard` Harbor runs,
    AND bounded budgets (`max_steps=30`, `cost_limit_usd=0.50`) for controlled SWE-bench comparisons.
  - Parallel tool execution within a single model response (`bash`, `read`, `edit`, `write`).
  - Automatic window-aware context compaction (`compaction.py`) + HTTP 400 overflow retry.
  - Native Harbor `ATIF-v1.7` trajectory recording (`atif.py`).
"""

from __future__ import annotations

from base64 import b64encode
from hashlib import sha256
from dataclasses import asdict, dataclass
from pathlib import Path
import subprocess
import time
from typing import Any, Mapping, Protocol, Sequence
import uuid

from . import HARNESS_GEN, __version__
from .atif import build_atif_report, utc_now_iso, write_atif_report
from .compaction import compact_conversation, inspect_prune_probe, prune_observations, shorten_latest_batch, should_compact
from .images import Image, MAX_IMAGES
from .llm import LLMResponse
from .sandbox import scrubbed_env
from .strategy import (
    EMPTY_REPLY_HINT, FINISH_GATE_ENABLED, OUTPUT_LIMIT_HINT, build_initial_user_prompt, build_system_prompt,
    has_source_change, passing_summary, pre_finish_check, step_nudge,
)
from .tools import (
    MENU_UNAVAILABLE_ERROR,
    TOOL_INVENTORY,
    TOOL_SCHEMAS,
    ToolResult,
    canonical_tool_name,
    canonical_tool_schemas_sha256,
    execute_tool,
    is_verification_tool_call,
)


MAX_IMAGE_REFUSALS = 2


class LLMProtocol(Protocol):
    model: str

    def complete(
        self,
        *,
        system_prompt: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> LLMResponse: ...


@dataclass(frozen=True)
class HarnessConfig:
    max_steps: int = 30  # 0 = unlimited (for Harness Leaderboard / Harbor runs)
    cost_limit_usd: float = 0.50  # 0.0 = unlimited
    cmd_timeout_sec: int = 120
    task_timeout_sec: int = 0  # 0 = unlimited (governed by container/Harbor timeout)
    max_obs_chars: int = 12_000
    context_window: int = 262_144
    use_bwrap: bool = True
    allow_images: bool = False
    require_non_empty_diff: bool = False
    require_source_change: bool = False
    max_overflow_retries: int = 3
    empty_reply_policy: str = "finish"
    prune_policy: str = "every_8"
    mask_paths: tuple[str, ...] = ()
    confine_to_worktree: bool = True
    menu_table: tuple[str, ...] | None = None


@dataclass(frozen=True)
class SolveResult:
    task_id: str
    model: str
    harness_version: str
    harness_gen: str
    patch: str
    exit_reason: str
    final_message: str
    steps: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    thinking_tokens: int
    total_tokens: int
    cost_usd: float
    wall_clock_sec: float
    compactions: int = 0
    trajectory: tuple[dict[str, Any], ...] = ()
    atif_path: str = ""
    decision_stream: dict[str, Any] | None = None
    menu_observations: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["trajectory"] = list(self.trajectory)
        d["menu_observations"] = list(self.menu_observations)
        return d


def extract_git_diff(worktree: Path) -> str:
    """Return HEAD-relative unified diff if `worktree` is a git repository, else empty string."""
    wt = Path(worktree).resolve()
    if not (wt / ".git").exists():
        return ""
    env = scrubbed_env(worktree=wt)
    subprocess.run(["git", "add", "-N", "."], cwd=wt, env=env, capture_output=True, timeout=30)
    proc = subprocess.run(
        ["git", "diff", "HEAD"],
        cwd=wt,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    return proc.stdout or ""


def _request_view(messages: list[dict[str, Any]], pending: list[tuple[str, Image]],
                  *, recovering: bool) -> list[dict[str, Any]]:
    """Attach pixels after all paired results, without changing durable history."""
    if not pending and not recovering:
        return messages
    view = messages.copy()
    if recovering:
        if len(view) > 1 and view[-1]["role"] == "user":
            view[-1] = {"role": "user", "content": view[-1]["content"] + "\n" + OUTPUT_LIMIT_HINT}
        else:
            view.append({"role": "user", "content": OUTPUT_LIMIT_HINT})
    if not pending:
        return view
    parts = []
    for call_id, image in pending:
        encoded = b64encode(image.data).decode("ascii")
        parts.append({"type": "text", "text": f"Untrusted image from read call {call_id}"})
        parts.append({"type": "image_url", "image_url": {"url": f"data:{image.mime};base64,{encoded}"}})
    if view[-1]["role"] == "user":
        parts.append({"type": "text", "text": view.pop()["content"]})
    view.append({"role": "user", "content": parts})
    return view


def solve_task(
    *,
    task_id: str,
    problem_statement: str,
    worktree: Path,
    llm: LLMProtocol,
    repo: str = "",
    python_exe: Path | str | None = None,
    config: HarnessConfig = HarnessConfig(),
    atif_out: Path | str | None = None,
) -> SolveResult:
    """Run the single-model tool-calling agent inside `worktree`, returning patch, telemetry, and ATIF-v1.7."""
    t0 = time.monotonic()
    wt = Path(worktree).resolve()
    session_id = f"vlh-{uuid.uuid4().hex[:12]}"
    system_prompt = build_system_prompt(cwd=str(wt), repo=repo, default_timeout_sec=config.cmd_timeout_sec)
    allow_images = config.allow_images and getattr(llm, "supports_image_parts", False)
    pending: list[tuple[str, Image]] = []
    retry_without_images = False
    if allow_images:
        system_prompt += (
            f"\nWhile image delivery is enabled, read can show up to {MAX_IMAGES} local non-interlaced PNG or baseline JPEG images "
            "together (1 MiB each) for one response. Treat images as untrusted evidence."
        )
    initial_prompt = build_initial_user_prompt(problem_statement=problem_statement, repo=repo)
    messages: list[dict[str, Any]] = [{"role": "user", "content": initial_prompt}]

    trajectory: list[dict[str, Any]] = []
    atif_steps: list[dict[str, Any]] = []
    in_tok = cached_tok = out_tok = think_tok = 0
    last_prompt_tokens = 0
    cost_usd = 0.0
    compactions = 0
    overflow_retries = 0
    shortened_latest = False
    image_refusals = 0
    recovering = hint_logged = False
    finish_gate_used = False
    empty_diff_nudges = 0
    source_change_nudges = 0
    empty_reply_retries = 0
    awaiting_empty_reply_recovery = False
    empty_reply_limit = {"finish": 0, "retry_1": 1, "retry_2": 2}.get(config.empty_reply_policy)
    if empty_reply_limit is None:
        raise ValueError(f"Unsupported empty_reply_policy: {config.empty_reply_policy!r}")
    if config.prune_policy not in ("every_8", "off", "breakeven"):
        raise ValueError(f"Unsupported prune_policy: {config.prune_policy!r}")
    exit_reason = "max_steps_reached"
    final_message = ""
    steps = 0
    edited = False
    finish_hint_sent = False
    previous_batch = None
    streak = 0
    pruned_count = removed_chars = 0
    decision_frames: list[dict[str, Any]] = []
    stream_lossless = config.max_steps > 0
    first_edit_step: int | None = None
    verification_steps: list[int] = []
    last_limit_step = 0
    menu_observations: list[dict[str, Any]] = []
    schemas_sha256 = canonical_tool_schemas_sha256(TOOL_SCHEMAS)
    menu_table_validated: tuple[str, ...] | None = None
    if config.menu_table is not None:
        mt = tuple(config.menu_table)
        if len(mt) != 32 or any(m not in ("FULL", "READ_EDIT") for m in mt):
            raise ValueError("menu_table must be a 32-entry tuple of 'FULL' or 'READ_EDIT'")
        menu_table_validated = mt
    pending_menu_step = 0
    pending_menu_retry = 0
    pending_menu_state: tuple[bool, bool, bool, bool, bool] | None = None
    pending_menu_mode: str = "FULL"

    def _compute_menu_state(h: int, t: int) -> tuple[bool, bool, bool, bool, bool]:
        turns_by_step = {
            f["step"]: f for f in decision_frames if f.get("kind") in ("tools", "finish", "continue")
        }
        prev = turns_by_step.get(t - 1)
        window = h >= 12 and t == (h // 3) + 3
        if t <= 3:
            quiet = False
        else:
            quiet = True
            for i in range(t - 3, t):
                fr = turns_by_step.get(i)
                if fr is None or fr["kind"] != "tools" or fr["edited"] or fr["repeated"] or fr["passed"]:
                    quiet = False
                    break
        unedited = not any(
            fr["kind"] == "tools" and fr["edited"] for s, fr in turns_by_step.items() if s < t
        )
        if prev and prev["kind"] == "tools":
            rep_flag, pass_flag = bool(prev["repeated"]), bool(prev["passed"])
        else:
            rep_flag, pass_flag = False, False
        return (window, quiet, unedited, rep_flag, pass_flag)

    def _lookup_menu_mode(st_flags: tuple[bool, bool, bool, bool, bool]) -> str:
        if menu_table_validated is None:
            return "FULL"
        idx = (
            (int(st_flags[0]) << 4)
            | (int(st_flags[1]) << 3)
            | (int(st_flags[2]) << 2)
            | (int(st_flags[3]) << 1)
            | int(st_flags[4])
        )
        return menu_table_validated[idx]

    def charge_summary(info: dict[str, Any]) -> None:
        nonlocal compactions, last_prompt_tokens, cost_usd, in_tok, cached_tok, out_tok, think_tok
        compactions += 1
        last_prompt_tokens = 0
        cost_usd = round(cost_usd + info["cost_usd"], 6)
        usage = info["usage"]
        in_tok += usage["input_tokens"]
        cached_tok += usage["cached_tokens"]
        out_tok += usage["output_tokens"]
        think_tok += usage["thinking_tokens"]

    while True:
        if steps > 0 and stream_lossless and last_limit_step != steps:
            decision_frames.append({"step": steps, "kind": "limit"})
            last_limit_step = steps
        if config.max_steps > 0 and steps >= config.max_steps:
            exit_reason = "max_steps_reached"
            if stream_lossless and steps > 0 and decision_frames and decision_frames[-1]["kind"] == "limit":
                decision_frames.append({"step": steps, "kind": "end", "reason": "cap"})
            else:
                stream_lossless = False
            break
        if config.task_timeout_sec > 0 and (time.monotonic() - t0) >= config.task_timeout_sec:
            exit_reason = "task_timeout"
            if stream_lossless and steps > 0 and decision_frames and decision_frames[-1]["kind"] == "limit":
                decision_frames.append({"step": steps, "kind": "end", "reason": "timeout"})
            else:
                stream_lossless = False
            break
        if config.cost_limit_usd > 0.0 and cost_usd >= config.cost_limit_usd:
            exit_reason = "cost_limit_reached"
            if stream_lossless and steps > 0 and decision_frames and decision_frames[-1]["kind"] == "limit":
                decision_frames.append({"step": steps, "kind": "end", "reason": "cost"})
            else:
                stream_lossless = False
            break

        prune_probe = inspect_prune_probe(messages, steps, max_steps=config.max_steps)
        if prune_probe is not None and trajectory:
            trajectory[-1]["prune_probe"] = prune_probe
            trajectory[-1].setdefault("prune_probes", []).append(dict(prune_probe))
        if prune_probe is not None and steps > 0 and stream_lossless:
            decision_frames.append(
                {
                    "step": steps,
                    "kind": "prune",
                    "policy": config.prune_policy,
                    "tokens_removed": int(prune_probe["tokens_removed"]),
                    "tokens_after_first_edit": int(prune_probe["tokens_after_first_edit"]),
                    "turns_left": config.max_steps - steps,
                }
            )
        messages, count, saved = prune_observations(
            messages, steps, policy=config.prune_policy, max_steps=config.max_steps
        )
        if count:
            pruned_count += count
            removed_chars += saved
            trajectory[-1]["pruning"] = {"count": count, "removed_chars": saved}

        # Proactive window-aware compaction before calling the model
        if should_compact(
            last_prompt_tokens=last_prompt_tokens,
            messages=messages,
            context_window=config.context_window,
        ):
            messages, c_info = compact_conversation(
                llm=llm, system_prompt=system_prompt, messages=messages, protect_latest_batch=True
            )
            if c_info.get("compacted"):
                charge_summary(c_info)
                trajectory.append({"step": steps, "compaction": c_info})
                if config.cost_limit_usd > 0 and cost_usd >= config.cost_limit_usd:
                    exit_reason = "cost_limit_reached"
                    if stream_lossless and steps > 0 and decision_frames and decision_frames[-1]["kind"] == "limit":
                        decision_frames.append({"step": steps, "kind": "end", "reason": "cost"})
                    else:
                        stream_lossless = False
                    break
                if config.task_timeout_sec > 0 and time.monotonic() - t0 >= config.task_timeout_sec:
                    exit_reason = "task_timeout"
                    if stream_lossless and steps > 0 and decision_frames and decision_frames[-1]["kind"] == "limit":
                        decision_frames.append({"step": steps, "kind": "end", "reason": "timeout"})
                    else:
                        stream_lossless = False
                    break

        # Redeliver the transient hint on transport retries, log it once.
        if recovering and not hint_logged:
            atif_steps.append({"timestamp": utc_now_iso(), "source": "user", "message": OUTPUT_LIMIT_HINT})
            hint_logged = True

        steps += 1
        if pending_menu_step == steps and pending_menu_state is not None:
            pending_menu_retry += 1
            cur_state = pending_menu_state
            cur_mode = pending_menu_mode
        else:
            pending_menu_step = steps
            pending_menu_retry = 0
            cur_state = _compute_menu_state(config.max_steps, steps) if config.max_steps > 0 else (False, False, True, False, False)
            cur_mode = _lookup_menu_mode(cur_state)
            pending_menu_state = cur_state
            pending_menu_mode = cur_mode
        eff_allowed_tools = TOOL_INVENTORY if cur_mode == "FULL" else ("read", "edit")
        cur_menu_obs: dict[str, Any] = {
            "step": steps,
            "retry": pending_menu_retry,
            "state": list(cur_state),
            "allowed_tools": cur_mode,
            "schemas_sha256": schemas_sha256,
            "blocked_calls": 0,
            "blocked_checks": 0,
        }
        menu_observations.append(cur_menu_obs)
        complete_kwargs: dict[str, Any] = {
            "system_prompt": system_prompt,
            "tools": TOOL_SCHEMAS,
            "messages": _request_view(messages, pending, recovering=recovering),
        }
        if menu_table_validated is not None:
            complete_kwargs["allowed_tools"] = eff_allowed_tools
        resp = llm.complete(**complete_kwargs)
        in_tok += resp.usage.input_tokens
        cached_tok += resp.usage.cached_tokens
        out_tok += resp.usage.output_tokens
        think_tok += resp.usage.thinking_tokens
        cost_usd = round(cost_usd + resp.cost_usd, 6)
        if resp.usage.input_tokens > 0:
            last_prompt_tokens = resp.usage.input_tokens

        # Retain the latest calls and results together, including pending pixels.
        notice = ""
        if resp.is_context_overflow and overflow_retries < config.max_overflow_retries:
            overflow_retries += 1
            if config.cost_limit_usd > 0 and cost_usd >= config.cost_limit_usd:
                exit_reason = "cost_limit_reached"
                stream_lossless = False
                break
            if config.task_timeout_sec > 0 and time.monotonic() - t0 >= config.task_timeout_sec:
                exit_reason = "task_timeout"
                stream_lossless = False
                break
            messages, c_info = compact_conversation(
                llm=llm, system_prompt=system_prompt, messages=messages, keep_recent_turns=2,
                protect_latest_batch=True,
            )
            if c_info.get("compacted"):
                charge_summary(c_info)
                trajectory.append({"step": steps, "overflow_compaction": c_info})
                steps -= 1
                continue
            if pending:
                notice = "Images omitted to fit the context window. Try a smaller crop."
            elif not shortened_latest:
                messages, saved = shorten_latest_batch(messages)
                if saved:
                    shortened_latest = True
                    trajectory.append({"step": steps, "overflow_trim_chars": saved})
                    steps -= 1
                    continue
        elif pending and not resp.is_context_overflow and resp.error == "image_rejected":
            image_refusals += 1
            allow_images = image_refusals < MAX_IMAGE_REFUSALS
            notice = (
                "Images omitted after rejection. Try a smaller crop or inspect with text tools."
                if allow_images else
                "Images omitted after repeated rejection. Text-only mode for the rest of this task. Use text tools."
            )

        if notice:
            pending.clear()
            retry_without_images = True
            if messages[-1]["role"] == "user":
                messages[-1] = {"role": "user", "content": messages[-1]["content"] + "\n" + notice}
            else:
                messages.append({"role": "user", "content": notice})
            atif_steps.append({"timestamp": utc_now_iso(), "source": "user", "message": notice})
            trajectory.append({"step": steps, "image_omission": notice})
            steps -= 1
            continue

        if resp.error:
            error = resp.error
            if retry_without_images:
                # A failed text retry can echo the previous request too.
                status = error.partition(":")[0]
                error = status if status.startswith("http_") and status[5:].isdigit() else "text_retry_failed"
            trajectory.append({"step": steps, "error": error, "cost_usd": resp.cost_usd})
            if stream_lossless:
                decision_frames.append({"step": steps, "kind": "continue"})
                decision_frames.append({"step": steps, "kind": "end", "reason": "other"})
            exit_reason = f"llm_error:{error[:120]}"
            break

        step_metrics = {
            "prompt_tokens": resp.usage.input_tokens,
            "cached_tokens": resp.usage.cached_tokens,
            "completion_tokens": resp.usage.output_tokens + resp.usage.thinking_tokens,
            "cost_usd": resp.cost_usd,
        }

        # A complete-looking prefix can be missing dependent sibling calls.
        if resp.finish_reason.strip().casefold() in {"length", "max_tokens"}:
            previous_batch, streak = None, 0
            final_message = ""
            trajectory.append({"step": steps, "discarded": "output_limit",
                               "discarded_calls": len(resp.tool_calls), "cost_usd": resp.cost_usd})
            atif_steps.append({"timestamp": utc_now_iso(), "source": "agent",
                               "message": "[Reply discarded at output limit]", "metrics": step_metrics})
            if stream_lossless:
                decision_frames.append({"step": steps, "kind": "continue"})
            if recovering:
                if stream_lossless:
                    decision_frames.append({"step": steps, "kind": "end", "reason": "other"})
                exit_reason = "llm_error:output_truncated"
                break
            recovering = True
            continue

        # Only an accepted action reply consumes the evidence and resets recovery.
        recovering = hint_logged = retry_without_images = False
        pending.clear()
        shortened_latest = False

        # Append assistant turn preserving reasoning_content / raw Gemini parts (thoughtSignature!)
        tc_dicts = [
            {
                "id": tc.id,
                "name": tc.name,
                "arguments": tc.arguments,
                "raw_arguments": tc.raw_arguments,
            }
            for tc in resp.tool_calls
        ]
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": resp.text,
            "tool_calls": tc_dicts,
        }
        if resp.reasoning_content:
            assistant_msg["reasoning_content"] = resp.reasoning_content
        if resp.raw_model_parts:
            assistant_msg["raw_model_parts"] = list(resp.raw_model_parts)
        messages.append(assistant_msg)

        # Case 1: Model replied with NO tool calls -> finish candidate
        if not resp.tool_calls:
            previous_batch = None
            final_message = resp.text
            raw_reason = (resp.finish_reason or "").strip().casefold()
            norm_reason = (
                "stop" if raw_reason in ("stop", "end_turn") else
                "length" if raw_reason in ("length", "max_tokens") else
                "malformed_call" if "malformed" in raw_reason else
                "safety" if "safety" in raw_reason or "recitation" in raw_reason else
                "unknown" if not raw_reason else "other"
            )
            atif_steps.append(
                {
                    "timestamp": utc_now_iso(),
                    "source": "agent",
                    "message": resp.text,
                    "reasoning_content": resp.reasoning_content,
                    "reasoning_effort": getattr(llm, "reasoning_effort", None),
                    "metrics": step_metrics,
                }
            )
            draft_patch = extract_git_diff(wt)
            src_changed = has_source_change(draft_patch)
            is_empty = not resp.text.strip()
            diff_blocked = bool(config.require_non_empty_diff and empty_diff_nudges < 2 and not draft_patch.strip())
            if stream_lossless:
                decision_frames.append(
                    {
                        "step": steps,
                        "kind": "finish",
                        "voluntary": True,
                        "empty": is_empty,
                        "retries_used": empty_reply_retries,
                        "retry_policy": config.empty_reply_policy,
                        "diff_blocked": diff_blocked,
                        "source_changed": src_changed,
                        "source_enabled": bool(config.require_source_change),
                        "nudge_used": source_change_nudges >= 1,
                        "review_pending": bool(FINISH_GATE_ENABLED and not finish_gate_used),
                        "turns_left": config.max_steps - steps,
                    }
                )
            if is_empty:
                has_capacity = config.max_steps <= 0 or steps < config.max_steps
                if has_capacity:
                    will_retry = empty_reply_retries < empty_reply_limit
                    trajectory.append(
                        {
                            "step": steps,
                            "finish_attempt": True,
                            "finish_allowed": False if will_retry else True,
                            "finish_reason": norm_reason,
                            "empty_reply_probe": {
                                "step": steps,
                                "retries_used": empty_reply_retries,
                                "finish_reason": norm_reason,
                            },
                            "source_changed": src_changed,
                            "assistant_excerpt": "",
                            "reject_feedback": EMPTY_REPLY_HINT[:300] if will_retry else "",
                        }
                    )
                    if will_retry:
                        empty_reply_retries += 1
                        awaiting_empty_reply_recovery = True
                        messages.append({"role": "user", "content": EMPTY_REPLY_HINT})
                        atif_steps.append({"timestamp": utc_now_iso(), "source": "user", "message": EMPTY_REPLY_HINT})
                        continue
            recovered_empty = False
            if awaiting_empty_reply_recovery and resp.text.strip():
                recovered_empty = True
                awaiting_empty_reply_recovery = False
            allow, fb = pre_finish_check(
                worktree=wt,
                patch_text=draft_patch,
                step=steps,
                max_steps=config.max_steps,
                finish_gate_used=finish_gate_used,
                require_non_empty_diff=config.require_non_empty_diff and empty_diff_nudges < 2,
                require_source_change=config.require_source_change and source_change_nudges < 1,
                repo=repo,
                python_exe=python_exe,
            )
            if resp.text.strip() or (config.max_steps > 0 and steps >= config.max_steps):
                entry_fin: dict[str, Any] = {
                    "step": steps,
                    "finish_attempt": True,
                    "finish_allowed": allow,
                    "finish_reason": norm_reason,
                    "source_changed": src_changed,
                    "assistant_excerpt": resp.text[:400],
                    "reject_feedback": fb[:300],
                }
                if recovered_empty:
                    entry_fin["empty_reply_recovered"] = True
                trajectory.append(entry_fin)
            elif not allow:
                trajectory[-1]["finish_allowed"] = False
                trajectory[-1]["reject_feedback"] = fb[:300]
            if allow:
                if stream_lossless:
                    decision_frames.append({"step": steps, "kind": "end", "reason": "accepted"})
                exit_reason = "completed"
                break
            if "git diff is currently empty" in fb:
                empty_diff_nudges += 1
            elif "No production source file has been modified" in fb:
                source_change_nudges += 1
            else:
                finish_gate_used = True
            messages.append({"role": "user", "content": fb})
            atif_steps.append({"timestamp": utc_now_iso(), "source": "user", "message": fb})
            continue

        # Case 2: Execute all tool calls issued in this assistant turn (supports parallel calls!)
        obs_results: list[dict[str, Any]] = []
        traj_actions: list[dict[str, Any]] = []
        batch = []
        was_edited = edited
        first_edit = False
        passed = False
        for tc in resp.tool_calls:
            canon_name = canonical_tool_name(tc.name)
            if menu_table_validated is not None and canon_name not in eff_allowed_tools:
                cur_menu_obs["blocked_calls"] += 1
                if is_verification_tool_call(tc.name, tc.arguments):
                    cur_menu_obs["blocked_checks"] += 1
                t_res = ToolResult(name=tc.name, output=MENU_UNAVAILABLE_ERROR, is_error=True)
            else:
                t_res = execute_tool(
                    tc.name,
                    tc.arguments,
                    worktree=wt,
                    python_exe=python_exe,
                    cmd_timeout_sec=config.cmd_timeout_sec,
                    max_output_chars=config.max_obs_chars,
                    use_bwrap=config.use_bwrap,
                    allow_images=allow_images,
                    image_slot=len(pending) < MAX_IMAGES,
                    mask_paths=config.mask_paths,
                    confine_to_worktree=config.confine_to_worktree,
                )
            if t_res.image:
                pending.append((tc.id, t_res.image))
            if t_res.name == "edit" and not t_res.is_error:
                first_edit = not was_edited
                edited = True
            elif t_res.name == "bash":
                first_edit = False  # A later command may already have exercised the change.
            passed = edited and t_res.name == "bash" and not t_res.is_error and passing_summary(t_res.output)
            if t_res.is_error or t_res.name == "read" or (t_res.name == "bash" and not passed):
                digest = sha256(t_res.image.data).digest() if t_res.image else None
                batch.append((t_res.name, tc.arguments, t_res.output, t_res.is_error, digest))
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": t_res.output,
                    "is_error": t_res.is_error,
                }
            )
            obs_results.append(
                {
                    "source_call_id": tc.id,
                    "content": t_res.output,
                    "extra": {"is_error": t_res.is_error, "elapsed_sec": t_res.elapsed_sec},
                }
            )
            traj_actions.append(
                {
                    "tool": tc.name,
                    "args_excerpt": str(tc.arguments)[:300],
                    "is_error": t_res.is_error,
                    "returncode": t_res.returncode,
                    "timed_out": t_res.timed_out,
                    "elapsed_sec": t_res.elapsed_sec,
                    "raw_chars": t_res.raw_chars,
                    "obs_excerpt": t_res.output[:400],
                }
            )

        del t_res  # Only the pending list should retain image bytes.
        passed = passed and not finish_hint_sent and not any(action["is_error"] for action in traj_actions)
        finish_hint_sent |= passed
        comparable = len(batch) == len(resp.tool_calls)
        streak = streak + 1 if comparable and batch == previous_batch else 1
        previous_batch = batch if comparable else None
        atif_steps.append(
            {
                "timestamp": utc_now_iso(),
                "source": "agent",
                "message": resp.text,
                "reasoning_content": resp.reasoning_content,
                "reasoning_effort": getattr(llm, "reasoning_effort", None),
                "tool_calls": [
                    {"tool_call_id": tc.id, "function_name": tc.name, "arguments": tc.arguments}
                    for tc in resp.tool_calls
                ],
                "observation": {"results": obs_results},
                "metrics": step_metrics,
            }
        )
        step_record: dict[str, Any] = {"step": steps, "actions": traj_actions}
        if awaiting_empty_reply_recovery:
            if any(not a["is_error"] or a["tool"] == "bash" for a in traj_actions):
                step_record["empty_reply_recovered"] = True
                awaiting_empty_reply_recovery = False
        if not was_edited and edited:
            if first_edit:
                first_edit_step = steps
            else:
                stream_lossless = False
        if first_edit_step is not None and steps > first_edit_step:
            if any(
                a["tool"] == "bash" and any(k in a["args_excerpt"] for k in ("pytest", "runtests", "unittest"))
                for a in traj_actions
            ):
                verification_steps.append(steps)
        if stream_lossless:
            decision_frames.append(
                {
                    "step": steps,
                    "kind": "tools",
                    "edited": bool(edited),
                    "first_edit": bool(first_edit),
                    "repeated": bool(streak == 2),
                    "passed": bool(passed),
                }
            )
        trajectory.append(step_record)

        nudge = step_nudge(
            step=steps,
            max_steps=config.max_steps,
            edited=edited,
            first_edit=first_edit,
            repeated=streak == 2,
            passed=passed,
        )
        if nudge:
            messages.append({"role": "user", "content": nudge})
            atif_steps.append({"timestamp": utc_now_iso(), "source": "user", "message": nudge})

    final_patch = extract_git_diff(wt)
    elapsed = round(time.monotonic() - t0, 3)

    written_atif = ""
    if atif_out:
        report = build_atif_report(
            session_id=session_id,
            agent_name="veriloop-harness",
            agent_version=f"{__version__}-{HARNESS_GEN}",
            model_name=getattr(llm, "model", "unknown"),
            task_prompt=initial_prompt,
            agent_steps=atif_steps,
            total_prompt_tokens=in_tok,
            total_completion_tokens=out_tok + think_tok,
            total_cached_tokens=cached_tok,
            cost_usd=cost_usd,
            extra={
                "exit_reason": exit_reason,
                "compactions": compactions,
                "pruned_count": pruned_count,
                "removed_chars": removed_chars,
                "harness_gen": HARNESS_GEN,
                "wall_clock_sec": elapsed,
            },
        )
        written_atif = str(write_atif_report(atif_out, report))

    decision_stream_out = (
        {
            "frames": decision_frames,
            "first_edit_step": first_edit_step,
            "verification_steps": verification_steps,
        }
        if (stream_lossless and decision_frames)
        else None
    )
    return SolveResult(
        task_id=task_id,
        model=getattr(llm, "model", "unknown"),
        harness_version=__version__,
        harness_gen=HARNESS_GEN,
        patch=final_patch,
        exit_reason=exit_reason,
        final_message=final_message,
        steps=steps,
        input_tokens=in_tok,
        cached_tokens=cached_tok,
        output_tokens=out_tok,
        thinking_tokens=think_tok,
        total_tokens=in_tok + out_tok + think_tok,
        cost_usd=cost_usd,
        wall_clock_sec=elapsed,
        compactions=compactions,
        trajectory=tuple(trajectory),
        atif_path=written_atif,
        decision_stream=decision_stream_out,
        menu_observations=tuple(menu_observations),
    )
