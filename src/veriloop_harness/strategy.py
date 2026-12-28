"""Evolvable single-model Harness strategy (`Gen-0` v0.2.0 — primary target for persona-org code RSI).

All prompt engineering, tool workflow guidance, finish-gate verification, and per-turn nudges live
here so `porg` can evolve genuine general-purpose software-engineering strategies without breaking
wire protocols (`llm.py`) or Harbor ATIF export (`atif.py`).
"""

from __future__ import annotations

from pathlib import Path
import re

# Evolvable Gen-0 flags & prompts (directly inspectable by Harness Lens `extract.yaml`)
OUTPUT_LIMIT_HINT = (
    "Output limit reached. Nothing from that reply ran. "
    "Send one smaller complete action or a brief final answer if verified."
)
FINISH_GATE_ENABLED: bool = False
FINISH_GATE_PROMPT: str = (
    "Before you finish: reread the task and verify every requirement (names, signatures, files, "
    "edge cases, outputs) against your changes. Run a quick verification command or test if you "
    "haven't already, fix anything missing, then reply with a concise final summary."
)


def build_system_prompt(*, cwd: str = "", repo: str = "", default_timeout_sec: int = 120) -> str:
    """Build the core system prompt for the 4 canonical tools (`bash`, `read`, `edit`, `write`)."""
    wd_line = f"Working directory: {cwd}" if cwd else "Working directory: repository root"
    repo_line = f"Repository: {repo}\n" if repo else ""
    return (
        "You are veriloop-harness, an autonomous software engineering agent working in a terminal.\n"
        "No one will answer questions: work until the task is completely solved and verified, then "
        "reply with a brief summary (with no tool calls) to finish.\n\n"
        "Tools: bash, read, edit, write.\n"
        f"- bash: runs in a fresh shell in the working directory (cd does not persist). Default timeout is {default_timeout_sec}s; pass a larger timeout for slow builds/tests.\n"
        "- Run tests and builds in the foreground so you observe their full result. Only start servers/daemons in the background with `nohup CMD > /tmp/name.log 2>&1 &`.\n"
        "- Batch independent scoped searches for implementation and tests. Use git grep -n, then read around hits with offset and limit.\n"
        "- Reproduce with a focused test or inline assertion. For setup failures check the documented runner and local imports.\n"
        "- Make the smallest supported fix. Use edit with unique exact text, preserving indentation without line labels. Use write for whole files.\n"
        "- Rerun the failing check immediately after editing. Repair failures and run relevant existing tests including edge cases.\n"
        "- Review git diff HEAD and git status --short against the task. Remove your temporary probes. Once checks pass and scope is correct, finish immediately. Report any blocked checks.\n\n"
        f"{repo_line}{wd_line}"
    )


def build_initial_user_prompt(*, problem_statement: str, repo: str = "") -> str:
    """Format the initial user task prompt."""
    return problem_statement.strip()


def pre_finish_check(
    *,
    worktree: Path,
    patch_text: str,
    step: int,
    max_steps: int,
    finish_gate_used: bool,
    require_non_empty_diff: bool = False,
    repo: str = "",
    python_exe: Path | str | None = None,
) -> tuple[bool, str]:
    """Decide whether to accept agent completion or inject a corrective follow-up message.

    Returns `(allow_finish, feedback_message)`.
    """
    if require_non_empty_diff and not (patch_text or "").strip():
        return False, (
            "Your git diff is currently empty — no repository files have been modified yet. "
            "Implement the required fix in the repository and verify it before finishing."
        )
    if FINISH_GATE_ENABLED and not finish_gate_used:
        if max_steps <= 0 or step < max_steps:
            return False, FINISH_GATE_PROMPT
    return True, ""


def passing_summary(output: str) -> bool:
    """Recognize common final test summaries for advice only."""
    text = output.removesuffix("</output>").rstrip()
    return bool(re.search(
        r"(?m)^(?:=+ )?[1-9]\d* passed(?:, \d+ (?:warnings?|skipped))* in [\d.]+s(?: =+)?\Z"
        r"|^Ran [1-9]\d* tests? in [\d.]+s\s+OK\Z", text
    ))


def step_nudge(
    *,
    step: int,
    max_steps: int,
    edited: bool,
    first_edit: bool = False,
    repeated: bool = False,
    passed: bool = False,
) -> str:
    """Give at most one reminder after all sibling results."""
    if max_steps > 0 and step >= max_steps:
        return ""
    if passed:
        return "If these tests cover the task and the diff is clean, finish now with the results. Otherwise address the remaining gap."
    if max_steps > 2 and step == max_steps - 2:
        return "2 turns remaining. Verify the fix, review the diff and remove your temporary probes."
    if repeated:
        return "Same evidence twice. Check the missing assumption or try a different focused probe."
    if first_edit:
        return "Rerun the focused check now. Repair failures, review the diff and finish once verified."
    if max_steps >= 12 and step == max_steps // 3 and not edited:
        return "Leave time for repair. If localized, apply the smallest supported fix now. Otherwise isolate the failing case."
    return ""
