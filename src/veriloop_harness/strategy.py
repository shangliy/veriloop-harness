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
EMPTY_REPLY_HINT = (
    "Your previous reply was empty and included no tool calls. "
    "Continue with the next tool call, or if all requirements are verified, write a brief final summary."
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
        "- In Git, review git diff HEAD and git status --short. Remove your temporary probes. "
        "Compare each requirement with the final result and available checks. "
        "Fix remaining gaps, then report what passed and what you could not verify.\n\n"
        f"{repo_line}{wd_line}"
    )


def build_initial_user_prompt(*, problem_statement: str, repo: str = "") -> str:
    """Format the initial user task prompt."""
    return problem_statement.strip()


def has_source_change(patch_text: str) -> bool:
    """Return True iff unified diff modifies at least one non-test, non-scratch source file."""
    for line in (patch_text or "").splitlines():
        if not line.startswith("+++ b/"):
            continue
        rel = line[6:].strip()
        if not rel or rel == "/dev/null":
            continue
        parts = rel.casefold().split("/")
        name = parts[-1]
        dirs = parts[:-1]
        # Skip test paths
        if (dirs and dirs[0] in {"test", "tests", "testing"}) or any(
            d in {"tests", "test"} for d in dirs
        ):
            continue
        if name.startswith("test_") or name.endswith(("_test.py", "_tests.py")):
            continue
        # Skip top-level untracked/scratch probe scripts (keep real package files with a directory or tracked code)
        if not dirs and name.endswith(".py"):
            continue
        return True
    return False


def pre_finish_check(
    *,
    worktree: Path,
    patch_text: str,
    step: int,
    max_steps: int,
    finish_gate_used: bool,
    require_non_empty_diff: bool = False,
    require_source_change: bool = False,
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
    if require_source_change and not has_source_change(patch_text):
        if max_steps <= 0 or step < max_steps:
            return False, (
                "No production source file has been modified yet (only test or scratch files changed, or diff is empty). "
                "Apply the required fix to the relevant repository source file, verify it, and remove temporary probes before finishing."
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
        return (
            "Which requirements did these checks cover? Inspect or test any gaps, "
            "fix remaining issues, then summarize the results and any blocked checks."
        )
    if max_steps > 2 and step == max_steps - 2:
        return "2 turns remaining. Verify the fix, review the diff and remove your temporary probes."
    if repeated:
        return "Same evidence twice. Check the missing assumption or try a different focused probe."
    if first_edit:
        return "Rerun the focused check now. Repair failures, review the diff and finish once verified."
    if max_steps >= 12 and step == max_steps // 3 and not edited:
        return "Leave time for repair. If localized, apply the smallest supported fix now. Otherwise isolate the failing case."
    return ""
