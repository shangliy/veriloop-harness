"""Isolated worktree command execution with scrubbed credentials and bounded output."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from typing import Any

_SENSITIVE_ENV_SUBSTRINGS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CREDENTIAL", "COOKIE")


@dataclass(frozen=True)
class CommandResult:
    command: str
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_sec: float
    sandbox_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def scrubbed_env(*, python_exe: Path | str | None = None, worktree: Path | None = None) -> dict[str, str]:
    """Build a minimal environment guaranteed to contain ZERO API keys or host credentials."""
    path_parts: list[str] = []
    venv_root: str | None = None
    if python_exe:
        # IMPORTANT: Do NOT call .resolve() on python_exe — venv bin/python is a symlink to /usr/bin/python3.x!
        py_bin_path = Path(os.path.abspath(str(python_exe))).parent
        path_parts.append(str(py_bin_path))
        if (py_bin_path.parent / "pyvenv.cfg").is_file():
            venv_root = str(py_bin_path.parent)
    path_parts.extend(["/usr/local/bin", "/usr/bin", "/bin"])
    env: dict[str, str] = {
        "PATH": ":".join(path_parts),
        "HOME": "/tmp",
        "TMPDIR": "/tmp",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    if venv_root:
        env["VIRTUAL_ENV"] = venv_root
    if worktree is not None:
        wt_p = Path(worktree).resolve()
        if (wt_p / "src").is_dir() and (wt_p / "src" / "_pytest").is_dir():
            env["PYTHONPATH"] = str(wt_p / "src")
        else:
            env["PYTHONPATH"] = str(wt_p)
    # Belt-and-suspenders: confirm zero sensitive keys present
    for k in list(env):
        if any(s in k.upper() for s in _SENSITIVE_ENV_SUBSTRINGS):
            env.pop(k, None)
    return env


def run_worktree_bash(
    command: str,
    *,
    worktree: Path,
    python_exe: Path | str | None = None,
    timeout_sec: int = 60,
    max_output_chars: int = 12000,
    use_bwrap: bool = True,
) -> CommandResult:
    """Execute one stateless bash command inside `worktree` (optionally network-isolated with `bwrap`)."""
    wt = Path(worktree).resolve()
    env = scrubbed_env(python_exe=python_exe, worktree=wt)

    cmd_argv: list[str]
    sandbox_mode = "local_scrubbed"
    if use_bwrap and shutil.which("bwrap"):
        cmd_argv = [
            "bwrap",
            "--unshare-net",
            "--die-with-parent",
            "--ro-bind", "/", "/",
            "--dev", "/dev",
            "--proc", "/proc",
            "--tmpfs", "/tmp",
            "--bind", str(wt), str(wt),
            "--chdir", str(wt),
            "/bin/bash", "-c", command,
        ]
        sandbox_mode = "bwrap_net_isolated"
    else:
        cmd_argv = ["/bin/bash", "-c", command]

    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd_argv,
        cwd=str(wt),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
    )
    timed_out = False
    try:
        out_s, err_s = proc.communicate(timeout=timeout_sec)
        rc = int(proc.returncode if proc.returncode is not None else -1)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out_s, err_s = proc.communicate()
        rc = 124
    elapsed = round(time.monotonic() - t0, 3)

    # Bound output safely
    half = max(500, max_output_chars // 2)
    if len(out_s) > max_output_chars:
        out_s = out_s[:half] + f"\n... [truncated {len(out_s) - max_output_chars} chars] ...\n" + out_s[-half:]
    if len(err_s) > max_output_chars:
        err_s = err_s[:half] + f"\n... [truncated {len(err_s) - max_output_chars} chars] ...\n" + err_s[-half:]

    return CommandResult(
        command=command,
        returncode=rc,
        stdout=out_s,
        stderr=err_s,
        timed_out=timed_out,
        elapsed_sec=elapsed,
        sandbox_mode=sandbox_mode,
    )
