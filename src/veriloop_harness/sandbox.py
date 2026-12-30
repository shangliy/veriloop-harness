"""Isolated worktree command execution with scrubbed credentials and bounded output."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from typing import Any, Sequence

_SENSITIVE_ENV_SUBSTRINGS = ("KEY", "TOKEN", "SECRET", "PASS", "AUTH", "CREDENTIAL", "COOKIE")


def parse_masked_paths(mask_paths: Sequence[Path | str] | None = None) -> tuple[Path, ...]:
    """Return normalized absolute host paths to mask from agent tools and `bwrap` shells."""
    raw_items: list[str] = []
    if mask_paths:
        raw_items.extend(str(p) for p in mask_paths if str(p).strip())
    env_raw = os.environ.get("VERILOOP_SANDBOX_MASK_PATHS", "")
    if env_raw:
        raw_items.extend(part for part in env_raw.split(os.pathsep) if part.strip())
    seen: set[Path] = set()
    out: list[Path] = []
    for item in raw_items:
        p = Path(os.path.abspath(os.path.expanduser(item.strip())))
        for cand in (p, p.resolve()):
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
    return tuple(out)


def is_path_masked(target: Path | str, mask_paths: Sequence[Path | str] | None = None) -> bool:
    """Return True if `target` (raw or symlink-resolved) lies at or inside any masked host path."""
    masked = parse_masked_paths(mask_paths)
    if not masked:
        return False
    raw_t = Path(os.path.abspath(str(target)))
    res_t = raw_t.resolve()
    for mp in masked:
        if raw_t == mp or raw_t.is_relative_to(mp) or res_t == mp or res_t.is_relative_to(mp):
            return True
    return False


def build_bwrap_argv(
    worktree: Path,
    command: str,
    *,
    mask_paths: Sequence[Path | str] | None = None,
) -> list[str]:
    """Build the single-source-of-truth `bwrap --unshare-net` argv masking sensitive host paths."""
    wt = Path(worktree).resolve()
    argv: list[str] = [
        "bwrap",
        "--unshare-net",
        "--die-with-parent",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--tmpfs", "/tmp",
    ]
    for mp in parse_masked_paths(mask_paths):
        # Never mask an ancestor of the worktree itself or root '/'
        if mp == Path("/") or wt == mp or wt.is_relative_to(mp):
            continue
        if not mp.exists():
            continue
        if mp.is_dir():
            argv.extend(["--tmpfs", str(mp)])
        else:
            argv.extend(["--ro-bind", "/dev/null", str(mp)])
    argv.extend(["--bind", str(wt), str(wt), "--chdir", str(wt), "/bin/bash", "-c", command])
    return argv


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
    mask_paths: Sequence[Path | str] | None = None,
) -> CommandResult:
    """Execute one stateless bash command inside `worktree` (optionally network-isolated with `bwrap`)."""
    wt = Path(worktree).resolve()
    env = scrubbed_env(python_exe=python_exe, worktree=wt)

    cmd_argv: list[str]
    sandbox_mode = "local_scrubbed"
    if use_bwrap:
        if not shutil.which("bwrap"):
            return CommandResult(
                command=command,
                returncode=126,
                stdout="",
                stderr=(
                    "bwrap sandbox requested (use_bwrap=True) but 'bwrap' binary was not found; "
                    "refusing unsandboxed execution (pass use_bwrap=False explicitly to run unsandboxed)."
                ),
                timed_out=False,
                elapsed_sec=0.0,
                sandbox_mode="bwrap_unavailable",
            )
        cmd_argv = build_bwrap_argv(wt, command, mask_paths=mask_paths)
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
