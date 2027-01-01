"""Canonical 4-tool runtime (`bash`, `read`, `edit`, `write`) with argument aliasing and output shaping.

Design principles (pure stdlib, leaderboard-hardened):
  - `bash`: file-backed stdout/stderr so background daemons (`nohup ... &`) neither block nor die on
    SIGPIPE and survive tool exit; carriage-return progress-bar collapse; 1/3-head + 2/3-tail
    line-boundary truncation with full output saved on disk and a `sed -n` hint; fallback git identity.
  - `read`: line-numbered ranged file reading (up to 2000 lines / 50 KB per call), never folding code.
  - `edit`: atomic exact-text replacement (single or multi-edit), returning updated lines with line
    numbers and 1-line context; on mismatch, reports every unmatched edit with closest file lines and
    leaves the file unchanged.
  - `write`: creates parent directories, writes full text, confirms byte & line counts.
  - Universal argument aliasing across all 4 tools (`file_path`/`filePath`/`filename` -> `path`,
    `cmd` -> `command`, `old_string`/`old_text` -> `oldText`, `new_string`/`new_text` -> `newText`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import difflib
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any, Mapping, Sequence
import uuid

from .images import Image, read_image
from .sandbox import build_bwrap_argv, is_path_masked, scrubbed_env

DEFAULT_BASH_TIMEOUT_SEC = 120
MAX_BASH_TIMEOUT_SEC = 3600
MAX_OUTPUT_CHARS = 12_000
READ_DEFAULT_LINES = 250
READ_MAX_LINES = 2000
READ_MAX_BYTES = 50 * 1024
EDIT_SNIPPET_CHARS = 900
OUTPUT_DIR = Path(os.environ.get("VERILOOP_OUTPUT_DIR", "/tmp/veriloop-output"))

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".ico"}

TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a bash command in the repository working directory (each call runs in a fresh shell). "
                "Output over 12000 chars keeps 1/3 head and 2/3 tail with the full output saved to a file. "
                "Run tests/builds in the foreground (pass larger timeout if needed). Only start long-lived "
                "daemons/servers in the background with `nohup CMD > /tmp/name.log 2>&1 &`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout": {
                        "type": "integer",
                        "description": "Optional timeout in seconds (default 120, max 3600).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": (
                "Read a text file with 1-based line numbers (up to 2000 lines or 50 KB per call). "
                "Use offset to continue a 250-line page or inspect a search hit."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path relative to workspace or absolute."},
                    "offset": {"type": "integer", "description": "1-based start line (default 1)."},
                    "limit": {"type": "integer", "description": "Lines to return (default 250, clamped to 1-2000)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": (
                "Apply exact-text replacement(s) to a single file (atomic: all edits succeed or file is unchanged). "
                "Pass either (oldText, newText) for one replacement or edits=[{oldText, newText}, ...] for multiple."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to modify."},
                    "oldText": {"type": "string", "description": "Exact existing text to replace."},
                    "newText": {"type": "string", "description": "Replacement text."},
                    "edits": {
                        "type": "array",
                        "description": "Optional list of {oldText, newText} replacements applied atomically.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {"type": "string"},
                                "newText": {"type": "string"},
                            },
                            "required": ["oldText", "newText"],
                        },
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file with full text content (creates parent directories).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write."},
                    "content": {"type": "string", "description": "Complete file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
)

_PATH_ALIASES = ("file_path", "filePath", "filename", "file", "absolute_path", "target_file")
_CMD_ALIASES = ("cmd", "shell_command", "script")
_OLD_ALIASES = ("old_string", "old_text", "search", "target", "find")
_NEW_ALIASES = ("new_string", "new_text", "replace", "replacement")
_CONTENT_ALIASES = ("text", "file_text", "contents", "body")
TOOL_INVENTORY: tuple[str, ...] = ("bash", "read", "edit", "write")
MENU_UNAVAILABLE_ERROR = "Tool unavailable for this request"


def canonical_tool_name(name: str) -> str:
    key = (name or "").strip().lower()
    if key in ("bash", "shell", "run_command", "exec"):
        return "bash"
    if key in ("read", "read_file", "view_file"):
        return "read"
    if key in ("edit", "edit_file", "str_replace"):
        return "edit"
    if key in ("write", "write_file", "create_file"):
        return "write"
    return key


def is_verification_tool_call(name: str, args: Mapping[str, Any]) -> bool:
    """Pinned call-aware classifier for denied verification commands (e.g. pytest/runtests/unittest)."""
    if canonical_tool_name(name) != "bash":
        return False
    cmd = _normalize_aliases(args, "command", _CMD_ALIASES)
    if not isinstance(cmd, str):
        return False
    return bool(
        re.search(
            r"(?:^|[\s;&|()])(?:(?:[\w./-]*python[0-9.]*\s+-m\s+)?(?:pytest|unittest)\b|(?:[\w./-]*python[0-9.]*\s+)?[\w./-]*runtests\.py\b)",
            cmd,
            flags=re.IGNORECASE,
        )
    )


def canonical_tool_schemas_bytes(tools: Sequence[Mapping[str, Any]] = TOOL_SCHEMAS) -> bytes:
    import json
    return json.dumps(list(tools), sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def canonical_tool_schemas_sha256(tools: Sequence[Mapping[str, Any]] = TOOL_SCHEMAS) -> str:
    import hashlib
    return hashlib.sha256(canonical_tool_schemas_bytes(tools)).hexdigest()


@dataclass(frozen=True)
class ToolResult:
    name: str
    output: str
    is_error: bool = False
    elapsed_sec: float = 0.0
    returncode: int | None = None
    timed_out: bool = False
    raw_chars: int = 0
    image: Image | None = field(default=None, repr=False, compare=False)


def collapse_carriage_returns(text: str) -> str:
    """Keep terminal-visible text after the final carriage return on each line (collapses progress bars)."""
    if "\r" not in text:
        return text
    lines = text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    for ln in lines:
        if "\r" in ln:
            parts = [p for p in ln.split("\r") if p != ""]
            out.append(parts[-1] if parts else "")
        else:
            out.append(ln)
    return "\n".join(out)


def shape_output(text: str, *, limit: int = MAX_OUTPUT_CHARS, full_path: Path | None = None) -> str:
    """Keep 1/3 head + 2/3 tail cut cleanly on line boundaries, citing saved full output path when truncated."""
    cleaned = collapse_carriage_returns(text)
    if len(cleaned) <= limit:
        return cleaned
    head_budget = max(256, limit // 3)
    tail_budget = max(512, limit - head_budget)

    head = cleaned[:head_budget]
    last_nl = head.rfind("\n")
    if last_nl > head_budget // 2:
        head = head[:last_nl]

    tail = cleaned[-tail_budget:]
    first_nl = tail.find("\n")
    if 0 <= first_nl < tail_budget // 2:
        tail = tail[first_nl + 1 :]

    omitted = len(cleaned) - len(head) - len(tail)
    hint = f" Full output saved to {full_path} (inspect with `sed -n 'START,ENDp' {full_path}`)." if full_path else ""
    return f"{head}\n\n... [truncated {omitted} chars.{hint}] ...\n\n{tail}"


def _resolve_workspace_path(worktree: Path, raw_path: str) -> Path:
    expanded = os.path.expanduser(raw_path.strip())
    p = Path(expanded)
    if not p.is_absolute():
        p = Path(worktree).resolve() / p
    return p.resolve()


def _is_within_worktree(worktree: Path, resolved: Path) -> bool:
    wt = Path(worktree).resolve()
    return resolved == wt or resolved.is_relative_to(wt)


def _normalize_aliases(raw: Mapping[str, Any], canonical: str, aliases: tuple[str, ...]) -> Any:
    if canonical in raw and raw[canonical] is not None:
        return raw[canonical]
    for a in aliases:
        if a in raw and raw[a] is not None:
            return raw[a]
    return None


def _closest_lines(content: str, needle: str, max_hits: int = 3) -> str:
    lines = content.splitlines()
    first_needle = next((ln.strip() for ln in needle.splitlines() if ln.strip()), needle.strip())
    if not first_needle or not lines:
        return ""
    scored: list[tuple[float, int, str]] = []
    for idx, ln in enumerate(lines, 1):
        ratio = difflib.SequenceMatcher(None, first_needle, ln.strip()).ratio()
        if ratio >= 0.45:
            scored.append((ratio, idx, ln))
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = scored[:max_hits]
    if not top:
        return ""
    return "Closest lines:\n" + "\n".join(f"  {idx}: {ln}" for _, idx, ln in top)


def _format_edit_snippet(new_content: str, start_idx: int, end_idx: int) -> str:
    lines = new_content.splitlines()
    lo = max(0, start_idx - 1)
    hi = min(len(lines), end_idx + 2)
    chunk = "\n".join(f"{i + 1}: {lines[i]}" for i in range(lo, hi))
    if len(chunk) > EDIT_SNIPPET_CHARS:
        chunk = chunk[:EDIT_SNIPPET_CHARS] + "\n... [snippet truncated]"
    return chunk


def _line_number(value: Any, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int:
        raise ValueError
    return max(1, value)


def tool_read(
    worktree: Path,
    args: Mapping[str, Any],
    *,
    allow_images: bool = False,
    image_slot: bool = True,
    mask_paths: Sequence[Path | str] | None = None,
    confine_to_worktree: bool = True,
) -> ToolResult:
    t0 = time.monotonic()
    raw_path = _normalize_aliases(args, "path", _PATH_ALIASES)
    if not raw_path or not isinstance(raw_path, str):
        return ToolResult("read", 'read: missing required argument "path". Takes: path (string, required), offset (int, optional), limit (int, optional).', is_error=True)
    if "\x00" in raw_path:
        return ToolResult("read", "read: invalid path (null byte).", is_error=True)
    path = Path(raw_path.strip())
    p_check = _resolve_workspace_path(worktree, raw_path)
    if is_path_masked(p_check, mask_paths=mask_paths):
        return ToolResult("read", f"read: permission denied (masked path): {raw_path}", is_error=True)
    if confine_to_worktree and not _is_within_worktree(worktree, p_check):
        return ToolResult("read", f"read: permission denied (path escapes workspace): {raw_path}", is_error=True)
    if allow_images and path.suffix.lower() in _IMAGE_EXTS:
        if not image_slot:
            return ToolResult("read", "Image batch full. Read this image next turn.", is_error=True)
        try:
            image = read_image(worktree.resolve(), path)
        except (ValueError, OSError) as exc:
            reason = exc.strerror if isinstance(exc, OSError) else str(exc)
            return ToolResult("read", f"Image omitted ({reason}). Use a small non-interlaced PNG or baseline JPEG inside the workspace.", is_error=True)
        label = f"{image.mime} {image.width}x{image.height}, {len(image.data)} bytes, queued for next response only"
        return ToolResult("read", f"Image file {raw_path} ({label}).", image=image,
                          elapsed_sec=round(time.monotonic() - t0, 3))
    p = _resolve_workspace_path(worktree, raw_path)
    if not p.exists():
        return ToolResult("read", f"read: file not found: {raw_path}", is_error=True)
    if p.is_dir():
        entries = sorted(e.name + ("/" if e.is_dir() else "") for e in p.iterdir())[:200]
        return ToolResult("read", f"Directory {raw_path} ({len(entries)} entries shown):\n" + "\n".join(entries), elapsed_sec=round(time.monotonic() - t0, 3))
    if p.suffix.lower() in _IMAGE_EXTS:
        if not allow_images:
            return ToolResult("read", f"Image file {raw_path} ({p.stat().st_size} bytes): current model route is text-only; image content omitted.", elapsed_sec=round(time.monotonic() - t0, 3))
        return ToolResult("read", "Image omitted. Use the direct workspace image path.", is_error=True)

    try:
        offset = _line_number(args.get("offset"), 1)
        limit = min(READ_MAX_LINES, _line_number(args.get("limit"), READ_DEFAULT_LINES))
    except ValueError:
        return ToolResult("read", "read: offset and limit must be integers.", is_error=True)
    try:
        raw_bytes = p.read_bytes()
    except OSError as exc:
        return ToolResult("read", f"read: cannot read {raw_path}: {exc}", is_error=True)
    if b"\x00" in raw_bytes[:4096]:
        return ToolResult("read", f"Binary file {raw_path} ({len(raw_bytes)} bytes).", elapsed_sec=round(time.monotonic() - t0, 3))

    all_lines = raw_bytes.decode("utf-8", errors="replace").splitlines()
    total = len(all_lines)
    start = offset - 1
    if not total:
        return ToolResult("read", f"[{raw_path} | 0 lines]")
    if start >= total:
        return ToolResult("read", f"read: offset {offset} exceeds file length ({total} lines) in {raw_path}.", is_error=True)

    selected: list[str] = []
    byte_count = 0
    end_line = start
    for idx in range(start, min(total, start + limit)):
        rendered = f"{idx + 1}: {all_lines[idx]}"
        b_len = len(rendered.encode("utf-8")) + 1
        if selected and byte_count + b_len > READ_MAX_BYTES:
            break
        selected.append(rendered)
        byte_count += b_len
        end_line = idx + 1

    header = f"[{raw_path} | lines {offset}-{end_line} of {total}]"
    footer = f"\n[... {total - end_line} more lines; call read(path={raw_path!r}, offset={end_line + 1}) to continue]" if end_line < total else ""
    return ToolResult("read", header + "\n" + "\n".join(selected) + footer, elapsed_sec=round(time.monotonic() - t0, 3))


def tool_edit(
    worktree: Path,
    args: Mapping[str, Any],
    *,
    mask_paths: Sequence[Path | str] | None = None,
    confine_to_worktree: bool = True,
) -> ToolResult:
    t0 = time.monotonic()
    raw_path = _normalize_aliases(args, "path", _PATH_ALIASES)
    if not raw_path or not isinstance(raw_path, str):
        return ToolResult("edit", 'edit: missing required argument "path". Takes: path (string, required), oldText/newText or edits=[{oldText, newText}].', is_error=True)
    if "\x00" in raw_path:
        return ToolResult("edit", "edit: invalid path (null byte).", is_error=True)
    p = _resolve_workspace_path(worktree, raw_path)
    if is_path_masked(p, mask_paths=mask_paths):
        return ToolResult("edit", f"edit: permission denied (masked path): {raw_path}", is_error=True)
    if confine_to_worktree and not _is_within_worktree(worktree, p):
        return ToolResult("edit", f"edit: permission denied (path escapes workspace): {raw_path}", is_error=True)
    if not p.is_file():
        return ToolResult("edit", f"edit: file not found: {raw_path}", is_error=True)

    edits_list: list[tuple[str, str]] = []
    if isinstance(args.get("edits"), list) and args["edits"]:
        for idx, item in enumerate(args["edits"]):
            if not isinstance(item, Mapping):
                return ToolResult("edit", f"edit: edits[{idx}] must be an object with oldText and newText.", is_error=True)
            o = _normalize_aliases(item, "oldText", _OLD_ALIASES)
            n = _normalize_aliases(item, "newText", _NEW_ALIASES)
            if o is None or n is None:
                return ToolResult("edit", f"edit: edits[{idx}] missing oldText or newText.", is_error=True)
            edits_list.append((str(o), str(n)))
    else:
        o = _normalize_aliases(args, "oldText", _OLD_ALIASES)
        n = _normalize_aliases(args, "newText", _NEW_ALIASES)
        if o is None or n is None:
            return ToolResult("edit", 'edit: missing oldText/newText (or edits list). Takes: path, oldText, newText, or edits=[{oldText, newText}].', is_error=True)
        edits_list.append((str(o), str(n)))

    original = p.read_text(encoding="utf-8", errors="replace")
    # Atomic pre-validation on all edits before modifying the file
    failures: list[str] = []
    working = original
    changed_ranges: list[tuple[int, int]] = []
    for idx, (old_s, new_s) in enumerate(edits_list):
        if not old_s:
            failures.append(f"Edit #{idx + 1}: oldText cannot be empty.")
            continue
        cnt = working.count(old_s)
        if cnt == 0:
            near = _closest_lines(working, old_s)
            failures.append(f"Edit #{idx + 1}: oldText not found.\n{near}".strip())
        elif cnt > 1:
            failures.append(f"Edit #{idx + 1}: oldText matched {cnt} times; include more surrounding context to make it unique.")
        else:
            pos = working.index(old_s)
            start_ln = working[:pos].count("\n")
            working = working[:pos] + new_s + working[pos + len(old_s) :]
            end_ln = start_ln + max(1, new_s.count("\n") + 1)
            changed_ranges.append((start_ln, end_ln))

    if failures:
        return ToolResult(
            "edit",
            f"edit failed on {raw_path} (file unchanged):\n" + "\n\n".join(failures),
            is_error=True,
            elapsed_sec=round(time.monotonic() - t0, 3),
        )

    p.write_text(working, encoding="utf-8")
    snippets = [_format_edit_snippet(working, s, e) for s, e in changed_ranges[:3]]
    return ToolResult(
        "edit",
        f"Edited {raw_path} ({len(edits_list)} replacement(s) applied):\n" + "\n---\n".join(snippets),
        elapsed_sec=round(time.monotonic() - t0, 3),
    )


def tool_write(
    worktree: Path,
    args: Mapping[str, Any],
    *,
    mask_paths: Sequence[Path | str] | None = None,
    confine_to_worktree: bool = True,
) -> ToolResult:
    t0 = time.monotonic()
    raw_path = _normalize_aliases(args, "path", _PATH_ALIASES)
    content = _normalize_aliases(args, "content", _CONTENT_ALIASES)
    if not raw_path or not isinstance(raw_path, str):
        return ToolResult("write", 'write: missing required argument "path". Takes: path (string, required), content (string, required).', is_error=True)
    if "\x00" in raw_path:
        return ToolResult("write", "write: invalid path (null byte).", is_error=True)
    if content is None:
        return ToolResult("write", 'write: missing required argument "content". Takes: path (string, required), content (string, required).', is_error=True)
    p = _resolve_workspace_path(worktree, raw_path)
    if is_path_masked(p, mask_paths=mask_paths):
        return ToolResult("write", f"write: permission denied (masked path): {raw_path}", is_error=True)
    if confine_to_worktree and not _is_within_worktree(worktree, p):
        return ToolResult("write", f"write: permission denied (path escapes workspace): {raw_path}", is_error=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = str(content)
    p.write_text(text, encoding="utf-8")
    n_lines = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
    return ToolResult(
        "write",
        f"Wrote {raw_path} ({len(text.encode('utf-8'))} bytes, {n_lines} lines).",
        elapsed_sec=round(time.monotonic() - t0, 3),
    )


def tool_bash(
    worktree: Path,
    args: Mapping[str, Any],
    *,
    python_exe: Path | str | None = None,
    default_timeout_sec: int = DEFAULT_BASH_TIMEOUT_SEC,
    max_output_chars: int = MAX_OUTPUT_CHARS,
    use_bwrap: bool = True,
    mask_paths: Sequence[Path | str] | None = None,
) -> ToolResult:
    command = _normalize_aliases(args, "command", _CMD_ALIASES)
    if not command or not isinstance(command, str):
        return ToolResult("bash", 'bash: missing required argument "command". Takes: command (string, required), timeout (int, optional).', is_error=True)

    req_timeout = args.get("timeout")
    try:
        eff_timeout = max(5, min(MAX_BASH_TIMEOUT_SEC, int(req_timeout))) if req_timeout is not None else int(default_timeout_sec)
    except (TypeError, ValueError):
        eff_timeout = int(default_timeout_sec)

    wt = Path(worktree).resolve()
    env = scrubbed_env(python_exe=python_exe, worktree=wt)
    # Fallback git identity so `git commit` never fails in bare containers
    env.setdefault("GIT_AUTHOR_NAME", "VeriLoop Agent")
    env.setdefault("GIT_AUTHOR_EMAIL", "agent@veriloop.local")
    env.setdefault("GIT_COMMITTER_NAME", "VeriLoop Agent")
    env.setdefault("GIT_COMMITTER_EMAIL", "agent@veriloop.local")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUT_DIR / f"cmd_{uuid.uuid4().hex[:12]}.log"

    if use_bwrap:
        if not shutil.which("bwrap"):
            return ToolResult(
                "bash",
                "bash: bwrap sandbox requested (use_bwrap=True) but 'bwrap' binary was not found; "
                "refusing unsandboxed execution (pass use_bwrap=False explicitly to disable).",
                is_error=True,
                returncode=126,
            )
        cmd_argv = build_bwrap_argv(wt, command, mask_paths=mask_paths)
    else:
        cmd_argv = ["/bin/bash", "-c", command]

    t0 = time.monotonic()
    timed_out = False
    rc = -1
    # File-backed stdout+stderr prevents background jobs (`nohup ... &`) from blocking communicate() or dying on SIGPIPE!
    with out_file.open("w+b") as fh:
        proc = subprocess.Popen(
            cmd_argv,
            cwd=str(wt),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            rc = int(proc.wait(timeout=eff_timeout))
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                time.sleep(0.5)
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            rc = 124

    elapsed = round(time.monotonic() - t0, 3)
    # Bounded read of output file (256 KB head + 512 KB tail) so multi-GB logs never OOM the agent
    size = out_file.stat().st_size if out_file.is_file() else 0
    if size <= 768 * 1024:
        raw_text = out_file.read_bytes().decode("utf-8", errors="replace")
    else:
        with out_file.open("rb") as fh:
            head_b = fh.read(256 * 1024)
            fh.seek(max(0, size - 512 * 1024))
            tail_b = fh.read(512 * 1024)
        raw_text = (
            head_b.decode("utf-8", errors="replace")
            + f"\n... [{size - 768 * 1024} bytes omitted from disk log {out_file}] ...\n"
            + tail_b.decode("utf-8", errors="replace")
        )

    raw_chars = len(collapse_carriage_returns(raw_text))
    keep_file = size > max_output_chars
    shaped = shape_output(raw_text, limit=max_output_chars, full_path=out_file if keep_file else None)
    if not keep_file:
        out_file.unlink(missing_ok=True)

    status_note = f" (TIMED OUT after {eff_timeout}s)" if timed_out else ""
    body = f"<returncode>{rc}{status_note}</returncode>\n<output>\n{shaped}\n</output>"
    return ToolResult(
        name="bash",
        output=body,
        is_error=(rc != 0 or timed_out),
        elapsed_sec=elapsed,
        returncode=rc,
        timed_out=timed_out,
        raw_chars=raw_chars,
    )


def execute_tool(
    name: str,
    args: Mapping[str, Any],
    *,
    worktree: Path,
    python_exe: Path | str | None = None,
    cmd_timeout_sec: int = DEFAULT_BASH_TIMEOUT_SEC,
    max_output_chars: int = MAX_OUTPUT_CHARS,
    use_bwrap: bool = True,
    allow_images: bool = False,
    image_slot: bool = True,
    mask_paths: Sequence[Path | str] | None = None,
    confine_to_worktree: bool = True,
) -> ToolResult:
    if "_parse_error" in args:
        return ToolResult(name, f"{name}: {args['_parse_error']}", is_error=True)
    key = name.strip().lower()
    if key in ("bash", "shell", "run_command", "exec"):
        return tool_bash(
            worktree,
            args,
            python_exe=python_exe,
            default_timeout_sec=cmd_timeout_sec,
            max_output_chars=max_output_chars,
            use_bwrap=use_bwrap,
            mask_paths=mask_paths,
        )
    if key in ("read", "read_file", "view_file"):
        return tool_read(
            worktree,
            args,
            allow_images=allow_images,
            image_slot=image_slot,
            mask_paths=mask_paths,
            confine_to_worktree=confine_to_worktree,
        )
    if key in ("edit", "edit_file", "str_replace"):
        return tool_edit(worktree, args, mask_paths=mask_paths, confine_to_worktree=confine_to_worktree)
    if key in ("write", "write_file", "create_file"):
        return tool_write(worktree, args, mask_paths=mask_paths, confine_to_worktree=confine_to_worktree)
    return ToolResult(name, f"Unknown tool {name!r}. Available tools: bash, read, edit, write.", is_error=True)
