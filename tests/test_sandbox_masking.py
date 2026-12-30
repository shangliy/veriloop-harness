"""Security regression tests proving fail-closed bwrap sandboxing, workspace confinement, and secret masking."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from veriloop_harness.sandbox import run_worktree_bash
from veriloop_harness.tools import execute_tool


def test_bwrap_missing_fails_closed_for_bash_and_run_worktree_bash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    marker = wt / "ran.txt"
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    res_tool = execute_tool(
        "bash",
        {"command": f"echo pwned > {marker}"},
        worktree=wt,
        use_bwrap=True,
    )
    assert res_tool.is_error is True
    assert res_tool.returncode == 126
    assert "bwrap" in res_tool.output.lower()
    assert not marker.exists()

    res_sbx = run_worktree_bash(f"echo pwned > {marker}", worktree=wt, use_bwrap=True)
    assert res_sbx.returncode == 126
    assert res_sbx.sandbox_mode == "bwrap_unavailable"
    assert "bwrap" in res_sbx.stderr.lower()
    assert not marker.exists()

    # Explicit opt-out (`use_bwrap=False`) still runs cleanly
    res_ok = execute_tool("bash", {"command": f"echo ok > {marker}"}, worktree=wt, use_bwrap=False)
    assert res_ok.is_error is False
    assert marker.read_text(encoding="utf-8").strip() == "ok"


def test_read_edit_write_confined_to_workspace_against_abs_dotdot_and_symlinks(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    sentinel = outside_dir / "sentinel.txt"
    sentinel.write_text("OUTSIDE_SECRET_SENTINEL\n", encoding="utf-8")
    outside_new = outside_dir / "should_not_exist.txt"

    # Symlink to outside file, symlink to outside dir, and dangling symlink to outside target
    (wt / "link_file.txt").symlink_to(sentinel)
    (wt / "link_dir").symlink_to(outside_dir)
    (wt / "dangling_out.txt").symlink_to(outside_new)

    escape_paths = [
        str(sentinel),
        "../outside/sentinel.txt",
        "sub/../../outside/sentinel.txt",
        "link_file.txt",
        "link_dir/sentinel.txt",
        "dangling_out.txt",
        "link_dir/new_escape.txt",
    ]

    for target in escape_paths:
        r_res = execute_tool("read", {"path": target}, worktree=wt, use_bwrap=False)
        assert r_res.is_error is True, f"read should reject {target}"
        assert "escapes workspace" in r_res.output.lower()
        assert "OUTSIDE_SECRET_SENTINEL" not in r_res.output

        e_res = execute_tool(
            "edit",
            {"path": target, "oldText": "OUTSIDE_SECRET_SENTINEL", "newText": "TAMPERED"},
            worktree=wt,
            use_bwrap=False,
        )
        assert e_res.is_error is True, f"edit should reject {target}"
        assert "escapes workspace" in e_res.output.lower()

        w_res = execute_tool("write", {"path": target, "content": "TAMPERED\n"}, worktree=wt, use_bwrap=False)
        assert w_res.is_error is True, f"write should reject {target}"
        assert "escapes workspace" in w_res.output.lower()

    # External sentinels must remain 100% untouched
    assert sentinel.read_text(encoding="utf-8") == "OUTSIDE_SECRET_SENTINEL\n"
    assert not outside_new.exists()
    assert not (outside_dir / "new_escape.txt").exists()

    # Legitimate inside-workspace relative, absolute, and internal symlink paths still work
    inner = wt / "src" / "app.py"
    w_ok = execute_tool("write", {"path": "src/app.py", "content": "VAL = 1\n"}, worktree=wt, use_bwrap=False)
    assert w_ok.is_error is False
    r_abs = execute_tool("read", {"path": str(inner)}, worktree=wt, use_bwrap=False)
    assert r_abs.is_error is False and "VAL = 1" in r_abs.output
    (wt / "alias.py").symlink_to(inner)
    e_sym = execute_tool(
        "edit",
        {"path": "alias.py", "oldText": "VAL = 1", "newText": "VAL = 2"},
        worktree=wt,
        use_bwrap=False,
    )
    assert e_sym.is_error is False
    assert inner.read_text(encoding="utf-8") == "VAL = 2\n"


def test_masked_dir_and_file_blocked_in_read_edit_write(tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    # Test BOTH inside-worktree masked paths and outside-worktree masked paths
    secret_dir = wt / ".secrets"
    secret_dir.mkdir()
    key_file = secret_dir / "api.env"
    key_file.write_text("SECRET_TOKEN=top_secret_123\n", encoding="utf-8")
    oracle_file = tmp_path / "oracles.json"
    oracle_file.write_text('{"answer": "hidden"}\n', encoding="utf-8")

    masks = (str(secret_dir), str(oracle_file))

    for tool, args in (
        ("read", {"path": str(key_file)}),
        ("read", {"path": ".secrets/api.env"}),
        ("read", {"path": str(secret_dir)}),
        ("read", {"path": str(oracle_file)}),
        ("edit", {"path": ".secrets/api.env", "oldText": "top", "newText": "x"}),
        ("write", {"path": ".secrets/new.txt", "content": "x"}),
        ("write", {"path": str(oracle_file), "content": "x"}),
    ):
        res = execute_tool(tool, args, worktree=wt, use_bwrap=False, mask_paths=masks)
        assert res.is_error is True
        assert "masked" in res.output.lower()
        assert "top_secret_123" not in res.output
        assert "hidden" not in res.output


def test_masked_dir_and_file_unreadable_in_bwrap_bash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not shutil.which("bwrap"):
        pytest.skip("bwrap unavailable")
    wt = tmp_path / "wt"
    wt.mkdir()
    secret_dir = tmp_path / "secrets"
    secret_dir.mkdir()
    key_file = secret_dir / "api.env"
    key_file.write_text("SECRET_TOKEN=top_secret_123\n", encoding="utf-8")
    oracle_file = tmp_path / "oracles.json"
    oracle_file.write_text('{"answer": "hidden"}\n', encoding="utf-8")

    masks = (str(secret_dir), str(oracle_file))
    res1 = execute_tool(
        "bash",
        {"command": f"cat {key_file} 2>&1; echo ---; cat {oracle_file} 2>&1"},
        worktree=wt,
        use_bwrap=True,
        mask_paths=masks,
    )
    assert "top_secret_123" not in res1.output
    assert "hidden" not in res1.output

    monkeypatch.setenv("VERILOOP_SANDBOX_MASK_PATHS", f"{secret_dir}:{oracle_file}")
    res2 = run_worktree_bash(
        f"cat {key_file} 2>&1; echo ---; cat {oracle_file} 2>&1",
        worktree=wt,
        use_bwrap=True,
    )
    assert "top_secret_123" not in res2.stdout
    assert "hidden" not in res2.stdout
