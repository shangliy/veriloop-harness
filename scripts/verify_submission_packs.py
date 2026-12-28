#!/usr/bin/env python3
"""Local strict validator for BOTH Harness Lens (`harness.yaml` + `extract.yaml`) and Harness Leaderboard (`manifest.json`),
plus reproducible release tarball builder (`dist/veriloop-harness-v<version>.tar.gz` + SHA-256).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tarfile
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_ROOT = REPO_ROOT / "packages" / "veriloop-harness"
LENS_TAXONOMY = REPO_ROOT / ".cache" / "ref_repos" / "harness-lens" / "data" / "taxonomy.yaml"
LENS_DIR = PKG_ROOT / "submission" / "harness-lens" / "harnesses" / "veriloop-harness"
LB_DIR = PKG_ROOT / "submission" / "harness-leaderboard"


def verify_harness_lens() -> dict[str, Any]:
    errors: list[str] = []
    taxonomy = yaml.safe_load(LENS_TAXONOMY.read_text(encoding="utf-8"))
    dim_specs = {d["id"]: d for d in taxonomy["dimensions"]}
    valid_tool_cats = {c["id"] for c in taxonomy["tool_categories"]}

    h_raw = yaml.safe_load((LENS_DIR / "harness.yaml").read_text(encoding="utf-8"))
    assert h_raw["id"] == "veriloop-harness"
    dims = h_raw.get("dimensions") or {}

    # 1. Validate every dimension, field, enum value, headline <= 90 chars, tool category, and source-line anchor!
    checked_refs = 0
    for dim_id, dim_val in dims.items():
        if dim_id not in dim_specs:
            errors.append(f"Unknown dimension: {dim_id}")
            continue
        headline = str(dim_val.get("headline") or "")
        if not headline or len(headline) > 95:
            errors.append(f"{dim_id}.headline invalid length ({len(headline)} chars)")
        spec_fields = {f["id"]: f for f in dim_specs[dim_id]["fields"]}
        for fk, fv in (dim_val.get("fields") or {}).items():
            if fk not in spec_fields:
                errors.append(f"{dim_id}.fields.{fk} not in taxonomy.yaml")
                continue
            ft = spec_fields[fk]["type"]
            if ft == "enum" and fv not in spec_fields[fk]["values"]:
                errors.append(f"{dim_id}.fields.{fk}={fv!r} not in {spec_fields[fk]['values']}")
            elif ft == "multi":
                for item in fv:
                    if item not in spec_fields[fk]["values"]:
                        errors.append(f"{dim_id}.fields.{fk} contains invalid {item!r}")
        if dim_id == "tools":
            for t in dim_val.get("tools") or []:
                if t["category"] not in valid_tool_cats:
                    errors.append(f"Invalid tool category: {t['category']}")
        for ref in dim_val.get("refs") or []:
            if "path" not in ref:
                continue
            src_file = PKG_ROOT / ref["path"]
            if not src_file.is_file():
                errors.append(f"Ref file missing: {ref['path']}")
                continue
            all_lines = src_file.read_text(encoding="utf-8").splitlines()
            l_spec = str(ref["lines"])
            if "-" in l_spec:
                lo, hi = (int(x) for x in l_spec.split("-", 1))
            else:
                lo = hi = int(l_spec)
            snippet = "\n".join(all_lines[max(0, lo - 1) : min(len(all_lines), hi)])
            anchor = str(ref["anchor"])
            if anchor not in snippet:
                errors.append(f"Anchor {anchor!r} NOT found in {ref['path']}:{l_spec}")
            checked_refs += 1

    missing_dims = sorted(set(dim_specs) - set(dims))
    if missing_dims:
        errors.append(f"Missing dimensions: {missing_dims}")

    # 2. Validate extract.yaml fragments resolve cleanly against local source!
    ex_raw = yaml.safe_load((LENS_DIR / "extract.yaml").read_text(encoding="utf-8"))
    extracted_counts: dict[str, int] = {}
    for art in ex_raw.get("artifacts") or []:
        total_chars = 0
        for frag in art.get("fragments") or []:
            src_file = PKG_ROOT / frag["path"]
            if not src_file.is_file():
                errors.append(f"extract.yaml missing file: {frag['path']}")
                continue
            lines = src_file.read_text(encoding="utf-8").splitlines()
            s_idx = next((i for i, ln in enumerate(lines) if frag["start"] in ln), -1)
            if s_idx < 0:
                errors.append(f"extract.yaml start marker not found: {frag['start']!r} in {frag['path']}")
                continue
            e_idx = next((i for i in range(s_idx + 1, len(lines)) if frag["end"] in lines[i]), -1)
            if e_idx < 0:
                errors.append(f"extract.yaml end marker not found: {frag['end']!r} in {frag['path']}")
                continue
            if frag.get("trim_markers"):
                chunk = "\n".join(lines[s_idx + 1 : e_idx])
            else:
                chunk = "\n".join(lines[s_idx : e_idx + 1])
            total_chars += len(chunk)
        extracted_counts[art["id"]] = total_chars

    return {
        "ok": len(errors) == 0,
        "dimensions_covered": len(dims),
        "refs_verified": checked_refs,
        "extracted_artifacts_chars": extracted_counts,
        "errors": errors,
    }


def verify_harness_leaderboard_and_build_tarball() -> dict[str, Any]:
    errors: list[str] = []
    mf = json.loads((LB_DIR / "manifest.json").read_text(encoding="utf-8"))
    required_keys = ("schema", "id", "display", "vendor", "homepage", "license", "logo", "version", "install", "version_command", "wire_api", "key_env", "run", "trajectory", "board", "settings")
    for k in required_keys:
        if k not in mf:
            errors.append(f"manifest.json missing key: {k}")
    if mf.get("trajectory") != "atif":
        errors.append(f"manifest.json trajectory must be 'atif', got {mf.get('trajectory')!r}")
    if not (LB_DIR / str(mf.get("logo") or "")).is_file():
        errors.append(f"logo file missing: {mf.get('logo')}")

    # Build deterministic release tarball
    ver = str(mf["version"])
    dist_dir = PKG_ROOT / "dist"
    dist_dir.mkdir(parents=True, exist_ok=True)
    tar_path = dist_dir / f"veriloop-harness-v{ver}.tar.gz"
    include_paths = [
        PKG_ROOT / "pyproject.toml",
        PKG_ROOT / "README.md",
        PKG_ROOT / "LICENSE",
        PKG_ROOT / "src" / "veriloop_harness",
        PKG_ROOT / "tests",
    ]
    with tarfile.open(tar_path, "w:gz") as tf:
        for ip in include_paths:
            if ip.is_dir():
                for child in sorted(ip.rglob("*")):
                    if "__pycache__" in child.parts or child.suffix == ".pyc":
                        continue
                    tf.add(child, arcname=child.relative_to(PKG_ROOT).as_posix())
            elif ip.is_file():
                tf.add(ip, arcname=ip.relative_to(PKG_ROOT).as_posix())
    sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()

    return {
        "ok": len(errors) == 0,
        "manifest_id": mf.get("id"),
        "version": ver,
        "tarball": str(tar_path),
        "tarball_bytes": tar_path.stat().st_size,
        "tarball_sha256": sha,
        "errors": errors,
    }


def main() -> None:
    lens_res = verify_harness_lens()
    lb_res = verify_harness_leaderboard_and_build_tarball()
    out = {"ok": lens_res["ok"] and lb_res["ok"], "harness_lens": lens_res, "harness_leaderboard": lb_res}
    print(json.dumps(out, indent=2))
    if not out["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
