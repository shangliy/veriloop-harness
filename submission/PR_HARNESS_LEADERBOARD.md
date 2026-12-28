# PR Draft — Add `veriloop-harness` (`v0.3.0`) to `harness-hub/harness-leaderboard`

## Suggested PR Title
`Add community harness: veriloop-harness (v0.3.0)`

## Files to Copy into `harness-hub/harness-leaderboard`
- `community/veriloop-harness/manifest.json` ← from `packages/veriloop-harness/submission/harness-leaderboard/manifest.json`
- `community/veriloop-harness/logo.svg` ← from `packages/veriloop-harness/submission/harness-leaderboard/logo.svg`

*(Ensure `veriloop-harness-v0.3.0.tar.gz` is uploaded to GitHub Release `v0.3.0` at `https://github.com/shangliy/veriloop-harness/releases/tag/v0.3.0` matching the pinned `sha256` in `manifest.json`.)*

## PR Body

Submits **VeriLoop Harness (`veriloop-harness` `v0.3.0`)** to the community evaluation queue.

### Summary
- **Runtime:** Pure Python 3.10+ standard library (zero third-party runtime dependencies; release tarball ~48 KB), bootstrapped cleanly using pinned `python-build-standalone` (`cpython-3.12.16`) and launched via `PYTHONPATH=<install>/src /tmp/hlb-vlh-python/bin/python3 -s -m veriloop_harness.cli`.
- **Wire protocol:** Native OpenAI Chat Completions (`openai-chat`) preserving `reasoning_content` across tool turns, forwarding `--effort` (`reasoning_effort`) and `--max-output-tokens` (`max_completion_tokens`) unchanged, and omitting `temperature` overrides.
- **Tools & reliability:** 4 canonical tools (`bash`, `read`, `edit`, `write`) with cross-harness argument aliasing, file-backed stdout/stderr preserving background daemons, bounded PNG/baseline-JPEG multimodal `read` with provider-agnostic refusal fallback, `length`/`MAX_TOKENS` output-cutoff recovery, and window-aware compaction (`min(0.85 * w, w - 32768)`) with protected latest-batch checkpointing and bounded overflow shortening.
- **Trajectories:** Native Harbor `ATIF-v1.7` JSON written directly via `--atif-out`.
- **Single-model & OOD purity:** Strictly single-model at test time; zero Terminal-Bench 2.1 or DeepSWE v1.1 tuning or task-specific logic.

### Local Verification
- [x] `31/31` unit and loopback wire-probe tests pass (`PYTHONPATH=src pytest -q tests`), covering OpenAI wire headers/fields, `reasoning_content` pass-through, `KEY_LEN=0` credential scrubbing, background daemon survival, multimodal image capture & HTTP 400/404/413/415/422 fallback, `length`/`MAX_TOKENS` cutoff recovery, HTTP 400 overflow compaction + latest-batch shortening, and strict `ATIF-v1.7` schema checks.
- [x] Extracted `veriloop-harness-v0.3.0.tar.gz` verified against pinned `sha256` and launched with exact `version_command` (`python3 -s -m veriloop_harness.cli --version` → `veriloop-harness 0.3.0 (gen11)`).
