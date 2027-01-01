# veriloop-harness

A zero-dependency Python coding-agent harness evolved offline through cross-family multi-persona review (`persona-org`), designed for strictly single-model execution, reproducible benchmarking, and native [Harbor](https://harborframework.com) `ATIF-v1.7` trajectory export.

- **Zero third-party runtime dependencies** — pure Python 3.10+ standard library (~47 KB release tarball).
- **Two wire protocols out of the box** — `OpenAIChatClient` (any OpenAI-compatible `/chat/completions` endpoint with `reasoning_content` pass-through, `reasoning_effort`, `max_completion_tokens`, and zero forced `temperature` overrides) and native `GeminiClient` (Google Gemini Function Calling with `thoughtSignature` preservation, native `thinkingConfig.thinkingLevel` via `--effort minimal|low|medium|high`, and opt-in `VALIDATED` `allowed_tools` enforcement).
- **4 canonical tools with cross-harness argument aliasing** — `bash` (file-backed stdout/stderr so background daemons survive exit, CR progress-bar collapse, 1/3-head + 2/3-tail truncation with saved full-log path), `read` (line-numbered paging up to 2,000 lines / 50 KB plus bounded no-follow PNG/baseline-JPEG multimodal capture with provider-agnostic refusal fallback), `edit` (atomic single/multi-edit with closest-line mismatch hints), and `write`.
- **Reliability & context management** — periodic pruning of stale bulky lookups, window-aware same-model compaction at `min(floor(0.85 * w), max(1024, w - 32768))`, latest-batch protection with bounded single-shot `shorten_latest_batch()` overflow fallback, and `length` / `MAX_TOKENS` output-cutoff recovery.
- **Native Harbor `ATIF-v1.7` export & OS isolation** — headless `veriloop-harness exec` with unlimited defaults (`--max-steps 0 --cost-limit 0`), scrubbed child environments (all `*KEY*`/`*TOKEN*`/`*SECRET*` stripped), and optional Bubblewrap (`--bwrap --unshare-net`) sandboxing.

---

## Quickstart

```bash
# Install with zero external dependencies
pip install --no-deps .

# Verify CLI version (also works directly from extracted tarball via python3 -s)
veriloop-harness --version
# veriloop-harness 0.3.2 (gen17)

# Headless OpenAI-compatible run (Harbor / Harness Leaderboard style)
export HLB_VERILOOP_API_KEY="your-key"
veriloop-harness exec \
  --workspace "$PWD" \
  --protocol openai \
  --base-url "https://router.huggingface.co/v1" \
  --model "deepseek-ai/DeepSeek-V4.1-Flash" \
  --api-key-env HLB_VERILOOP_API_KEY \
  --effort low \
  --context-window 131072 \
  --max-output-tokens 16384 \
  --input-modalities text,image \
  --atif-out ./trajectory.json \
  < task.md
```

Run the full unit and loopback wire-probe test suite:

```bash
PYTHONPATH=src pytest -q tests
# 49 passed
```

---

## Benchmarks (Single Frozen Model, Paired Evaluations)

All test-time runs call **only one frozen model** (`gemini-3.1-flash-lite`) with identical isolated single-commit shallow worktrees, identical zero-Docker SWE-bench Verified oracle grading, and identical per-task budgets (`max_steps=30`, `cost_limit=$0.05`, `cmd_timeout=60s`, `task_timeout=300s`).

### 1. Metered OpenAI-Proxy Showdown vs. Leaderboard #1 (`Oppi v2`) — 30 Tasks (`20 Dev + 10 Blind Val`)

Both arms ran through the **exact same local OpenAI Chat Completions metering proxy** forwarding to Google's OpenAI-compatible endpoint with identical provider-default temperature, `max_output_tokens=8192`, `context_window=1,048,576`, and zero API keys in child processes:

| Harness | Dev (20) | Blind Val (10) | **Combined (30)** | All-In Tokens | USD Cost | Avg Steps |
|---|---:|---:|---:|---:|---:|---:|
| `Oppi v2` (`Pi 1.2.0 + oppi-v2.ts`) | 8/20 (40.0%) | 4/10 (40.0%) | **12/30 (40.0%)** | 13,664,391 | $0.8875 | 28.6 |
| **`veriloop-harness v0.3.0` (`gen11`)** | **7/20 (35.0%)** | **3/10 (30.0%)** | **10/30 (33.3%)** | **6,452,059 (-52.8%)** | **$0.5987 (-32.5%)** | **26.0** |

- **Pass-rate difference:** `-6.7 pp`, paired stratified bootstrap 95% CI `[-23.3 pp, +10.0 pp]`, two-sided exact McNemar `p = 0.6875` (`8` both pass, `2` `veriloop`-only wins vs. `4` `Oppi v2`-only wins — statistically tied under Harness Leaderboard's paired-CI tie rule).
- **Token ratio:** **`0.472x` (`-52.8%`)**, 95% CI **`[0.386, 0.584]`** (strictly `< 1.0`).
- **USD cost ratio:** **`0.675x` (`-32.5%`)**, 95% CI **`[0.587, 0.779]`** (strictly `< 1.0`).

### 2. Paired 50-Task SWE-bench Verified (`Dev + Blind Val + Physically Sealed Held-Out`) vs. `mini-swe-agent==3.1.0`

| Split (`gemini-3.1-flash-lite`) | `mini-swe-agent==3.1.0` | `veriloop-harness v0.2.0` (`gen2`) | Delta |
|---|---:|---:|---:|
| Dev (20 tasks) | 4/20 (20.0%), 5.66M tok, $0.435 | **7/20 (35.0%)**, 4.80M tok (-15.2%), $0.413 | +15.0 pp |
| Blind Val (10 tasks) | 3/10 (30.0%), 2.76M tok, $0.215 | **6/10 (60.0%)**, 2.31M tok (-16.2%), $0.201 | +30.0 pp |
| Sealed Held-Out (20 tasks, `chmod 000`) | 1/20 (5.0%), 5.86M tok, $0.467 | **2/20 (10.0%)**, 4.51M tok (-23.1%), $0.390 | +5.0 pp |
| **Combined 50 Tasks** | **8/50 (16.0%)**, 14.28M tok, $1.118 | **15/50 (30.0%)**, **11.62M tok (-18.6%)**, **$1.004 (-10.2%)** | **+14.0 pp** |

- 50-task paired stratified bootstrap 95% CI: **`[+2.0 pp, +26.0 pp]`**; one-sided exact McNemar `p = 0.0327`, two-sided `p = 0.0654` (`9` wins vs. `2` losses).
- Direct `v0.3.0 (gen11)` native-Gemini Dev verification: `6/20 (30.0%)`, `4.80M` tokens (`-15.2%`), `$0.417` (`-4.0%`).

### 3. Native Gemini `--effort high` Paired Generalization (`v0.3.2`, `gemini-3.1-flash-lite`)

Wiring `--effort` / `reasoning_effort` to Gemini's native `generationConfig.thinkingConfig.thinkingLevel` (`MINIMAL` / `LOW` / `MEDIUM` / `HIGH`, default omitted for backward compatibility) produced a monotonic, zero-regression lift across three independent interleaved paired evaluations (`H=30`, `task_timeout=360s`, `$0.10/task` cap, `bwrap` + worktree confinement):

| Split / Phase (`gemini-3.1-flash-lite`) | `minimal` (default) | `--effort high` | Paired Delta | Cost / Task (`minimal` → `high`) |
|---|---:|---:|---:|---:|
| Dev-20 Phase 1 (Screen + 2× discordant repeats, 24 pairs) | 28.3% raw | **35.0% raw** | **`+6.67 pp` adj (`+16.67 pp` swing)** | `$0.0181 → $0.0273` |
| Dev-20 Phase 2 (Fresh Uncached Confirm + 2× repeats, 28 pairs) | 33.3% raw | **41.7% raw** | **`+6.67 pp` adj (`+16.67 pp` swing)** | `$0.0210 → $0.0273` |
| Blind Val (9 clean pairs; 10th task `sympy-22456` `minimal` hit billing HTTP 402 while `high` failed cleanly at 30 steps) | 3/9 (33.3%) | **5/9 (55.6%)** (`5/10` overall) | **`+22.2 pp` (`2` wins, `0` losses)** | `$0.0201 → $0.0268` |

- Across all `61` clean paired draws (`24 + 28` Dev + `9` Blind Val), `--effort high` recorded **`0` confirmed task regressions**, lifted KV-cache hit rate to `73–74%`, and averaged `$0.0268–$0.0273/task`.
- **Apples-to-apples disclosure:** The earlier `Oppi v2` showdown (`40.0%`, `$0.0291/task`) ran with `thinkingLevel=off` over the OpenAI proxy; native Gemini `--effort high` is an opt-in reasoning configuration and should be compared only with disclosed thinking settings.

### Methodological Disclosures
- In the `mini-swe-agent==3.1.0` comparison, upstream `mini-swe-agent` ran with `temperature=0.0` and `max_tokens=4096` whereas `veriloop-harness` kept provider-default temperature (`1.0`, matching Harness Leaderboard's no-override policy) and `8192` output tokens. In the `Oppi v2` showdown above, both harnesses used identical provider-default temperature and `8192` max output tokens over the exact same OpenAI metering proxy.
- Offline code evolution and cold cross-family code review were performed with `persona-org` (`porg`); at inference time `veriloop-harness` is strictly a single-model, single-agent runtime with zero benchmark-specific rules.

---

## Submission Packs

Pre-verified submission artifacts live under [`submission/`](submission/):
- **Harness Lens:** [`submission/harness-lens/harnesses/veriloop-harness/harness.yaml`](submission/harness-lens/harnesses/veriloop-harness/harness.yaml) & [`extract.yaml`](submission/harness-lens/harnesses/veriloop-harness/extract.yaml)
- **Harness Leaderboard:** [`submission/harness-leaderboard/manifest.json`](submission/harness-leaderboard/manifest.json) & [`logo.svg`](submission/harness-leaderboard/logo.svg)

## Security & Isolation Model (`v0.3.1`)

- **Headless autonomous execution (no interactive approval gate):** `veriloop-harness` executes tool calls automatically without human confirmation prompts. Run it strictly inside an isolated container (e.g. Harbor/Docker) or with Bubblewrap (`--bwrap` / SDK default `use_bwrap=True`).
- **Fail-closed Bubblewrap (`bwrap`) sandboxing:** When `use_bwrap=True` (SDK default) or `--bwrap` (CLI) is requested and the `bwrap` binary is unavailable, `bash` **refuses to execute** (`returncode=126`) instead of silently falling back to unsandboxed bash. Unsandboxed execution requires explicitly opting out (`use_bwrap=False` or omitting `--bwrap` inside an external container boundary).
- **Workspace path confinement & host secret masking:** `read`, `edit`, and `write` enforce real-path containment inside `worktree` by default (`confine_to_worktree=True`), rejecting outside absolute paths, `..` traversal, and escaping symlinks (including symlinked parent directories and dangling symlinks). `mask_paths` / `VERILOOP_SANDBOX_MASK_PATHS` provide defense-in-depth across `bash`, `read`, `edit`, and `write`, and `scrubbed_env()` strips all `*KEY*`/`*TOKEN*`/`*SECRET*`/`*PASS*`/`*AUTH*`/`*CREDENTIAL*`/`*COOKIE*` env vars from child processes.

---

## License

Apache-2.0 — see [LICENSE](LICENSE).
