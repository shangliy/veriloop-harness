# PR Draft — Add `veriloop-harness` (`v0.3.0`) to `harness-hub/harness-lens`

## Suggested PR Title
`Add veriloop-harness (v0.3.0)`

## Files to Copy into `harness-hub/harness-lens`
- `harnesses/veriloop-harness/harness.yaml` ← from `packages/veriloop-harness/submission/harness-lens/harnesses/veriloop-harness/harness.yaml`
- `harnesses/veriloop-harness/extract.yaml` ← from `packages/veriloop-harness/submission/harness-lens/harnesses/veriloop-harness/extract.yaml`

*(Before opening the PR, replace `sha: "0000000000000000000000000000000000000000"` in `harness.yaml` with the pinned 40-char commit SHA of the `v0.3.0` tag on `https://github.com/shangliy/veriloop-harness`.)*

## PR Body

Adds **VeriLoop Harness (`veriloop-harness` `v0.3.0`)**, an open-source (Apache-2.0), zero-dependency Python 3.10+ coding-agent harness with 4 canonical tools (`bash`, `read`, `edit`, `write`), OpenAI Chat Completions (`reasoning_content` pass-through) + native Google Gemini Function Calling, bounded multimodal image capture with refusal fallback, output-cutoff recovery, protected latest-batch compaction, and native Harbor `ATIF-v1.7` trajectory export.

### Verification Checklist
- [x] Covers all 10 taxonomy dimensions in `data/taxonomy.yaml` with valid enum/multi values and <=90-char headlines.
- [x] Every source reference (`23/23` refs) verified against exact line ranges and code anchors in `shangliy/veriloop-harness@v0.3.0`.
- [x] `extract.yaml` extracts all 4 verbatim artifacts (`system_prompt`, `finish_gate_prompt`, `compaction_prompt`, `tool_descriptions`).
- [x] Strictly single-model at inference time (no subagent spawning, no forced temperature overrides, unlimited CLI defaults).
