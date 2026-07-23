# 2026-07-12 Repository and Validation Handoff

> **后续证据更正**：本条WSL运行的逻辑标签与EngineCore实际模型未绑定，不得继续作为Qwen 1.7B模型级证据；当前更正和实际1.7B结果见`2026-07-13-data-first-remediation.md`。

> **2026-07-22边界更正**：下文关于`src/saver/lmcache_plugin/`仍活跃的表述只反映当时状态。该未接入主路径的实验plugin现已删除；当前LMCache复用边界见`third_party/README.md`。

## Scope and Decisions

- The repository now tracks collaboration policy and frequent handoff material. Long-lived policy belongs in `AGENTS.md` and `CLAUDE.md`; durable reports belong in `docs/`; active operational context belongs in `handoff/gzy/`.
- Historic, ignored `docs/handoff/` copies were superseded because their test counts and runtime claims conflicted with current evidence.
- The empty, unreferenced `src/integration/lmcache/` package is removed. The actual active LMCache-derived integration remains under `src/saver/dataplane/lmcache_derived/` and `src/saver/lmcache_plugin/`.

## Current Verified Evidence

After the repository-governance changes, the WSL functional recovery smoke used a local cached Qwen 1.7B model with `SAVER_LOAD_VERIFY=1`, `--wsl`, and an explicit ignored output directory:

- 18/18 requests succeeded with `exact_match=true`.
- `save_count=224`, `load_count=135`, `load_hit_count=135`, and `external_hit_tokens=2160`.
- External lookup was positive for 17/18 requests; no load errors were recorded.
- CPU-to-SSD demotion and SSD-to-CPU promotion were both zero in that workload. Ghost/FTRL updates and evictions were also zero; this was not a pressure or policy-learning test.
- `python -m pytest tests/test_saver -q` reported 141 passing tests.
- The run persisted `single_result.json`, `metrics_report.json`, and request samples under `tmp/saver_bench/docs-governance-smoke-v2/`. That directory is intentionally ignored; re-run the documented command rather than treating the local path as a committed artifact.

The smoke observed cold/warm TTFT of 81.0/64.3 ms and 1716.6 tok/s on WSL, but these numbers are functional-run diagnostics, not a comparison or final performance claim. This evidence does not establish normal-path performance, multi-process behavior, SSD tier correctness, pressure-policy quality, or final native-Linux performance.

## Recent Relevant Commits

- `3901673`: validates V2 external KV recovery telemetry.
- `e68e502`: adds GhostTracker and FTRLLearner regression coverage.
- `ea430c6`: hardens eviction control-plane behavior.

The current working revision additionally makes `--ablation no_mlt` disable both MLT H2D and D2H, and persists single-configuration benchmark artifacts. Include its final commit ID when reporting the smoke externally.

Read the diff and current implementation before extending these changes; the commit labels alone are not a design contract.

## Important Boundaries and Risks

- `SAVERConnectorV2` runs with vLLM multiprocessing disabled. The in-process CPU payload store is not a durable cross-process backend.
- The preceding WSL smoke did not exercise SSD movement. Native Linux pressure tests, restart/partial-migration cases, and explicit fault injection remain required.
- Historic APC-first benchmark data cannot prove SAVER external load/recovery because external load telemetry was zero in that run.
- The current smoke observed admission accepts but no rejects, so admission calibration and policy coverage still need pressure scenarios.
- `FTRLLearner` currently learns from cumulative ghost-count style features and needs an ablation-backed assessment before making strong adaptive-policy claims.

## Next Actions

1. Run focused source/test review for catalog-payload-movement consistency and add tests for restart, partial failure, and tier transition invariants.
2. On native Linux, run a SAVER-first (`SAVER_LOAD_VERIFY=1`) functional matrix with external telemetry, then a separate normal benchmark matrix with repetitions and absolute metrics. SAVER-first retains APC as fallback for missing external payloads.
3. Exercise and document CPU-to-SSD demotion, SSD promotion, eviction, and error paths under controlled pressure.
4. Convert verified native results into the final design report, README evidence table, PPT/video material, and the required AI/third-party disclosures.
