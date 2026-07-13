# 010: Repository Governance and Final Preparation

Date: 2026-07-12

## Objective

After passing the preliminary stage, prepare the repository for iterative final-round work by separating stable project documentation, operational handoffs, historic records, and current technical risks.

## Changes

- Added tracked `AGENTS.md` and `CLAUDE.md` with the same long-lived collaboration rules, role boundaries, architecture invariants, validation discipline, and documentation policy.
- Added committed `handoff/` with an ownership index and a current `gzy` handoff entry. The previously ignored, stale `docs/handoff/` copies are removed.
- Added `docs/repository-layout.md` to make active modules, runtime entry points, documents, history, and generated artifacts explicit.
- Added `docs/analysis/finals-readiness.md`, a prioritized assessment of correctness, measurement, strategy, generality, and delivery gaps against the local contest requirements.
- Removed only the empty, unreferenced `src/integration/lmcache/` package. Active LMCache-derived code remains in its actual current locations.
- Removed empty ablation YAML placeholders and documented the implemented `--ablation` switches. `no_mlt` now disables both MLT H2D and D2H, so it is a valid transfer-path ablation.
- Made one-configuration and smoke runs honor `--output-dir` by atomically writing `single_result.json` beside metric reports and request samples.

## Evidence Boundary

后续更正：本阶段WSL工件的逻辑模型标签没有传入EngineCore，不得作为Qwen3-1.7B模型级证据；它只保留为历史路径诊断。实际模型绑定修复和新门禁见`012-data-first-three-tier.md`。

The same revision passed `python -m pytest tests/test_saver -q` with 141 tests. A WSL `SAVER_LOAD_VERIFY=1` smoke completed 18/18 requests with exact output recovery and observed external loads; its ignored local artifact is indexed by the current `gzy` handoff. This is functional evidence only: it does not prove native-Linux final performance, SSD tier movement, general multiprocess durability, or adaptive-policy gain. Historic APC-first benchmark results remain contextual and must not be reused as external-recovery evidence without matching telemetry.

## Outcome

The repository now has a stable information hierarchy:

1. `README.md` and `docs/` for submission-facing and durable technical material.
2. `docs/progress/` for compressed, reviewable stage history.
3. `handoff/` for frequent team-readable operational updates.
4. `archive/legacy/` for superseded exploration and detailed history.

The next phase is correctness-first: validate CPU/SSD movement and state consistency, collect native-Linux functional evidence, then run a stratified benchmark and ablation matrix before making final performance claims.
