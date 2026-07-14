# Finals Readiness Assessment

> 本文件是高层摘要。详细问题、整改设计和验收状态以`docs/advanced_plan.md`、`docs/analysis/2026-07-13-system-audit.md`和`docs/analysis/2026-07-14-autodl-native-offload.md`为准。

Date: 2026-07-13

This assessment compares the current source and evidence boundary with the local competition requirements. It is a prioritized work list, not a claim that the listed capabilities are already complete.

## Basis

- The contest requires KV-cache awareness, adaptive management, transparent framework integration, cache/latency/context/throughput evidence, heterogeneous hardware support, and strong engineering quality.
- Finals weight code and execution, design documentation, defense, real development history, disclosures, and reproducible evidence heavily. See `docs/contest/比赛摘要.md`.
- 当前主路径为vLLM `OffloadingConnector`加载`SAVEROffloadingSpec`、canonical shared CPU region、完整块原子SSD、MLT能力门禁和run-scoped指标。`0abac5b`实现内容的本地门禁为201项单测通过；提交前dirty WSL整改回归为40/40、exact match、456个demote、8个promote和128个physical external-hit tokens，只作开发证据。旧AutoDL单服务三级闭环有效，但跨服务复用/corruption和canonical int8根因结论已撤回，必须在clean当前提交重验。

## Priority 0: Correctness and System Boundary

| Gap | Why it matters | Required completion evidence |
|---|---|---|
| New offload path lacks multi-topology evidence | The canonical shared region removes the legacy tensor singleton, but multi-process, TP/PP and multi-group behavior is not yet qualified. | Explicit supported-topology matrix with exact recovery or clear fail/fallback behavior. |
| SSD tier lacks current clean native-Linux evidence | 旧AutoDL只证明单服务闭环；跨服务key不稳定，corruption没有命中目标。 | 当前clean commit上的原生压力、三运行持久化/定点corruption、正确输出、物理I/O和故障处理。 |
| Catalog, payload, movement, and telemetry remain separate state surfaces | Local queue/expiry/stale-generation/partial-payload transactions and run-isolated metrics are repaired; crash durability is still not production-grade. | AutoDL long-pressure evidence plus remaining duplicate-callback, crash/restart, checksum, and reconciliation tests. |
| GPU recovery path relies on several fallback layers | A performance optimization must not become a positive hit before true data restoration and exact output confirmation. | Focused multi-layer/block-order tests, a real recovery smoke, error-injection coverage, and clear fallback telemetry. |

## Priority 1: Credible Measurement

| Gap | Why it matters | Required completion evidence |
|---|---|---|
| Historical APC-first matrix had zero SAVER external loads | It can describe observed end-to-end behavior but cannot prove SAVER CPU/SSD recovery or transfer-path gains. | Separate SAVER-first functional matrix (`SAVER_LOAD_VERIFY=1`) with external save/load/hit token telemetry, then a normal performance matrix. |
| No final native-Linux evidence after current recovery fixes | WSL is suitable for fast regression only; final results require the formal environment and reproducible artifacts. | Native-Linux run with commit, dependency versions, model path/identity, GPU/CPU/RAM/SSD, command, output directory, and known failures. |
| Results need full scorecard and stratification | The rubric includes performance, overhead, generality, innovation, and engineering quality. Aggregate ratios can hide regressions. | Repeated cold/warm TTFT, throughput, external hit rate, context capability, RSS/VRAM/SSD/startup, exact match/error counts, split by context and pressure. |
| Baseline and path attribution are easy to confuse | vLLM APC, LMCache, and SAVER metrics measure different things. | Per-mode metric definitions, baseline configuration capture, raw telemetry, and a report explicitly separating external hits from APC tokens. |

## Priority 2: Strategy and Generality

| Gap | Why it matters | Required completion evidence |
|---|---|---|
| Admission is insufficiently exercised | The latest WSL smoke accepted admissions but did not demonstrate rejections or calibration quality. | Pressure and reuse-distribution tests that show accepted/rejected cases, false-positive cost, and threshold rationale. |
| Ghost/FTRL claims are ahead of performance evidence | The learner now consumes new group-specific events using the documented entropy-regularized multiplicative update, but still needs evidence that it beats simple baselines rather than merely runs. | Fixed-seed ablation: LRU, admission-off, Ghost-off, learner-off, and full policy, with the same workload/pressure matrix and confidence/variance reporting. |
| Model and hardware scope is narrow | The rubric values generality and broad hardware support; one model/GPU cannot establish it. | Derive geometry/config where possible, run at least two realistic model configurations, and document supported versus unverified CPU/GPU/platform combinations. |
| Telemetry schema is versioned but formal sampling is incomplete | Run ID, atomic dump, physical hit tokens and process-tree sampling now exist; WSL lacks process-level NVIDIA accounting and device-level SSD I/O. | AutoDL artifact covering tier bytes, moves, errors, external hits/tokens, latency distribution, policy decisions, GPU peak, device I/O and environment metadata. |

## Priority 3: Delivery and Defensibility

| Gap | Why it matters | Required completion evidence |
|---|---|---|
| Final materials need a single evidence narrative | The final score includes design document, defense, and video; inconsistent old documents undermine credibility. | Align README, design, testing analysis, PPT, video script, and handoff/progress index to one verified result set. |
| AI and third-party disclosure must be complete | The contest explicitly requires AI tool/scenario/output/interaction disclosure and source/license attribution. | Update `docs/ai-usage/README.md`, `docs/references/README.md`, design/PPT disclosures, and preserve representative interaction records without secrets. |
| Development history must be reviewable | Finals require staged commits and source-level analysis. | At least four meaningful final-stage commits, linked progress reports, clear commit messages, and a small decision timeline. |
| Reproducibility needs operational hardening | Final evaluators must be able to understand dependency and environment limits. | Pinned environment instructions, an environment capture command, a clean smoke command, expected outputs, and failure notes. |

## Recommended Sequence Through Mid-August

1. Mid-July: lock topology boundaries, state-transition tests, SSD functional path, and telemetry schema.
2. Late July: native-Linux SAVER-first functional verification and controlled failure/pressure coverage.
3. Early August: normal benchmark/ablation matrix with baselines, repetitions, stratification, and artifact curation.
4. Final week: evidence review, design/README/PPT/video alignment, disclosure/license audit, and a clean reproduction rehearsal.

## Division of Work

- Codex or an experienced reviewer should own the topology contract, cross-process/durability decision, state-machine review, benchmark methodology, and final interpretation.
- Claude/DeepSeek can efficiently implement focused tests, configuration matrices, output-schema plumbing, documentation updates, and well-bounded bug fixes after the invariant and acceptance test are supplied.
- Team members retain authority over contest narrative, supported-platform scope, result selection, and final sign-off.

The practical objective is not to claim every desired capability. It is to make the supported path correct, measurable, reproducible, and honestly scoped, then demonstrate a defensible improvement where the evidence is strongest.
