# DDL-SAVER Collaboration Guide

This file defines durable collaboration rules for every coding agent and team member. The companion policy file contains the same rules. Update both files in the same commit whenever a durable rule changes.

## 0. Language

Unless a technical term, source quotation, command, code identifier, license text, or external submission requirement makes another language necessary, use Chinese for new agent communication and project-facing collaboration material. Preserve identifiers and verbatim external material; do not translate them in a way that changes their meaning.

## 1. Read Before Acting

Use this order when starting a task:

1. `AGENTS.md` or `CLAUDE.md`.
2. `README.md`, `docs/repository-layout.md`, `docs/design.md`, and `docs/reproduction.md`.
3. `docs/contest/比赛摘要.md` for evaluation and submission constraints.
4. `docs/progress/README.md` and the newest relevant stage report.
5. `handoff/README.md`, then `handoff/gzy/README.md` and its newest entry.
6. The affected source, tests, and experiment guide before proposing a change.

`handoff/` is a volatile operational record, not proof of a performance claim. Treat an experimental result as reusable evidence only when it includes the commit, environment, command, raw-output location, and stated limitation. Historic reports remain useful context but do not override current code or verified evidence.

## 2. Roles and Review Boundaries

The project deliberately assigns different work to agents with different reliability and cost profiles.

| Work class | Primary owner | Required review |
|---|---|---|
| Architecture, state-machine semantics, process boundaries, data durability, public contracts, benchmark methodology, and final claims | Codex / experienced human reviewer | Source review plus focused validation before merge |
| Local refactors, isolated implementation, test additions, documentation maintenance, configuration, formatting, and routine bug fixes | Claude/DeepSeek or another implementation agent | Human or Codex review when behavior reaches a protected boundary |
| Competition claims, final design, presentation, video, AI disclosure, and third-party attribution | Team members | Team review and source-backed evidence |

Protected boundaries include the `SAVEROffloadingSpec` and legacy `SAVERConnectorV2` lifecycles, complete-block CPU/SSD protocol, cross-process state, cache-hit accounting, metric definitions, and vLLM/LMCache integration. Routine agents must not change these boundaries, their invariants, or benchmark conclusions without an explicit review task.

## 3. Architecture Invariants

- Do not modify vLLM source code. Integrate through the supported connector and external adapter boundaries.
- A positive external cache hit requires an existing, complete payload that has actually been restored into the worker KV cache. Catalog metadata alone is insufficient.
- Do not put tensor payloads in metadata, and do not mark an open tail as a complete block.
- Keep physical GPU block IDs separate from logical block positions. Key generation, token offsets, prefix protection, and policy features must use canonical content/position data, never allocator slot numbers.
- Compatibility metadata for one request must never generate a positive hit for another request. Prefer canonical token-content keys across scheduler and worker; a global last-request token list is not a cache index.
- Keep the catalog, payload store, tier ledger, movement state, and telemetry mutually consistent. Define ownership and failure behavior before changing any one of them.
- The primary data path is `saver-offload` / `SAVEROffloadingSpec`. Add new CPU, SSD, MLT, namespace, or tier-lifecycle behavior there. Keep `SAVERConnectorV2` as `saver-v2-legacy` for correctness regression and unmigrated experiments; do not grow two competing data planes.
- SSD publication and recovery operate on complete logical offload blocks. Preserve namespace isolation, checksum validation, write/fsync/rename/index ordering, staged all-or-nothing loads, bounded capacity, and restart reconciliation.
- MLT defaults to capability-gated `auto`. `on` must fail if qualification or the CUDA guard roundtrip fails; fallback must record its effective engine and must never be reported as MLT. WSL safe-copy evidence is not native-Linux MLT evidence.
- Legacy `SAVERConnectorV2` requires the documented single-process mode. The primary path uses vLLM shared offload regions, but multiprocess, multi-GPU, TP/PP, and multi-group support remain unverified until an explicit topology matrix passes.
- The project must distinguish SAVER external hits from vLLM APC/internal `cached_tokens`. One is never evidence for the other.
- Cache-hit rates require physical token counters. Do not infer them from TTFT. Single-run context-extension fields stay unavailable unless a validated maximum-context sweep supplies a SAVER/native boundary ratio.
- Preserve fallback behavior and correctness checks around GPU copy paths. A faster path that cannot prove exact recovery is not a cache-hit path.

## 4. Evidence and Benchmark Rules

- State environment, commit, model, connector mode, workload, relevant flags, repetitions, output location, and known limitations with every claim.
- Report absolute metrics first: cold/warm TTFT, throughput, correctness, external hit counts/tokens, context capability, CPU RSS, GPU increment, SSD I/O, and startup time as applicable. Ratios must not hide worse absolute behavior.
- Split results by context length and pressure level. Do not rely only on an aggregate mean.
- `SAVER_LOAD_VERIFY=1` is functional-path evidence; it is not a normal performance configuration.
- Unit tests prove local behavior, not real vLLM recovery, SSD durability, or performance gain. APC-first historical results cannot prove SAVER external recovery unless external telemetry confirms it.
- Native Linux is the authority for final performance evidence. WSL is useful for smoke and regression checks when the documented WSL flags and GPU precautions are used.
- Cross-process metrics must be run-scoped and atomically published. Never reuse a stale fixed-path metrics file as evidence.
- 正式云环境只规定能力下限，不固定具体设备型号：GPU 性能级别不低于 RTX 4090、显存不少于 24 GiB、系统内存不少于 90 GiB；实际实例可能是 5090 或其他更高配置。不得把某一 GPU 型号、显存、RAM、SSD、驱动版本或容量速查表硬编码为后续测试环境事实。
- 每次正式运行必须在 run-scoped 工件中实时记录实际 GPU 型号/UUID/显存、CPU、RAM、SSD/文件系统、内核、驱动、CUDA/ROCm、PyTorch、vLLM、LMCache 和模型身份。上下文、并发和压力参数必须按该次探测结果重新校准；历史环境只能作为绑定原始工件的历史事实，不能外推。

## 5. Working Procedure

1. Inspect the current implementation, tests, docs, and uncommitted changes. Do not overwrite another contributor's work.
2. State the invariant or user-facing behavior being changed, then make the smallest coherent edit.
3. Add or update targeted tests for a changed behavior. Keep unrelated refactors out of a bug fix.
4. Run the narrowest meaningful verification first, then the relevant broader suite when feasible.
5. Record durable design decisions in `docs/`; record current commands, results, risks, and next actions in `handoff/gzy/`.
6. Update README, reproduction, AI-use, attribution, or progress documents whenever the change affects public claims, execution, ownership, or competition material.

Before declaring a problem fixed, check both the normal path and its failure/partial-state path. For cross-process, tier-movement, or recovery changes, reason explicitly about restart, duplicate calls, partial writes, concurrent access, and metric attribution.

## 6. Test and Environment Discipline

Baseline unit suite:

```bash
python -m pytest tests/test_saver -q
```

WSL functional smoke must use the documented flag and an explicit functional-evidence mode when validating real recovery:

```bash
/usr/lib/wsl/lib/nvidia-smi
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload --wsl --model Qwen/Qwen3-1.7B
```

Only terminate benchmark process groups whose PID, creation time, and repository ownership were recorded by this runner. Do not use global process-name or device-wide GPU cleanup by default. Record incomplete verification and its reason instead of presenting it as a pass.

## 7. Documentation and Handoff

- `README.md` explains the submitted project and its evidence boundary.
- `docs/design.md`, `docs/reproduction.md`, and `docs/repository-layout.md` are maintained technical references.
- `docs/progress/` contains concise, stable phase reports suitable for teammates and reviewers.
- `handoff/` is committed and team-readable. It contains frequent, granular operational updates, not credentials, private paths, model weights, raw large logs, or unreviewed conclusions.
- Each handoff entry must include scope, decisions, changed files or commits, verification with commands, evidence limitations, risks, and next actions. Keep it concise and link to durable docs instead of copying them.
- AI assistance and third-party/LMCache-derived material require the disclosures described in `docs/ai-usage/README.md` and `docs/references/README.md`.

## 8. Git and Safety

- Preserve user and teammate changes. Never reset, force-push, or delete artifacts unless the task explicitly requires it and the scope is understood.
- Do not create a local or remote branch unless the task explicitly requires one. Use a detached clean worktree for isolated validation; publish requested reports only to the named target branch with a normal fast-forward push.
- Do not silently replace, skip, or narrow an assigned verification gate. If a gate is infeasible or its premise is wrong, preserve the evidence, stop that gate, and report the conflict for review.
- Keep commits small, reviewable, and truthful. Use conventional prefixes such as `feat:`, `fix:`, `test:`, `docs:`, `refactor:`, or `chore:`. Do not place secrets or credentials in commits, handoffs, source, or command history.
- Do not claim a benchmark was run or a defect was fixed without the command/output evidence. Mark assumptions and unverified follow-ups plainly.
- Keep `AGENTS.md` and `CLAUDE.md` synchronized in the same commit.
