# Repository Layout and Maintenance Boundaries

This document describes the active submission layout. It is deliberately conservative: stable runtime entry points and archived history are retained; only confirmed dead material should be removed.

## Root and Governance

| Path | Role |
|---|---|
| `README.md` | Submission-facing project overview, evidence boundary, and reproduction entry points |
| `AGENTS.md`, `CLAUDE.md` | Same durable collaboration rules for coding agents and teammates |
| `handoff/` | Tracked, frequent operational handoffs; see `handoff/README.md` |
| `requirements*.txt`, `pytest.ini` | Reproducible development and inference dependencies |

## Active Implementation

| Path | Role |
|---|---|
| `src/saver/` | SAVER implementation: dataplane, runtime/control plane, engine, scoring, compression, storage, telemetry, and optional plugin boundary |
| `src/integration/vllm/` | vLLM connector integration, workload construction, and connector-facing utilities |
| `src/runtime/` | Maintained benchmark and operational entry points. `saver_bench.py` is the primary reproduction runner. Files prefixed with `_` are maintainer research helpers, not final submission interfaces. |
| `src/events/` | Event schema reserved for trace/observability integration; retain unless the trace boundary is formally retired. |
| `tests/test_saver/` | Main unit and focused integration regression suite |
| `configs/` | Benchmark and ablation configuration |
| `experiments/` | Experiment guide, known pitfalls, runnable experiment assets, and ignored generated outputs |

## Documentation and History

| Path | Role |
|---|---|
| `docs/design.md` | Architecture and design decisions |
| `docs/reproduction.md` | Environment and execution instructions |
| `docs/contest/` | Local contest requirements and source material |
| `docs/progress/` | Stable stage reports, suitable for review and competition history |
| `docs/analysis/` | Current structured technical assessment and final-preparation priorities |
| `docs/ai-usage/`, `docs/references/` | AI and third-party attribution disclosures |
| `archive/legacy/` | Superseded simulator, strategy, scripts, and detailed historical records; read as history, not the active execution contract |

## Generated and Private Material

Do not commit model weights, datasets, credentials, personal editor configuration, large raw logs, caches, or uncurated result artifacts. Keep local generated benchmark output under the ignored locations described by `.gitignore`; commit only small, curated tables, figures, and summaries that are needed for the competition record and cite the source command/commit.

When a file appears redundant, first search references, determine whether it is an active entry point or historical evidence, and record the reason for removal in the relevant handoff or progress report. Do not reorganize paths merely for visual neatness.
