# Handoff Directory

This directory is version-controlled, team-readable operational context. It bridges frequent work between teammates and coding agents without turning `README.md`, `AGENTS.md`, or the design documents into stale status logs.

## Structure

| Path | Purpose |
|---|---|
| `handoff/gzy/` | Current branch/team handoff entries and a short index |
| `handoff/<owner>/` | Future owner or topic-specific entries using the same convention |

Use `docs/progress/` for stable stage reports and `docs/` for durable design, reproduction, and analysis. Use `handoff/` for a narrowly scoped current update: what changed, what was verified, what remains risky, and what the next contributor should do.

## Entry Convention

Create entries as `YYYY-MM-DD-short-topic.md`. Keep each entry concise and include:

1. Scope and the decision made.
2. Changed files and/or commit IDs.
3. Verification commands, environment, and result.
4. Evidence boundary or unverified conditions.
5. Risks, blockers, and concrete next actions.

Link to durable documentation instead of duplicating long explanations. Update the owner index when a new entry becomes the latest useful context.

## Retention and Cleanup

`handoff/` is an operational record, not a permanent archive. An old handoff entry may be selectively deleted when all of the following are true:

1. It has been stale for a meaningful period, or most of its listed work has been completed or resolved.
2. Its durable decisions, verified evidence, and stage outcome have been summarized in an appropriate `docs/progress/` report.
3. It contains no unique unresolved risk, reproduction command, attribution record, or team decision that is absent from the retained documentation.

Before deletion, update the owner index and the relevant progress report if needed, then verify that no active document links to the entry. Git history remains the trace for removed operational detail; do not retain obsolete handoffs merely to duplicate a completed stage report.

## Safety and Quality

- Never record passwords, tokens, credentials, private URLs, personal paths, model weights, raw large logs, or unpublished sensitive data.
- Do not use a handoff as a benchmark source unless its command, commit, environment, artifact location, and limitations are complete.
- Correct superseded entries with a new dated note; do not silently rewrite history to make an old result appear current.
- Unless a technical term, command, quotation, or external requirement makes another language necessary, write handoffs and project-facing collaboration material in Chinese. Keep code identifiers and commands unchanged, minimize unexplained abbreviations, and make ownership clear.
