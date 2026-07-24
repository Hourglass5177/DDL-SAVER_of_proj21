# Legacy Archive

This directory keeps code and test assets from earlier exploration phases.
They are retained for reference and rollback, but they are not part of the
current default test or benchmark path.

Current mainline code lives in:

- `src/saver/`
- `src/integration/vllm/offloading/`
- `src/runtime/saver_bench.py`
- `src/runtime/saver_ssd_gate.py`

Current active tests live in `tests/test_saver/`.
Current project status and documentation navigation live in
`docs/current-status.md`. Files retained here must not be imported by the
main data path or formal benchmark.
