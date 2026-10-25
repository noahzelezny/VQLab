# selftest/ — the whole pipeline, on a tiny synthetic model

Layer L12 (tests/test_layering.py): it drives every stage below it, so it
may import any of them, and nothing below may import it. Command:
`vqlab selftest` (also `vqlab gate selftest`).

## Inputs
None: it synthesizes its own checkpoints in a temp workspace and points the
fit store, manifest dir, families dir and queue dirs at it. Only the
reselect and distill fixtures write under configured scratch (and remove it).

## Process
- `__init__.py` — `main` (the runner: stages in print order), `check` /
  `skip` / `run` and the PASS/FAIL/SKIP report, the `Ctx` stages share.
- `synthetic_model.py` — the tiny dense checkpoint, the geo-build and
  fit-moe MoE fixtures, the unknown-family teacher, `decode_all`.
- one module per stage checked: `fit_checks`, `gate_checks`,
  `build_checks`, `records_checks`, `kernel_checks`, `family_checks`,
  `skipzero_checks`, `plan_checks`, `queue_checks`, `layout_checks`,
  `distill_checks` (also `vqlab fit distill selftest`).
- tools' own self-checks, moved out of the tools: `reselect_fixture`
  (`vqlab reselect selftest`), `sz_check_fixture` (`vqlab sz-check
  --selftest`), `sz_bitexact_cpu` (`vqlab sz-bitexact --selftest`). The CLI
  routes those flags here (`vqlab.commands.SELFTEST_ROUTES`), since a tool
  cannot import upward. `pipeline_check` is `vqlab fit pipeline-check` itself
  (run under `mlx.launch -n 2`) and `stream_check` is `vqlab fit stream-check`
  (`--selftest` for the tiny model): their command modules point here directly.

## Outputs
PASS/FAIL/SKIP lines and `N passed, N failed, N skipped`; exit 1 on any
FAIL. Adding a check: put it in its stage's module and keep the print
order; the line text is what users and CI compare.

## Files
- `build_checks.py`: the packer
- `family_checks.py`: onboarding a family (family-profile, onboard, teacher naming)
- `fit_checks.py`: the fitters (fit-dense, fit-moe, reselect, fit-additive)
- `gate_checks.py`: the gates (verify, check-bundle, pin, step verdict, spelling)
- `kernel_checks.py`: the runtime kernels, bundled and installed
- `layout_checks.py`: the package layout: corpus locator, one module object per name, CONTEXT routing
- `plan_checks.py`: planning tools (zero-groups, the pricer) and the paper tables
- `pipeline_check.py`: `vqlab fit pipeline-check`: a two-stage pipeline step of the tiny llama equals the step whole
- `stream_check.py`: `vqlab fit stream-check`: a layer-streamed step of an artifact (or the tiny llama, `--selftest`) equals the step in memory, resident and disk
- `chunk_bytes.py`: the per-token training bytes of a plain fp32 qwen3_5_moe layer's pieces, whole and under each chunk flag (`python -m vqlab.selftest.chunk_bytes [--tiny]`): the measurement behind mem_estimate's SCAN_SAVED_COPIES / MLP_SAVED_COPIES
- `queue_checks.py`: the job queue: pinned tree, loud failure, preflight
- `records_checks.py`: the records: manifest, build records, lineage, fit store recipes
- `reselect_fixture.py`: the reselect tool's CPU self-check
- `distill_checks.py`: `vqlab fit distill selftest`: closed-form decode gradients, MoE graph vs the runtime module, fused-kernel guard, resume and export round trip on a tiny llama, the streamed step
- `skipzero_checks.py`: vq-skipzero: pack -> expand on CPU, and the sz-bitexact CPU half
- `synthetic_model.py`: the tiny synthetic models every check runs on (the distill fixtures: tiny llama teacher and VQ student, their targets cache, a VQ MoE expert stack)
- `sz_bitexact_cpu.py`: the sz-bitexact gate's CPU self-check
- `sz_check_fixture.py`: the sz-check tool's self-check on a synthetic dead-row artifact
