# runtime/ — Shipped runtime: the code that leaves this repo inside every artifact

## Inputs
Nothing. This is a library, not a stage.

## Process
`vq_switch.py` (MoE VQ layers + Metal kernels), `vq_dense.py` (dense VQLinear / VQEmbedding), `vq_pack.py` (sub-byte codes), `vq_stage.py` (opt-in refinement stages, config `vq_stages`), shims (`dense_shim.py`, `glm5_shim.py`, `arch_resolve.py`), and `runtime_profile.py` (the v1.5 / v2 flag profiles).

## Outputs
Bundlers splice this text VERBATIM into `<artifact>/model.py` (see `bundle/`). Locate it with `vqlab._layout.runtime_file(name)`, never by a relative path.

## Rules that bite
- **Any edit here changes what `check-bundle` compares every published artifact against.** Run `vqlab check-bundle` across the fleet before and after.
- Dense and MoE are different runtimes (`vq_dense`'s fused path is gated on `codebook.shape[1] == 2`). A smoke test on one says nothing about the other.
- Threadgroup codebook cache: `K * dim * 2 < 32768` is a hard ceiling. Compute it FIRST.
- Don't rename or reformat these files, and don't edit their `vqlab.*` import strings: that text is what published bundles carry.
- **SKIPZERO switch** (docs/SKIPZERO.md): `VQSwitchLinear(row_table=...)` serves compact live rows; `#if SZ` in the d4 WALK decode kernel, the packed d2 WALK, the packed d8 WALK and SIMD_DEVX_SS decode kernels, and gemmseg2 (both arms, D_BAKE 2, 4 and 8) is the ONLY kernel code involved, compiled only when a row table is present (spec kernels, `_sz` name suffix). Any other dispatch with a row table REFUSES. Non-sz kernels are byte-identical to before (`tests/test_runtime_equivalence.py`). `skipzero_weights()` converts the `sz-pack` tensors at load, lazily; `skipzero_shard()` slices them per rank for a tensor split first (docs/SKIPZERO.md).
- **STALE vs FAIL.** `check-bundle` reports STALE (exit 0; 2 with `--strict`) when a bundle carries an earlier runtime listed in `equivalent_revisions.json`: byte-identical OUTPUT, only missing speedups. An entry goes in ONLY with `tests/test_runtime_equivalence.py` passing against it (every fleet geometry, decode + prefill N, fp16 + bf16). A kernel change that is not bit-exact never gets an entry: that is an instrument change (KL gate), and old bundles stay FAIL.
- **REFINEMENT STAGES** (`vq_stage.py`, config `vq_stages`, written by `vqlab fit refine write`): a staged expert stack serves base + sum_k B_k[stage_k codes] * base scale as the base's VQSwitchLinear output PLUS one VQSwitchLinear per stage (stage codes packed at log2(k), B_k = the stored folded codebook alpha_k * C in the base codebook's dtype, the base's own vq_scales and row table), summed in fp32. The stored tensors are the module's parameters (no load-time conversion, any loader fills them), and a stage tensor no load replaced makes the call REFUSE rather than serve the base. No new kernel and no byte of `vq_switch.py` changed. It is appended to a MoE bundle by `core/artifacts/staged_bundle.py` (the bundler and `fit refine write`), so it imports only mlx and carries no `from __future__`; `check-bundle` requires the current text. A d8 stage codebook is served zero-padded to 2048 rows (memory only): packed d8 prefill with gemmseg2's threadgroup codebook is wrong for codes >= K/2 at K256/K512 (the cache holds K half4; a d8 entry reads two; `tests/test_vq_stage.py` xfail, not fixed), and d8 skip-zero decode at small K picks the `_tg` kernel, which refuses a row table. Tensor-parallel splits of staged modules are not supported.
