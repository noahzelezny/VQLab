# fit/ — Fit: teacher weights -> codebooks + codes

## Inputs
A bf16 teacher (on the HDD, never re-downloaded), a family, a geometry (d, K) or a geomap.

## Process
`vqlab fit-moe` (`--pack` packs codes to true bit width as each shard is written, so unpacked K>256 codes never land on disk), `fit-dense`, `fit-ple`, `geo-build` (refit only the named modules; every other module keeps its shipped bytes), `harvest-parts`, `fits` (the fit store: index / list / file).

Library: `kmeans.py` holds every fitter's k-means (seeding, assignment, Lloyd), one function per variant, named for how it works: numpy in-RAM (`kmeanspp_init`, `assign`, `lloyd`; additive VQ, `additive_codebooks.py`), streamed MLX distances (`kmeanspp_init_pooled`, `assign_chunked`, `lloyd_weighted`; geo-build, fit-additive), resident MLX (`kmeanspp_init_mx`, `kmeans`, `assign_mx`; fit-moe, fit-dense, fit-ple). Packing is the runtime's `runtime/vq_pack.py`; geo-build imports it.

## Outputs
A new directory (never in place) carrying `vqlab_provenance.json`: the fitter settings, seed, inputs and per-module origin. `geo-build` also keeps `origins.json` in its parts dir.

## Rules that bite
- Never copy a k-means into a fitter. Each variant's output is pinned bit-for-bit by `tests/test_kmeans_golden.py`; a numerics change to one is an instrument change, not a refactor.
- `vqlab fit-additive` (`fit_additive.py`; the codebook math it shares is `additive_codebooks.py`) fits C1+C2 (default 128x128) and writes them EXPANDED as ordinary d4-K16384 parts + origins.json; assemble with `geo-build --reuse`. Recipe init says "additive", so `--pool` never mixes it into ordinary builds. Compare against a true d4-K16384 refit at identical bytes with paired KL; weight relerr against K256 is not a fair comparison (different code width).
- `vqlab reselect calibrate|apply`: G-aware code re-selection (F67-F75) on a fixed codebook, block-diagonal Gram from self-generated text. F78 rejected it under the old ppl gate; it is re-tested under the F118 KL gate, ppl printed with its sign. Never filed in the fit store (its codes are not a k-means fit).
- `vqlab fit distill generate|targets|train|export`: output-level distillation (DWQ-style) of a finished artifact. `generate` answers a prompt file (JSONL conversations, `holdout` flags) with ANY servable build, batched here or served by Knurlogic (`--endpoint`, thinking at `--effort auto`, completion ids from logprobs, `--shard`/`--shards` to split one file across boxes): it only writes text, so a fast 8-bit writer costs no target fidelity. `targets` either scores that file (`--text`: every full row of its conversations by default, `valid/` from its held-out ones; it logs how many of the available rows it used) or self-generates from the TEACHER (the reselect seeds plus a bare BOS and an empty chat turn, with a held-out `valid/` split under seed+1), and caches its top-k in the `score kl` format (`core/source/topk_cache.py`); `targets.py` says what a targets cache IS (its identity, the memory-mapped reader a run uses). All text production is `selfgen.py`. `train` tunes `--train` groups (`codebooks,scales` default, `+affine` = affine attention / linear-attention / shared-expert scales+biases as DWQ does, `+norms`) through the differentiable decode graph (`vq_train.py`; fused kernels refused; linear attention's per-token gated-delta ops rerouted to `runtime/gated_delta_chunked.py`'s chunked core: T/C sequential steps instead of T), after a graph-vs-runtime logit parity check taken under the gradient transform the step runs in, checkpointed and resumed by re-running (`distill_train.py` is the ONE loop; how a step is taken is a `Strategy`, how it is persisted a `Checkpointer`), `--snapshot-every N` keeping the (small) tuned params along the way so `export --step N` can score the training curve; `export` writes a NEW dir (same codes and geometry, params cast to their storage dtype, sidecars and processor files carried) with a build record naming the calibration and the groups. Library code raises `vq_train.DistillError`; only `distill.py` turns it into an exit. The training loss and canary are NOT evidence: gate the export with paired `kl-ladder` against its base. "v3" is a release name, never a runtime profile value. Block-wise distillation hurt at 35B (E20): there is no block-wise mode.
- **How a fit uses its codebook**: `vqlab fits census` (exact per-entry counts from the codes, cached in `<store>/census.jsonl`): dead entries, entropy, zero-scale groups (the teacher's near-zero rows).
- **Look in the fit store first**: `vqlab fits list --family F --teacher T --layers A-B --geom dD-KK`. `geo-build --pool` reuses matches automatically. Every fitter files what it fits (`core/fitstore.put`).
- Seeded by default (1234). `--seed -1` is the only way to get a random draw, and the build record says so.
- `--relerr-abort` scales with K (K2048 ~0.19, K256 ~0.31, K128 ~0.46). Set it per geometry.
- Fitted parts go to the fit store (`vqlab.config.fit_store`). Never refit what was already paid for.
- Load source tensors on the CPU stream with `mx.eval` INSIDE the block (FINDINGS IV.1).

## Files
- `additive_codebooks.py`: additive (residual) VQ library: M small codebooks whose sum replaces one large one
- `distill.py`: `fit distill`: the command surface only (generate / targets / train / export), DistillError -> exit
- `distill_train.py`: THE distillation run: the loop, TrainConfig, State and loss log, fp32 masters, Adam, the tempered loss, canaries, Strategy / Checkpointer protocols with the in-memory pair, tuned_params, run record, export checks, parity gate
- `fit_additive.py`: `fit additive`: two small codebooks per module, expanded to one big one
- `fit_dense_vq.py`: `fit dense`: VQ-fit a dense MLP trio from a bf16 source
- `fit_moe.py`: `fit moe`: fused VQ-fit + assemble a MoE codes artifact (settings in a `FitRun`)
- `fit_ple.py`: `fit ple`: VQ-fit per-layer-embedding (PLE) tables
- `fits.py`: `fit fits`: find, index and file fitted VQ modules (over core/source/fit_store.py)
- `geo_build.py`: `fit geo-build`: rebuild an artifact with a new per-layer geometry map
- `harvest_parts.py`: `fit harvest-parts`: VQ fits out of a shipped artifact into a geo-build parts dir
- `kmeans.py`: every fitter's k-means: seeding, assignment, Lloyd updates (golden-pinned)
- `pipeline_train.py`: the pipeline-parallel step (decoder layers split across processes/boxes, hidden state forward, its cotangent back, GPipe microbatches; the loss, accumulation and Adam are distill_train's). `fit pipeline-check` (a split step equals the whole step bit for bit) lives in `selftest/pipeline_check.py`, since it needs the tiny synthetic model
- `stream_train.py`: the layer-streamed step (every decoder layer a one-layer pipeline stage; weights paged from per-layer files, boundary hiddens kept, reverse sweep recomputes each layer and takes its vjp, per-layer Adam state paged with the fp32 masters, the pages are the checkpoint). `fit stream-check` (a streamed step equals the in-memory step bit for bit) lives in `selftest/stream_check.py`
- `reselect.py`: `fit reselect`: activation-aware code re-selection on a fixed codebook
- `selfgen.py`: all calibration TEXT: self-generation (seeds, sampling of record, pool assembly; reselect and distill) and a prompt file's answers (batched here or served, shards, request seeds, rows packed from the file)
- `targets.py`: a distillation targets cache: what it IS (identity, splits, diversity) and how a run reads it (memory-mapped top-k, per-batch slices, the prefix)
- `vq_train.py`: trainable groups and the differentiable VQ decode graph (the only place that makes VQ modules trainable; never in runtime/)
