# Changelog

## Unreleased

- New family: `mistral5` (Mistral 5 Nano and Flash). `teacher-prep` links a
  release that ships `params.json` and `consolidated-*` shards into a teacher
  every tool reads; the fitter handles its ungated two-matrix experts, FP4
  sources and separately numbered layers; `stream-convert --struct` writes
  experts that arrive quantized as their scales alone and carries the vision
  tower, named as mlx-vlm's module names it. Streamed scorer and layer-leverage probe included; the
  scorer passed rule 5 on Nano. Needs a knurlogic with the architecture.
- Trellis codes (`fit-moe --layer-geom 'd2k1024s5=...'`, or any geometry
  `d2k<K>s<bits>`): `bits / 2` stored bits a weight, read through a 16-bit
  window of the row and hashed into a 1,024-entry table, encoded by an exact
  GPU Viterbi search. On Mistral 5 Flash experts, 15-17% less weight error than
  a d4 codebook at the same bits; whole model 34-40% less KL at the same size.
- `fit-moe --by-input fc2` stores the matrix after a ReLU one row an input, so
  its zero inputs cost nothing at run time, and `--drop-dead-units` zeroes
  hidden units whose second-matrix column is exactly zero (`sz-pack` then drops
  their rows). Both need a trellis geometry.
- `mtp-head-mistral5`: Mistral 5's draft head with its experts trellis-coded.
  Flash's goes from 6.5 to 4.1 GB with the same number of drafts accepted (756
  over 453 steps against 757 over 452, four prompts).
- `fit-moe --layer-geom` sets the geometry of named layers.
- Prefill of modules with one scale per 128 or more inputs uses the fused
  kernel: about 3x faster for those modules.
- `family-profile` counts DeepSeek-V4's experts as VQ targets: its key pattern
  refused the digit in `w1` / `w2` / `w3`.
- MTP: the Qwen3.5-397B VQ-2.2 prefill no longer times out at the first chunk.
  The drafting head is now seeded one committed token at a time (previously a
  single full-attention forward over the whole 2048-token chunk built a graph
  that hung inside `mx.eval`; measured on the 397B VQ trunk, 2026-11-21, chunk
  128 gives the old seed's acceptance on every prompt, 0.9318, and at 2048 the
  generation completes, 0.9119).
  The default prefill chunk is the flat 2048; `vqlab mtp-accept` gained a
  `--prefill-chunk` flag; `VQLAB_PREFILL_CHUNK` still overrides. The width
  shifts a real trunk's prefill numerics, so compare acceptance at one width.

## 0.1.0 — 2026-10-19

First release. VQLab fits size-targeted, data-free vector-quantization
codebooks for large language models on Apple Silicon (MLX), assembles and
bundles the quantized artifacts with their Metal runtime, and scores them
against their bf16 teachers (paired KL on three corpora, perplexity, task
benchmarks) before release. One `vqlab` CLI covers plan, fit, build, bundle,
gate, score, bench and ship; `vqlab gui` is a local page for the same work;
`vqlab mcp` exposes the lab to agents.

Licensed AGPL-3.0-or-later. Model artifacts follow their base models'
licenses.

### Installing and setup
- `pip install vqlab` needs no checkout: the first command creates a lab
  folder and a config, and `vqlab selftest` runs from the installed wheel.
- `vqlab lab config` shows every storage location, where it resolved from and
  its free space; `vqlab lab config set` and the GUI's Storage page change them.
  Nothing assumes a disk layout.
- Dependencies are pinned to the tested ranges (mlx 0.32.x, mlx-lm
  0.31-0.32, knurlogic 0.1.x from 0.1.8).
- `vqlab --version`; `vqlab lab doctor` says when a newer release is out
  (PyPI, asked at most once a day; `VQLAB_OFFLINE=1` skips it).
- `vqlab lab report-bug` fills in a GitHub issue with the versions, chip and
  last failed command (no paths) and prints the link; nothing is sent.

### The GUI (`vqlab gui`)
- Library: published builds and your own, with their measured KL.
- Recipe: pick a model (downloaded for you if it is not on this machine),
  size a build on the published builds' KL curve, and compile it into a
  queue; Qwen3.5/3.6 MoE, Qwen3.8 dense, Qwen3.8-Flash-Next, GLM-5.3-Flash
  and Gemma 4 (26B and E4B) build from the page.
- Jobs: run a queue's preflight, then the build, and follow it.
- An "Update available" note when a newer release is out (click copies the
  upgrade command), and a "Report a bug" link that opens a prefilled issue.

### Families
- Qwen3.5/3.6 MoE (35B, 397B), Qwen3.8 dense, Qwen3.8-Flash-Next,
  GLM-5.3-Flash, Gemma 4, and DeepSeek-V4-Flash (FP4 experts read natively;
  `vqlab teacher-prep` turns the official release into an exact MLX
  teacher).
- Multi-token-prediction draft heads extracted, packed and smoked with the
  build.

### Building artifacts
- `vqlab fit-moe` / `fit-dense` fit codebooks; `vqlab geo-build` refits
  named modules and keeps every other shipped byte; `vqlab mix`,
  `loo-bands`, `minibase` and `reskeleton` build mixed-geometry artifacts.
- vq-skipzero: fully dead VQ rows are dropped on disk and served natively
  (397B: -10.8% disk, -11.1% resident, KL unchanged).
- Every large writer checks free disk first; fits are filed in a fit store
  and reused rather than refit.

### Measuring and release gates
- `vqlab kl-ladder` is the release gate (paired, three corpora, |t|>2);
  `vqlab kl-pair` pairs already-scored builds at zero GPU cost.
- `vqlab decode-timeline`, `prefill-timeline`, `active-bytes`,
  `kernel-truth` and `speed-pair` measure where time and bytes go.
- `vqlab check-release` fails an artifact whose tokenizer does not tokenize
  like its base model's, or whose files name the machine that built it;
  `vqlab publish` refuses the same leaks. Every artifact carries a portable
  build record (`vqlab provenance`).

### Runtime (ships inside each artifact)
- Fused Metal decode and prefill kernels for d2/d4/d8 codebooks
  and multi-token-prediction drafting.

### Running long jobs
- `vqlab queue run` pins the code, holds the GPU lease, runs a small real
  preflight of every step, retries resumable builds and fails loudly;
  `vqlab queue wait` blocks until a queue finishes.
- A step may declare an `env` map, set into its environment before the
  runner's keys (which always win). A preflight inherits the step's env
  unless it sets its own in `preflight.env`.
