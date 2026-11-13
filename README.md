# VQLab

**Size-targeted vector-quantized (VQ) builds of large models on Apple Silicon,
with MLX.** Name a byte budget, price the recipe before fitting, fit it
data-free, pack to true bit-width, verify, and serve through stock `mlx-lm`
(DeepSeek-V4 and Qwen3.8-Flash-Next load through Knurlogic's architecture
files). The runtime ships inside the artifact.

Paper: *Data-Free Vector Quantization Beats Affine Quantization at Matched
Bytes Below 5 Bits*, doi:[10.5281/zenodo.22119017](https://doi.org/10.5281/zenodo.22119017)
(the concept DOI: it covers all versions and resolves to the latest; version 5
is [10.5281/zenodo.23147587](https://doi.org/10.5281/zenodo.23147587)).
Artifacts: [TheDrainFlorist](https://huggingface.co/TheDrainFlorist) on
Hugging Face.

## Quick start

```bash
pipx install vqlab      # or: uv tool install vqlab
vqlab gui --open        # the VQ Lab GUI: Library, Recipe, Jobs, Storage
```

The first `vqlab` command sets up `~/VQLab/` (models, scratch,
fits, records) and a config file naming it. To keep models on a bigger drive,
point the lab folder there in the GUI's Storage page or with
`vqlab lab config set lab <big-drive>/VQLab` (files already in the old folder
stay there; move them yourself); any one location can also be set on its own.

## Using vqlab as a library / from an MCP server

`vqlab.api` is the stable surface: one module, every function keyword-only,
returning a dataclass or a dict of JSON types. Read `src/vqlab/api.py` to see
everything vqlab can do; every other module is internal. Long GPU jobs return
a `RunHandle` at once (the lab launcher `vqlab.ops.runs`: allowlist, GPU
lease and exo refusal); cheap work runs in-process. The bundled MCP server
(`vqlab lab mcp`) is itself only an adapter over `vqlab.api`. `import
vqlab.api` loads no mlx. `publish` is deliberately absent: it is a human's
action.

```python
from dataclasses import asdict
from vqlab import api

api.where_is(name="397B")                        # deterministic lookup, a dict
api.artifact_size(path=art)                      # text / +tower / +MTP and bpw, from headers
asdict(api.gate(check="bundle", artifact=art))   # GateResult(ok, status, failures, report)
h = api.score(kind="kl-ladder", opts={"cache": cache, "rung": [ref, art]})
api.run_status(run_id=h.run_id)["status"]        # never blocks; poll
api.kl_pair(per_pos_dir=d, arm="b", ref="a", corpora=["prose", "code", "lit"])
try:
    api.run(command="publish")
except api.ApiError as e:                        # e.code == "NOT_ALLOWED"
    print(e.as_dict())
```

An MCP tool is then `return api.to_json(api.X(**params))`.

## Loading models through vqlab

`import vqlab` has no side effects on other packages. The only names it
answers for outside `vqlab.*` are the eight bare runtime stems a bundle's
runtime text uses (`vq_switch`, `vq_pack`, `vq_dense`, `dense_shim`,
`glm5_shim`, `arch_resolve`, `runtime_profile`, `gated_delta_chunked`),
each the same module object as `vqlab.runtime.<stem>`. To load deepseek_v4 or
qwen4_exp (which stock mlx-lm lacks) or Knurlogic's edited qwen3_5 / gemma4 /
glm5_next, opt in before loading:

```python
import vqlab
vqlab.use_knurlogic_arch()          # mlx_lm.models.<name> -> Knurlogic's vendored archs
from mlx_lm import load
model, tok = load(path, trust_remote_code=True)
```

Every `vqlab` CLI command does this for you; `VQLAB_VENDORED_ARCH=0` turns it
off. Storage locations (scratch, models, teachers, fit store, and `records`
for the findings log, registry, families and queue records) default under the
lab folder (`lab`, `~/VQLab`); set any of them with
`vqlab lab config set KEY PATH`.

## Published models

Every artifact this tool's pipeline has published (23 repos as of 2026-11-10; the
[Hub profile](https://huggingface.co/TheDrainFlorist) is the live list):

| model | family |
|---|---|
| [Qwen3.5-397B-A17B-VQ-2.2bpw](https://huggingface.co/TheDrainFlorist/Qwen3.5-397B-A17B-VQ-2.2bpw) | 397B MoE (d8/K16384) |
| [Qwen3.5-397B-A17B-VQ-2.4bpw](https://huggingface.co/TheDrainFlorist/Qwen3.5-397B-A17B-VQ-2.4bpw) | 397B MoE |
| [Qwen3.5-397B-A17B-VQ-2.6bpw](https://huggingface.co/TheDrainFlorist/Qwen3.5-397B-A17B-VQ-2.6bpw) | 397B MoE |
| [Qwen3.5-397B-A17B-VQ-3.1bpw](https://huggingface.co/TheDrainFlorist/Qwen3.5-397B-A17B-VQ-3.1bpw) | 397B MoE (flagship) |
| [Qwen3.5-397B-A17B-VQ-3.5bpw](https://huggingface.co/TheDrainFlorist/Qwen3.5-397B-A17B-VQ-3.5bpw) | 397B MoE |
| [Qwen3.6-35B-A3B-VQ-3.4bpw](https://huggingface.co/TheDrainFlorist/Qwen3.6-35B-A3B-VQ-3.4bpw) | 35B MoE |
| [Qwen3.6-35B-A3B-VQ-3.8bpw](https://huggingface.co/TheDrainFlorist/Qwen3.6-35B-A3B-VQ-3.8bpw) | 35B MoE |
| [Qwen3.6-35B-A3B-VQ-4.6bpw](https://huggingface.co/TheDrainFlorist/Qwen3.6-35B-A3B-VQ-4.6bpw) | 35B MoE |
| [Qwen3.6-35B-A3B-VQ-5.4bpw](https://huggingface.co/TheDrainFlorist/Qwen3.6-35B-A3B-VQ-5.4bpw) | 35B MoE |
| [Qwen3.8-27B-VQ-3.9bpw](https://huggingface.co/TheDrainFlorist/Qwen3.8-27B-VQ-3.9bpw) | dense 27B |
| [Qwen3.8-27B-VQ-4.5bpw](https://huggingface.co/TheDrainFlorist/Qwen3.8-27B-VQ-4.5bpw) | dense 27B |
| [Qwen3.8-27B-VQ-4.8bpw](https://huggingface.co/TheDrainFlorist/Qwen3.8-27B-VQ-4.8bpw) | dense 27B |
| [Qwen3.8-Flash-Next-VQ-2.1bpw](https://huggingface.co/TheDrainFlorist/Qwen3.8-Flash-Next-VQ-2.1bpw) | Flash-Next MoE (v2, per-layer) |
| [Qwen3.8-Flash-Next-VQ-3.2bpw](https://huggingface.co/TheDrainFlorist/Qwen3.8-Flash-Next-VQ-3.2bpw) | Flash-Next MoE (v2, per-layer) |
| [Qwen3.8-Flash-Next-VQ-4.4bpw](https://huggingface.co/TheDrainFlorist/Qwen3.8-Flash-Next-VQ-4.4bpw) | Flash-Next MoE |
| [Qwen3.8-Flash-Next-VQ-5.5bpw](https://huggingface.co/TheDrainFlorist/Qwen3.8-Flash-Next-VQ-5.5bpw) | Flash-Next MoE |
| [GLM-5.3-Flash-VQ-2.7bpw](https://huggingface.co/TheDrainFlorist/GLM-5.3-Flash-VQ-2.7bpw) | GLM-5.3-Flash MoE |
| [GLM-5.3-Flash-VQ-3.1bpw](https://huggingface.co/TheDrainFlorist/GLM-5.3-Flash-VQ-3.1bpw) | GLM-5.3-Flash MoE |
| [GLM-5.3-Flash-VQ-3.6bpw](https://huggingface.co/TheDrainFlorist/GLM-5.3-Flash-VQ-3.6bpw) | GLM-5.3-Flash MoE |
| [DeepSeek-V4-Flash-VQ-3.2bpw](https://huggingface.co/TheDrainFlorist/DeepSeek-V4-Flash-VQ-3.2bpw) | DeepSeek-V4-Flash MoE |
| [DeepSeek-V4-Flash-Vision-Exp-VQ-3.2bpw](https://huggingface.co/TheDrainFlorist/DeepSeek-V4-Flash-Vision-Exp-VQ-3.2bpw) | DeepSeek-V4-Flash MoE (vision) |
| [gemma-4-26b-a4b-it-VQ-6.2bpw](https://huggingface.co/TheDrainFlorist/gemma-4-26b-a4b-it-VQ-6.2bpw) | gemma MoE * |
| [gemma-4-e4b-it-VQ-PLE](https://huggingface.co/TheDrainFlorist/gemma-4-e4b-it-VQ-PLE) | gemma dense * |

\* Released and usable, but no quality claims are made for the gemma family
anywhere in this repo or the paper: its scoring instrument is
non-deterministic (see "Known scope limits"). All sizes are measured packed bytes; every margin is stated against
a measured seed-noise floor; see [METHODOLOGY.md](https://github.com/noahzelezny/VQLab/blob/master/METHODOLOGY.md) for the
rules that keep these numbers honest.

## Results in one table

Streaming-referee perplexity on the 397B MoE, prose and code corpora.
Sizes are packed bytes on disk.

| build | GiB | prose ppl | code ppl |
|---|---|---|---|
| d8/K16384 | 100.97 | 3.0591 | 2.6728 |
| flat K256 (2.4bpw) | 111.62 | 2.7655 | 2.6383 |
| **flat K512** | **122.31** | **2.5634** | **2.6123** |
| flat K2048 (flagship) | 143.68 | 2.3410 | 2.5963 |
| calibrated 2.6-bit comparator | 120.6 | 3.1843 | 2.6667 |
| calibrated 3.5-bit comparator | 165.6 | 2.3614 | 2.6005 |

- flat K512 beats the calibrated 2.6-bit build by 0.62 prose ppl (24x the
  seed-noise floor) at +1.7 GiB.
- d8/K16384 beats the same comparator while 19.6 GiB smaller. It is the
  ~101 GiB build a 128 GB Mac holds.
- The flagship is 21.9 GiB smaller than the calibrated 3.5-bit build with
  prose better by 3.6x the floor and code a tie.
- 35B MoE d4/K8192: 53.0 mnats KL to bf16 vs the community 4-bit's 78.6,
  a 32% reduction. No size claim for this pair (mismatched vision-tower
  bases).
- Dense 27B d2/K512: beats 4-bit affine by 28% KL at 4-bit-class size. The
  recipe is not an MoE phenomenon.

Where the method ends: wins are measured at 2.0 to 4.5 bpw across three
families, the VQ/affine crossover sits at 4.5 to 6.0 bpw on the dense 27B,
and by 8 bits affine is lossless. Prefill is ~0.5x affine at 35B.

Every margin is quoted against a measured seed-noise floor; the code corpus
is private and the vision-tower size offset is disclosed rather than
restated. The settled results are
[docs/FINDINGS.md](https://github.com/noahzelezny/VQLab/blob/master/docs/FINDINGS.md); the rules are
[METHODOLOGY.md](https://github.com/noahzelezny/VQLab/blob/master/METHODOLOGY.md).

## The differentiating feature: size targeting

Flat rungs leave gaps. VQLab prices an artifact **before fitting it**:

```bash
vqlab plan price --family qwen397b --budget-gib 108
```

Two measured size models back this: the 397B harvest form
(`new = base − 1.87 GiB × shallow_bits_harvested`, 6-for-7 within ±0.4 GiB)
and the dense composition form (`total = codes + scales + carry`, closed to
≤0.003 GiB across three builds and two geometries). Harvesting shallow-layer
K back is ~2x the byte-efficiency of stepping down a flat rung — it buys the
sizes between rungs. It is never free and never beats a flat rung at the flat
rung's own size; the pricer tells you both.

## Pipeline

```
fit → verify (outlier gate) → pack → graft (vision) → release checks
    → smoke-generate through the shipped kernel → score
```

```bash
# Install into a DISPOSABLE venv, never a shared/base interpreter: this
# package ships a model runtime, and which copy of a runtime resolves is a
# real source of wrong conclusions (METHODOLOGY.md §5).
python3 -m venv .venv && . .venv/bin/activate
pip install "vqlab[score]"      # or, from a checkout: pip install -e ".[score,test]"

# Where models, teachers, fits and scratch live: the first command creates
# ~/VQLab. Nothing large belongs on a small system disk; move it once per machine.
vqlab lab config set lab <big-drive>/VQLab
vqlab lab config                    # shows every location and where it came from

vqlab gate selftest        # real pipeline on a tiny synthetic model (<1 min, uses the GPU)

# Commands are grouped by pipeline stage: plan / fit / build / bundle / gate /
# score / bench / ship / lab. `vqlab fit` lists one group, `vqlab --help` all of
# them. The older flat names (`vqlab fit-moe`, `vqlab pack`) still work.

# MoE families (Qwen3.5/3.6-class): fit against an affine skeleton + bf16 source
vqlab fit moe --family qwen3_5 --base <affine-skeleton> --src <bf16> \
    --vq-layers 0-56 --k 256 --dim 4 --out fits/K256
vqlab build pack  --src fits/K256 --out artifacts/K256-packed
vqlab build graft --artifact artifacts/K256-packed --src <bf16>   # vision tower

# Dense families: fit the MLP trio, splice into a quantized base
vqlab fit dense --family qwen3_8_dense --src <bf16> --k 512 --dim 2 \
    --out fits/d2K512
vqlab build dense --family qwen3_8_dense --base <q4-base> \
    --mlp fits/d2K512 --out assembled --dry-run   # then without --dry-run
vqlab build pack-dense --src assembled --out artifacts/d2K512-packed

# Gates — run these before believing anything (see METHODOLOGY.md)
vqlab gate verify --artifact fits/K256 --src <bf16> --family qwen3_5 \
    --outlier 3.0                       # BEFORE any score is believed
vqlab gate check artifacts/K256-packed       # release + bundle gates
vqlab gate smoke artifacts/K256-packed       # generate through the SHIPPED runtime

# Score (referee ppl streams > RAM; KL needs a teacher cache)
vqlab score ppl --model artifacts/K256-packed
vqlab score kl cache --model <bf16> --out-dir caches/family
vqlab score kl score --model artifacts/K256-packed --cache-dir caches/family

vqlab lab manifest write artifacts/K256-packed   # stamp provenance
```

`vqlab --help` lists all commands; `vqlab <cmd> --help` shows each surface.
[REPRODUCING.md](https://github.com/noahzelezny/VQLab/blob/master/REPRODUCING.md) maps every paper table to its commands.

## Per-layer allocation (v2 artifacts)

v2 artifacts carry a measured per-layer geometry instead of one flat rung.
The process is three commands: `plan layer-leverage` ranks layers by the jump in
trajectory damage, `plan alloc-sweep` measures the cost and value curves and
prints the marginal-ppl-per-100MB frontier, `fit geo-build` refits only the
named modules from the bf16 teacher and keeps every other shipped byte.

## MTP speculative decoding

`vqlab ship serve` and `vqlab ship mtp-generate` decode with a multi-token-prediction
head as the drafter. Setup, supported families, and the measured speedups
are in [docs/MTP-USAGE.md](https://github.com/noahzelezny/VQLab/blob/master/docs/MTP-USAGE.md); per-family findings in
[docs/MTP.md](https://github.com/noahzelezny/VQLab/blob/master/docs/MTP.md).

## Requirements

Apple Silicon Mac with RAM sized to the artifact for fit and smoke (scoring
streams and can exceed RAM; the 397B fits used 96 to 128 GB machines).
Python 3.12 or newer, `mlx`, `mlx-lm`, `knurlogic`, `huggingface_hub`, `numpy`,
`safetensors` (pip installs them).

Install into a disposable venv, never a shared interpreter: the package
ships a model runtime, and which copy of a runtime resolves has produced
wrong conclusions before (METHODOLOGY.md §5).

`vqlab gate selftest` runs the real fitter, outlier gate, packer, manifest and
Metal kernels over a small synthetic checkpoint, exercising every gate in
both directions. It uses the GPU; do not run it on a box mid-experiment.
The two stages that need a real checkpoint, generation and scoring, report
as SKIPPED with the reason.

## Scope limits

- MLX/Metal only. Kernel conclusions are Apple Silicon specific.
- Families onboarded: Qwen3.5-397B-A17B, Qwen3.6-35B-A3B, dense Qwen 27B,
  Qwen3.8-Flash-Next, GLM-5.3-Flash, DeepSeek-V4-Flash (FP4 experts read
  natively; `vqlab build teacher-prep` builds the exact teacher). Gemma fitting code ships but no
  quality claims are made for it; its scoring instrument is
  non-deterministic.
- New family: read [docs/ONBOARDING.md](https://github.com/noahzelezny/VQLab/blob/master/docs/ONBOARDING.md) first.

## Where things live

- [CONTEXT.md](https://github.com/noahzelezny/VQLab/blob/master/CONTEXT.md)
  is the map: which command answers which question, and one line per
  package folder. Every folder under `src/vqlab/` (plan, fit, build, bundle,
  gate, score, bench, ship, queue, ops, core, family, ...) carries its own
  `CONTEXT.md` with one line per file, so a folder and file name are
  enough to find anything.
- [src/vqlab/api.py](https://github.com/noahzelezny/VQLab/blob/master/src/vqlab/api.py)
  is the stable library surface: read that one file to see what vqlab can
  do from code. Everything else under `src/vqlab/` is internal and may move.
- `src/vqlab/commands.py` lists every CLI command and the module it runs.
- `docs/` — start at [docs/INDEX.md](https://github.com/noahzelezny/VQLab/blob/master/docs/INDEX.md), which says what each
  doc is for and whether it still holds.
- `families/` — per-family profiles: what the toolkit knows about each
  checkpoint, as data. They come with a checkout, not with `pip install`; a
  pip user writes their own with `vqlab family-profile --teacher <dir>`
  (into `<records>/families`, which every tool reads).
- `research/paper/` — the paper and the scripts that regenerate its tables.
- [docs/FINDINGS.md](https://github.com/noahzelezny/VQLab/blob/master/docs/FINDINGS.md) is the law book: settled laws,
  retracted leads, instrument rules.
- `AGENTS.md` — instructions for coding agents working in this repo.

## Development note

Assembled with AI assistance under the author's direction and review; the
measurements, the artifacts and every published claim are the author's.

## License

Code: GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later,
see [LICENSE](https://github.com/noahzelezny/VQLab/blob/master/LICENSE)). Releases up to and including the 2026-10 GitHub
snapshots were Apache-2.0. For a commercial license (use without the AGPL's
obligations), contact [hello@thedrainflorist.com](mailto:hello@thedrainflorist.com).
Corpus data files carry their own terms
(CC BY-SA for the WikiText prose corpus, public domain for the literary
corpus); see [docs/CORPORA.md](https://github.com/noahzelezny/VQLab/blob/master/docs/CORPORA.md). If you use VQLab or its
artifacts in published work, cite the companion paper.
