# CONTEXT — where do I go?

Routing for humans and agents. `AGENTS.md` covers who we are and the rules;
this file says **which instrument answers your question**. Each stage below
is one job. Read that stage's section, run the command it names, and don't
load the rest of the repo. If your question isn't in this table, grep
`python -m vqlab.cli --help` before you write anything new: rebuilding an
instrument that already exists is this repo's #1 failure mode.

Run commands as `python -m vqlab.cli <cmd>`, or with `PYTHONPATH=src` from the
repo root when vqlab is not installed in the active interpreter.

Commands are grouped by stage: `vqlab <namespace> <cmd>` (`vqlab fit moe`).
`vqlab <namespace>` lists one namespace, `vqlab --help` lists them all, and
`<namespace> <cmd> --help` shows a command's full surface. Every pre-namespace
flat name still works unchanged (`vqlab fit-moe` is `vqlab fit moe`, and queue
files may use either); `vqlab --help` shows each flat alias that differs.

## The stable surface: `vqlab.api`

For code (an MCP server, a notebook, another tool) the public API is ONE
module, `src/vqlab/api.py`: keyword-only functions returning dataclasses or
JSON dicts, never printing or exiting. GPU jobs return a `RunHandle` through
the lab launcher `vqlab.ops.runs` (allowlist, GPU lease, exo refusal; no
`publish`); header reads, records, static gates and paired KL run in-process.
Everything else under `src/vqlab/` is internal and may move. The CLI below is
the same operations for humans and queues. Dependency direction: `vqlab.ops`
(the lab operations) < `vqlab.api` < consumers (`agents/`: our MCP server and
GUI, `cli`). Our MCP server is a thin adapter over `vqlab.api`, exactly as a
developer's own would be.

## Pipeline stages

Stages run in the order listed; each stage is a CLI namespace. Every stage reads an artifact directory or a
teacher, writes a new directory (never in place), and leaves a record.

| # | stage | question it answers | commands |
|---|---|---|---|
| 1 | **plan** | What will it cost? Where should the bits go? What IS this model? | `plan onboard` (sequence a new teacher: profile -> caches -> determinism -> init sweep), `plan family-profile` (headers only: legal (d,K), GiB per bit, module signatures), `plan price`, `plan recipe` (compile a build recipe into a queue file), `plan zero-groups` (code bytes spent on the teacher's near-zero rows; 397B ~10%), `plan layer-leverage` (rank by the traj_rel JUMP), `plan loo-bands` (restore one band to exact per hybrid, score in the assembled network: the damage map), `plan alloc-sweep`, `plan probe-init`, `plan preflight-ram`, `plan preflight-disk`, `plan mtp-probe` / `plan mtp-probe35` |
| 2 | **fit** | teacher weights -> codebooks + codes | `fit fits` (find / reuse stored fits FIRST), `fit moe`, `fit dense`, `fit ple`, `fit geo-build` (refit named modules, keep the rest), `fit additive` (two small codebooks expanded to one ordinary K1*K2 fit: a KL test with no new kernel), `fit reselect` (re-pick codes under a self-generated activation Gram, codebook fixed; F67-F78, re-test under the KL gate), `fit distill generate|targets|train|export` (generate: any build answers a prompt file; targets: the teacher's top-k over that text or its own generations; train: tune codebooks/scales, +affine attention, +norms against that output KL, codes and geometry frozen, the result loads under the same runtime), `fit dspark data|train|eval` (a DSpark block drafter for a qwen3_5_moe trunk on its own Chuck calls: online trunk targets, snapshots in the mtp-dspark-init sidecar layout, held-out greedy acceptance), `fit mtp-tune` (tune an MTP head against its own trunk on those rows: a packed head's affine scales and biases, or an unpacked head's weights with a packed copy of each snapshot), `fit pipeline-check` (a distill step split across two processes or boxes equals the step whole; the pipeline-parallel path for models too big for one box), `fit stream-check` (a distill step with one decoder layer paged from disk at a time equals the step in memory; the layer-streamed path for models larger than RAM), `fit refine` (graduated refinement stages on a frozen VQ base: weight error on a sample; `fit refine write` writes them for a real artifact as a sidecar the runtime serves and kl-ladder scores), `fit harvest-parts`, `fit lowrank-probe` (how much of the VQ weight residual a rank-r fp or binary correction removes, CPU, before any kernel) |
| 3 | **build** (`build/`) | codes -> an artifact that loads | `build pack`, `build pack-dense`, `build pack-ple`, `build splice-ple`, `build ple-swap`, `build unpack-dense`, `build reskeleton`, `build slice` (a small REAL slice of any teacher, e.g. `--layers 0-3`: preflight a new writer on it before the full run), `build minibase` (a band's shards as a fit base) and `build mix` (per-layer-band sources -> one artifact, shard by shard), `build stream-convert`, `build teacher-prep` (an official release -> an exact teacher in one command: relabel + `build sanitize-stream`, one layer at a time), `build dense`, `build graft`, `build graft-extras` (DeepSeek Vision-Exp tower + image routing from the release), `build mtp-extract` / `build mtp-pack` / `build mtp-graft`, `build mtp-head-ds4`, `build mtp-head-mistral5` (DeepSeek-V4-Flash's head), `build mtp-dspark-init` (a DSpark block-drafter sidecar warm-started from the MTP head), `build mtp-arms` (pinned per-head arms for `bench speed-pair-knurlogic --draft`) |
| 4 | **bundle** | Ship the runtime inside the artifact | `bundle moe` (MoE), `bundle dense`, `bundle patch-arch`, `bundle vision-layout` |
| 5 | **gate** | Is it loadable, correct, and releasable? | `gate check`, `gate check-release`, `gate knurlogic-link` (a scratch build loadable by name through Knurlogic, one symlink, for `check-release --knurlogic-smoke`), `gate check-bundle`, `gate bundle-accept`, `gate verify`, `gate smoke`, `gate vision-smoke`, `gate check-comparator`, `gate parity` (a family's checklist of reference-inference behaviours, each with its test; F195), `gate selftest`, `gate validate` (overnight queue), `gate pin` (freeze + smoke a copy before measuring), `gate mtp-smoke-head`, `gate spelling` (US spelling in released text) |
| 6 | **score** | How much damage does it carry? | `score kl-ladder` (the release gate), `score kl-pair` (pair two runs after the fact, zero GPU), `score agreement` (two models' teacher-forced top-1 agreement and accepted run lengths by span: the speculative-draft bar), `score kl-snapshots` (a distill run's snapshots on the gate, one table), `score kl`, `score ppl` (ppl, printed, not gated), `score stream-score` (the layer-streamed scorer kl-ladder runs; also builds teacher caches), `score tasks` (task benchmarks), `score gen-evals` (GSM8K / HumanEval+ / IFEval / tool-call generation scores from local files), `score kernel-truth`, `score kernel-truth-moe`, `score act-stats` (how often each clamp in a family's parity checklist fires on the house corpora), `score route-probe` (MoE KL with the teacher's expert choices forced: do routing flips own the damage?), `score runtime-equiv` (two interpreters, same slice: bitwise or not), `score validate-scorer` (house rule 5: a streamed scorer against the model's own chunked forward on a resident artifact, recorded) |
| 7 | **bench** | How fast is it, and where does the time go? | `bench decode-timeline`, `bench prefill-timeline`, `bench decode-ladder`, `bench active-bytes`, `bench stage-bandwidth` (GB/s per decode stage, time above the roofline), `bench serve-timeline` (a Knurlogic-served request, partitioned), `bench gpu-capture` (one decode step as an Xcode GPU trace: per-kernel counters), `bench lut-bench` (decode expert kernel with the codebook read rewritten: what a free or structured LUT would buy), `bench gdn-chunk-truth` (gated-delta scan paths vs a float64 reference, plus scan-alone timing), `bench prefill-bench`, `bench coverage`, `bench host-attrib`, `bench hc-micro`, `bench mtp-bench`, `bench mtp-accept`, `bench speed-pair` (two arms, fresh process each, ratio), `bench speed-pair-knurlogic` (same, served by Knurlogic: one Mac or a pipeline split) |
| 8 | **ship** | Publish or serve it | `ship publish` (a human action), `ship serve`, `ship mtp-generate`, `ship release-prep`, `ship size`, `ship card`, `ship card-tables` |
| - | **lab** | The lab itself (not a pipeline stage) | `lab doctor`, `lab report-bug`, `lab thermal-guard`, `lab config`, `lab runs`, `lab provenance`, `lab manifest`, `lab registry`, `lab scratch`, `lab queue`, `lab reserve`, `lab mcp`, `lab gui`, `lab scan` |

A namespace is where a command is FOUND; its code sits in the folder of the
layer it belongs to (`commands.py` names the module). The ones that differ:
`plan onboard`, `lab doctor` / `config` / `scratch` / `mcp` / `gui` are in
`agents/`; `plan loo-bands` in `build/`; `build mtp-arms` in `bench/`;
`gate validate`, `lab queue` / `reserve` in `queue/`; `gate selftest` is
`selftest/`; `lab runs` / `provenance` / `manifest` / `registry` are in
`records/`; the `sz-*` commands are in `skipzero/`.

Skip-zero, `src/vqlab/skipzero/` (a shipped format since 2026-09-29, served natively by the runtime): `build sz-pack` / `gate sz-check` / `build sz-resident` / `gate sz-bitexact` (vq-skipzero: fully-dead VQ rows dropped on disk; 397B -10.8% disk / -11.1% resident at identical KL; docs/SKIPZERO.md).

Around the pipeline (`ship`, and `lab` for the lab itself): `ship release-prep` (sizes, junk, provenance, gate, Hub diff, then the exact `ship publish` line), `ship size` (text / +tower / +MTP, the card's three numbers, then the whole-model and VQ-surface bpw; `--name-check` holds the name's bpw to it), `ship card` (the whole model card from config + KL JSON + build record; refuses numbers that are not this artifact's), `ship card-tables` (the card's KL table from the scorer's JSON), `lab doctor` (interpreter, mlx builds, storage, token, and whether a newer vqlab is out: run it first on a new machine), `lab report-bug` (a GitHub issue filled in with versions, chip and the last failed command, no paths; prints the link, `--open` opens it, nothing is sent), `lab thermal-guard` (SIGSTOPs this user's GPU vqlab jobs, and this checkout's pytest runs unless `--no-test-runners`, while the die is at or above `[thermal] hot_c`; never `bench` commands or `ship serve`; SIGCONTs them at `cool_c` or after `max_pause_s`; what it stopped is listed on disk first and resumed on the next start if it dies mid-pause, or by hand with the `kill -CONT` line it logs; one guard per machine; for jobs without the step watchdog's in-process pause), `lab config` (where vqlab reads and writes, with free space; `--sizes` adds each scratch folder's size; `lab config set KEY PATH [--create]` validates and writes one key; `lab config init` walks a new machine through every key; `records` holds the findings log, registry, families, research notes and queue records), `lab scratch` (`lab scratch reclaimable`: unpacked dirs whose verified pack exists, with sizes and the rm lines; never deletes), `lab queue` (run a list of steps from pinned code under the GPU lease; `--preflight` first; `status` shows an ETA from the data; `--on BOX` checks paths read on that box first), `lab reserve` (who has a box until when; `lab queue run` refuses a box reserved for someone else), `lab mcp` (the lab over MCP for agents), `lab gui` (the VQ Lab GUI: Library, Recipe, Jobs, Downloads, Storage; Storage edits locations through the same code as `lab config set` and shows the reclaimable rm lines, never deletes), `lab scan` (models already on this machine: Hugging Face cache, LM Studio, exo, Ollama; the GUI rescans at launch).

## Records: nothing happens without one

| record | where | what | read with |
|---|---|---|---|
| **run log** | `~/.vqlab/runs.jsonl` (per user, every `vqlab` call) | argv, commit, dirty files, library versions, exit code, duration | `vqlab lab runs` |
| **score stamp** | the `measured` block in every scorer's output | which artifact a number is OF: build-record id, pin, runtime md5/mtime, byte fingerprint, run id | read the score's JSON |
| **build record** | `<artifact>/vqlab_provenance.json` | how these bytes were made: fitter settings, inputs + lineage, per-module origin, runtime profile, hashes | `vqlab lab provenance <artifact>` |
| **tamper stamp** | `manifests/` (outside the artifact) | were the shard bytes rewritten? (for artifacts built before build records existed) | `vqlab lab manifest check` |
| **fit store** | `<store>/fits/<family>/<teacher>/L<layer>/<proj>/d<D>-K<K>/<fit_id>` + `index.jsonl` (a configured root; `$VQLAB_FIT_STORE`) | every fitted module with its recipe; fitters file into it, `fit geo-build --pool` reuses from it (recipe must match) | `vqlab fit fits list / stats / census / retag` |
| **artifact registry** | `registry/artifacts.jsonl`, `registry/hub.jsonl` (in git) | every artifact from provable facts (runtime, geometry, size, fingerprint, record id); latest Hub comparison | `vqlab lab registry list / hub` |
| **queues** | `~/.vqlab/queues/<stamp>-<name>/` | each step's cmd, stdout, stderr, verdict; the pinned commit | `vqlab lab queue status / list` |
| **box reservations** | `<scratch>/vqlab-reservations.json` (shared storage; `$VQLAB_RESERVATIONS`; local fallback `~/.vqlab/reservations.json`) | who has each box until when, and why | `vqlab lab reserve --list`, MCP `gpu_state` |
| **family data** | `families/<family>/` | `entry.json` (how to read the tensors, no code change) and `teachers/<teacher>/{profile,onboard,teacher_caches}.json` | `vqlab plan family-profile`, `vqlab plan onboard`, MCP `where_is` |
| **findings** | `lab/FINDINGS-LOG.md` (private; `$VQLAB_FINDINGS_LOG`) | every measured result, F-numbered | MCP `findings_tail`; reserve a number with `next_f_number reserve=true` |

Design: `docs/PROVENANCE.md`.

## Reference (stable across runs: read it, treat it as constraints)

- `AGENTS.md`: the lab's rules and the authority order when sources disagree
- `docs/FINDINGS.md`: the law book (settled laws, retracted leads, instrument rules, Metal rules)
- `docs/INDEX.md`: what every doc is for, and whether it still holds
- `docs/ONBOARDING.md`: the mechanical pass to run before fitting a new family
- `METHODOLOGY.md`: read it before publishing any number

## The paper

- `research/CONTEXT.md`: the paper's source and the scripts that regenerate its tables.

## Code layout (`src/vqlab/`)

Every package folder has a `CONTEXT.md` contract (Inputs / Process /
Outputs / Rules that bite, then a `Files` list: one line per module). Read
the one for your folder and skip the rest. `tests/test_context_docs.py`
keeps those lists complete; `tests/test_layering.py` enforces the import
direction (a package imports only from the rows ABOVE it here).

```
src/vqlab/
  util/         stdlib-only helpers: hashing, clock, log, fs. Import from here; never write a private _sha/_log/_now
  vqlab/config.py     machine-local storage locations (scratch, models, teachers, fit store, records), from env then ~/.config/vqlab/config.toml
  vqlab/commands.py   THE command registry (pure data): name, module, stage, mcp, gpu, help; the CLI, MCP allowlist and queue all read it
  runtime/      SHIPPED code, spliced verbatim into every model.py (the one hard boundary)
  core/         shared libraries every stage may use, in three groups: artifacts/ (layout, size, code packing rule, pin record, stamp fields, Hub diff), source/ (source loaders, fit store), box/ (GPU lease, exo, Knurlogic client and arch finder); imports nothing from family/
  records/      run log, build records (provenance), score stamps, artifact registry, tamper manifest, step verdicts
  family/       the family registry, family-aware loading, version stamps, and one plugin file per model family
  mtp/          the MTP speculative-decoding LIBRARY (vqlab.mtp); its tools live in the stage folders
  plan/  fit/  skipzero/    what to build, the fitters, the vq-skipzero tools
  build/        codes -> an artifact that loads (pack, splice, convert, graft, mix, draft heads)
  bundle/       put the runtime inside the artifact (model.py)
  gate/  score/ pass/fail gates; KL / ppl / task scoring
  bench/        speed, and where the time goes
  ship/         publish (a human action), serve, the model card, `size`
  queue/        the job queue (`lab queue`, `lab reserve`, `gate validate`): launches commands BY NAME from pinned code; never a bare `queue` (stdlib)
  ops/          the lab operations on THIS box, below vqlab.api: runs + supervisor, storage, docs, box, queues, findings; one error type, LabError
  vqlab/api.py        THE stable library surface (over ops/ and the stages); read this one file to see what vqlab can do
  agents/       consumers of the api: the MCP server (agents/mcp/), the read-only GUI, doctor / config / scratch / onboard
  selftest/     `gate selftest`: the real pipeline on a tiny synthetic model, one module per stage it checks
  vqlab/cli.py        dispatcher: argv -> commands.py -> runpy.run_module (python -m vqlab.cli <cmd>)
  vqlab/_layout.py    PERMANENT: the names shipped text depends on (runtime stems, archived queue names) + find() / runtime_file() / corpus()
```

Import modules by their canonical dotted name (`from vqlab.runtime import
vq_pack`). The spellings shipped text depends on (`vqlab.vq_switch`, bare
`vq_pack`, `vqlab.vq_397b_codes`) resolve through `_layout.PERMANENT` to the
SAME module object. **`runtime/` is the one hard
boundary**: editing it changes what `gate check-bundle` compares every
published artifact against.
