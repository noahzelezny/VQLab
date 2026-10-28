# score/ — Score: how much damage does it carry?

## Inputs
An artifact, per-corpus teacher caches, and the house corpora in `referee/`.

## Process
`vqlab kl-ladder` (THE release gate: paired, three corpora at 12288, |t|>2), `kl-snapshots` (a distill run's snapshots on the gate: each scored in place, `kl-ladder --tuned`, the base with the snapshot's params loaded, no export; `--export` keeps artifacts for chosen steps under the write guard; kl-pair against the base, one step x corpus table), `kl-pair` (pairs two already-scored runs, zero GPU; `--split copy` reports positions whose (token, next token) bigram already occurred in the sequence apart from first occurrences, the ids read from the cache the sidecar names), `kl`, `score` (ppl: printed, not gated), `tasks` (lm-eval task benchmarks, layer-streamed), `gen-evals` (greedy thinking-on generation over local GSM8K / HumanEval+ / IFEval files and the house tool-call prompts: per-family score, thinking length, refusal rate), `route-probe` (a top-k MoE student scored with the teacher's recorded expert choices forced at every layer and position, own or teacher weights, beside its normal routing and a must-be-exact replay of its own; per-layer set disagreement; `stream-score --route-record/--route-replay`, `routing.py`), `kernel-truth` (which rounding is closer to an exact float64 reference), `act-stats` (how often each clamp in a family's parity checklist fires on the house corpora; GPU, the family plugin's hook), `runtime-equiv` (one slice through two interpreters: bitwise equal or max |logit diff|; run whenever either env moves).

## Outputs
Per-position arrays and JSON records. kl-ladder resumes from them.

## Rules that bite
- One harness: never compare numbers across scoring paths or batchings.
- One numerics build: every cache, record and per-position sidecar carries `numerics` (mlx, mlx-lm, arch sha, scorer variant; `family/version_stamp.py`). Scoring REFUSES a cache from another build (`--allow-build-mismatch` records the override); `kl-pair` refuses arrays whose sidecars do not prove the same cache and build (`--allow-unverified-pair`).
- Perplexity is deterministic. A noise floor needs a second INDEPENDENT fit.
- The MLX memory limit `memory.guard` sets on every stream_score cell is an INSTRUMENT CHANGE until an A/B says otherwise (AGENTS.md: a memory fix is an instrument change). Each cell's `memory` record says whether a limit was applied (`limit_applied`), and kl-ladder never resumes a cell scored the other way (`kl_ladder.resume_mismatch`, which prints why for every saved cell it rescores), so one ladder never pairs limited with unlimited cells. OWED, one cell twice, on an idle box (`<rung>`, `<cache>`, `<dir>` placeholders):
  `vqlab score stream-score --model <rung> --corpus prose --tokens 12288 --kl-cache <cache> --kl-per-position <dir>/limited__prose.safetensors` then the same with `--force-memory` and `<dir>/unlimited__prose.safetensors`, then `vqlab score kl-pair --per-pos-dir <dir> --arm unlimited --ref limited --corpus prose`. Exactly zero difference closes it; anything else is recorded as a finding before limited and unlimited numbers are compared.
- The KL gate does not exercise the decode kernels (F137, F164). Say which path a number describes.
- Corpora moved here from `src/vqlab/referee/`. Paths recorded before the move resolve through `_layout.legacy_path`.
- `check_pin` lives in `core/artifacts/pin_record.py` (still importable from `gate.pin`); ClampCounter/corpus_ids live in `core/source/clamps.py` (re-exported from `act_stats`). score imports neither gate nor bench.

## Files
- `act_stats.py`: `score act-stats`: how often each clamp in a family's parity list fires
- `code_sandbox.py`: runs model-written Python under a deny-by-default sandbox-exec profile (gen-evals' HumanEval+; refused off macOS)
- `humaneval_plus.py`: HumanEval+ test programs (base + plus inputs, cached canonical outputs, EvalPlus's comparison)
- `gen_evals.py`: `score gen-evals`: GSM8K / HumanEval+ / IFEval / tool-call generation scores through fit/selfgen's generators; a local run is refused before it loads when its generation peak does not fit (core/box/memory.guard, `--force-memory`); REFUSED / exit 75 like score kl; the results JSON carries `provenance.scorer_record` (measured, numerics, code), each dataset file's sha256 and, with `--endpoint`, the server's /v1/models entry; `--tuned RUN[:STEP]` generates from a `fit distill train` snapshot applied in place to the loaded `--model` (distill_export.apply_tuned, as `score kl` / kl-ladder do: LoRA adapters run unmerged, no export written; refused before anything loads for another base's bytes, a run that does not score in place, or `--endpoint`), its tensors priced into the memory guard (`tuned_bytes`) and its spec, step, groups, run.json sha256 and base fingerprint recorded under `tuned` with `"path": "in-place"` (and `"lora": "unmerged"` for adapters). A gen-evals --tuned number is the in-place model's, not the export's: re-run it on the export before a release
- `ifeval_checks.py`: IFEval's verifiable-instruction checkers, strict
- `json_schema.py`: strict validation against the JSON-schema subset tool definitions use (gen-evals' tool calls; stdlib only)
- `kernel_truth.py`: `score kernel-truth`: which dense VQ path is closer to exact float64
- `kernel_truth_moe.py`: `score kernel-truth-moe`: the MoE twin of kernel-truth
- `kl_damage.py`: `score kl`: quantization damage as KL from the model's own bf16 output (`score --per-position` keeps each position's KL and top-1 match; a cache with loss weights is scored over its weighted positions only; a length-bucketed targets split (`fit distill targets --buckets`, e.g. its valid/) is scored bucket by bucket into one pool, its mean weighted by scored positions, each bucket listed under `buckets`, its per-position arrays flat in bucket order (`kl-pair` pairs two such arrays scored on the same split; `kl-pair --split copy` cannot place them: it reads the token ids from one cache's tokens.safetensors, and a bucketed split has one per bucket); `--tuned RUN[:STEP]` scores a distill run's snapshot on its base without exporting it)
- `kl_ladder.py`: `score kl-ladder`: rank rungs by KL against per-corpus teacher caches (the release gate)
- `kl_pair.py`: `score kl-pair`: paired KL between two arms scored in separate runs
- `kl_snapshots.py`: `score kl-snapshots`: a distillation run's snapshots scored in place (or exported, opt-in and write-guarded), kl-laddered and paired against the base's saved arrays, one table, kept with its provenance in `<run>/kl_snapshots_pairs.json`; the base is checked against the run's fingerprint stamp before any cell, `--base` scores the in-place steps on a pin of it, a kl-ladder pause exits 75
- `ppl_resident.py`: resident referee ppl through the runtime the artifact ships (`python -m vqlab.score.ppl_resident`; alloc-sweep scores with it; `scripts/score_ppl_resident.py` is a wrapper)
- `referee/tool_calls.json`: the 30 house tool-call prompts gen-evals scores (ours)
- `referee/score_streaming.py`: `score ppl`: the single-box streaming ppl referee over the house corpora
- `route_probe.py`: `score route-probe`: KL with the teacher's routing forced vs normal, paired, plus per-layer routing disagreement
- `routing.py`: the opt-in routing record/replay hook stream_score installs on top-k sparse-MoE blocks
- `runtime_equiv.py`: `score runtime-equiv`: one model slice through two interpreters, bitwise or not
- `score_tasks_streaming.py`: `score tasks`: layer-streamed task benchmarks for models larger than RAM
- `stream_score.py`: `score stream-score`: the layer-streamed scorer kl-ladder and route-probe run; builds teacher caches. Each cell is memory-guarded (`memory_need`: top level + the largest layer WHOLE (a lazy tensor is still materialised by the forward; with `--stream-ple` the row-gathered PLE tables leave that term, F115) + the KV/recurrent cache of the sequence + the fp32 logits + a `--tuned` snapshot's tensors; `core/box/memory.guard`, pressure checked after every layer, a pause exits 75 and kl-ladder passes it on); `--tuned RUN[:STEP]` loads a distill run's params onto the model
