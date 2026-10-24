# records/ — Records: nothing happens without one

## Inputs
Any vqlab invocation or build.

## Process
`runlog.py` (every `vqlab <cmd>` -> `config.run_log()`, `<records>/runs.jsonl`, read with `vqlab runs`), `provenance.py` (the build record in each artifact, read with `vqlab provenance`), `artifact_manifest.py` (tamper stamp for older artifacts), `registry.py` (`vqlab registry`: every artifact from provable facts + Hub drift, into `<records>/registry/*.jsonl` (vqlab.config.registry_dir)), `step_verdict.py` (the one rule for whether a queue step failed). `provenance.scorer_record(model_dir, build)` is the block every scorer (score kl, stream_score so kl-ladder, gen-evals, kl-snapshots) merges into its output: `measured()` (the artifact), `numerics` (the build, with mlx / mlx-lm versions) and `code` (vqlab commit); `provenance.records()` is an artifact's build records oldest first plus its recipe record (the card's lineage). The model card moved to `ship/`, `size` to `ship/size.py` (its index check to `core/artifacts/artifact_size.py`), `scratch` to `agents/scratch.py` (untangle step 11).

## Outputs
JSONL run log (per user), `vqlab_provenance.json` (per artifact), `registry/artifacts.jsonl` + `registry/hub.jsonl` (in git), a `measured` block in every score.

## Rules that bite
- A build tool writes its record LAST, into its own new output dir.
- The run log never breaks a run: logging errors are swallowed.
- Design and rollout: `docs/PROVENANCE.md`.
- (`scratch` now lives in agents/.) Deletion is a human's action: `scratch reclaimable` only PRINTS `rm` lines, and a dir is listed only when the packed record links it by provenance id and shard fingerprint and nothing symlinks into it.

## Files
- `artifact_manifest.py`: `lab manifest`: tamper stamp, written outside the artifact
- `provenance.py`: `lab provenance`: the build record an artifact carries; `code_state()`
- `registry.py`: `lab registry`: one queryable index of every artifact, and Hub drift
- `scores.py`: the scores index (`<records>/registry/scores.jsonl`): one line per KL cell `kl-ladder` measures, naming the artifact (shard fingerprint + runtime) and the instrument (cache, corpus, tokens, chunk); the GUI Library reads `latest()`
- `runlog.py`: `lab runs`: one JSONL line when any `vqlab <cmd>` starts, one when it ends
- `step_verdict.py`: did a queue step succeed? one rule, for every runner (exit 75 = paused for memory, not failed)
