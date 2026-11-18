"""`fit distill export`: a run's tuned params as a NEW artifact.

The params (distill_train.tuned_params: final, or the snapshot or committed
checkpoint at --step) are cast to their storage dtypes and written beside
the base's other files (core.artifacts.write_with_tensors), with a build
record naming the calibration and the groups. Codes, geometry and runtime
are the base's.

MATERIALIZED. A run that trained a probe group (`vq-offsets`,
`codebooks-per-expert`: parameters the VQ format and its kernels do not
carry) is written as plain weights instead: every VQ module becomes
`<module>.weight`, the training graph's own decode (`vq_train.decode_weight`,
scales*codebook[codes] + offset, each expert's own codebook) cast to the
model's dtype, one `model-materialized-LNNN.safetensors` per layer, its config
entry dropped, so the arch's own (Switch)Linear runs it and scoring needs
no kernel. `--init` writes the run's step-0 params the same way: the
reference a trained arm pairs against, so both sides share one harness
(the plain path is not the VQ kernels' numerics).

CODE SWITCHING. A run that trained `vq-latent` writes no latent: each
module's codes are the nearest-codebook assignment of its final latent
under its final scales and codebook (`vq_train.nearest_codes`, the
training graph's own re-assignment), stored as the base stores codes
(packed by `runtime/vq_pack` at the base's pack_bits, else its dtype), so
the result is an ordinary VQ artifact on the base's runtime. A dense
module's latent is [out, in], a switch module's [E, out, in] (its codes
packed per expert, `vq_pack` over [E, out, nsub], as fit-moe packs them).
A snapshot, best or final already keeps each latent as those codes
(`<module>.codes`, vq_train.latents_as_codes); they pass through. Only a
retained checkpoint (`export --step` without a snapshot) carries latents.

LORA. A run that trained LoRA adapters is MERGED (`merge_lora`): each
adapted module's weight becomes W + (alpha/r) B A, computed in fp32 on the
weight the base computes with (`dense_weight`: a plain weight as stored, an
affine one dequantized, a VQ one decoded). A plain module keeps its dtype;
an affine or VQ module cannot hold the sum in its format, so it is written
DEQUANTIZED in the model's dtype and its quantization / VQ config entry is
dropped (re-quantizing the merged model is a separate build, never done
here: it is a new rung to fit and gate). One `model-merged-LNNN.safetensors`
per layer, a layer at a time. The build record's `lora` block names the
rank, alpha and every merged module with its kind and `retained` fraction.
MERGED IS NOT UNMERGED. The merged weight is rounded to 16 bits (an update
under half an ulp of W vanishes: `retained`), and a quantized module leaves
its quantized forward for a plain bf16 GEMM, so the export computes a
different function from the snapshot `--tuned` scores (unmerged, by
wrapping the scorer's model, `apply_tuned`). A `--tuned` number does not
transfer: gate a merged export with its own kl-ladder.

STAGE ALPHA. A `stage-alpha` run (vq_train) trained one `stage_alpha`
per staged module, a factor on each refinement stage's output, never an
artifact tensor (`stage_tensors`). Scalar ([S]) factors are REFOLDED:
stage k's stored codebook alpha_k * C becomes (codebook * factor_k) in its
own dtype, so the export is an ordinary staged artifact on the base's
runtime and an untrained factor (1.0) writes the base's bytes; a factor
closer to 1 than the codebook dtype's resolution writes them too. Row
factors ([S, E, out]) are STORED: {p}.stage{k}.row_alpha in fp32 (times
any row alpha the base already carries), added to unit (p, k)'s book shard
(refine_write.BOOKS_SHARD, beside its codebook), with the module's
`vq_stages` entry marked `row_alpha` (runtime/vq_stage.py ROW ALPHA); the
base must be bundled with the current vq_stage.py, which serves it. Either
way only the units' small book shards are rewritten, never their codes,
and the export logs how many stored entries differ from the base's (the
"nothing differs" refusal reads the stored tensors, not the fp32 masters).
Such a run is scored from its export, not in place.

INIT-FROM. A run started from another run's params (`train --init-from`,
`start_from`) keeps whole trained values in its snapshots, best and final,
never a delta from its start, so export and `--tuned` apply them exactly as
any run's; its init.safetensors (and so the build record's rel_delta, and
a materialized `--init` export) is the source's values, not the base's.

WHOLE OR NOT AT ALL. The artifact is built in `<out>.partial` and renamed
to `<out>` only after its build record is written: a reader never finds a
dir without one, and a rerun after a kill removes the stale partial and
starts over (an export is minutes of CPU, not worth resuming).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten

from vqlab import config
from vqlab.core.artifacts.artifact import (
    Artifact,
    StoredLinear,
    layer_of,
    read_header,
    text_config,
    write_config,
    write_index,
    write_rewritten,
    write_with_tensors,
)
from vqlab.fit import distill_train, refine_write, stream_train, targets, vq_train
from vqlab.fit.vq_train import DistillError
from vqlab.records import provenance
from vqlab.util.fs import building, read_json

log = logging.getLogger(__name__)

# a VQ module's stored tensors, which a materialized artifact drops
VQ_TENSORS = ("codes", "codebook", "vq_scales")
# what a materialized artifact keeps its decoded weights in, one file per
# layer: mlx-lm loads only `model*.safetensors`, whatever the index says
MATERIALIZED = "model-materialized-L{:03d}.safetensors"
# ...and a LoRA export its merged weights
MERGED = "model-merged-L{:03d}.safetensors"
# a merged module keeping less than this fraction of its update (after the
# base dtype's rounding) is warned about (merge_lora)
RETAINED_WARN = 0.5


def checkpointer(run: Path) -> distill_train.Checkpointer:
    """The read-only checkpointer that recorded `run` (by its run record)."""
    rec = read_json(Path(run) / distill_train.RUN_JSON)
    if rec.get("config", {}).get("stream") == "disk":
        return stream_train.PageCheckpointer(run)
    return distill_train.WholeCheckpointer(run)


def _groups(rec: dict) -> set[str]:
    return set(rec.get("config", {}).get("groups", []))


def materialized(rec: dict) -> bool:
    """Whether a run (its run.json record) exports MATERIALIZED: it trained a
    probe group (module docstring)."""
    return bool(_groups(rec) & {g.value for g in vq_train.PROBE_GROUPS})


def lora_run(rec: dict) -> bool:
    """Whether a run (its run.json record) trained LoRA adapters."""
    return bool(rec.get("config", {}).get("lora_rank"))


def lora_scale(rec: dict) -> float:
    """A LoRA run's update multiplier, alpha / r."""
    return vq_train.lora_scale(rec["config"]["lora_rank"], rec["config"]["lora_alpha"])


def scores_in_place(rec: dict) -> bool:
    """Whether a run's params can be scored loaded onto its base
    (`apply_tuned`): its export is the base's own tensors re-valued, not
    materialized weights or re-chosen vq-latent codes. A LoRA run is: its
    adapters run unmerged beside the base's own forward. That is NOT what
    its merged export computes (weight rounding, and a quantized module's
    plain bf16 path; module docstring), so the export is gated on its own."""
    return not materialized(rec) and not _groups(rec) & {
        vq_train.Group.VQ_LATENT.value, vq_train.Group.STAGE_ALPHA.value}


def export_write_bytes(run: Path, base: Path | None = None) -> int:
    """Bytes one `export` of `run` writes: every base shard it rewrites
    whole (the ones holding a tuned tensor; materialized, the ones holding a
    VQ tensor; stage-alpha, every unit's book shard) plus, materialized,
    every VQ module's dense weight in the model's dtype, and a stage-alpha
    row run's new row alphas (their data; a shard header grows by under a
    KiB). Its other shards are symlinks and cost nothing."""
    rec = read_json(Path(run) / distill_train.RUN_JSON)
    base = Artifact.open(base or rec["artifact"])
    dense = 0
    if materialized(rec):
        mods = base.map("vq_modules")
        keys = {f"{m}.{t}" for m in mods for t in VQ_TENSORS}
        dense = sum(e.get("experts", 1) * e["out"] * e["in"] for e in mods.values()) \
            * _model_dtype(base).size
    elif lora_run(rec):
        # every adapted module's stored tensors are dropped, its merged weight
        # written whole (at most the model dtype's size)
        mods = lora_modules(rec["dtypes"])
        keys = {k for m in mods for k in base.modules.get(m, [])} | set(rec["dtypes"])
        shapes = [lin.shape if (lin := base.linear(m)) else (0, 0, 0) for m in mods]
        dense = sum(max(e, 1) * o * i for e, o, i in shapes) * _model_dtype(base).size
    else:
        # a vq-latent's export writes its module's codes, a stage factor the
        # book shard of every one of its module's units (codebook, row alpha)
        # (plus, a row run, each unit's new fp32 [E, out] row alpha)
        staged = base.config.get("vq_stages", {}).get("modules", {})
        row = rec["config"].get("stage_alpha") == "row"
        keys = set()
        for k in rec["dtypes"]:
            m, t = k.rsplit(".", 1)
            if t != vq_train.STAGE_ALPHA:
                keys.add(f"{m}.codes" if t == vq_train.LATENT else k)
                continue
            e = base.map("vq_modules")[m]
            for s in range(int(staged[m]["stages"])):
                keys.add(refine_write.stage_key(m, s, refine_write.CODEBOOK))
                if row and refine_write.stage_key(m, s, refine_write.ROW_ALPHA) not in base.index:
                    dense += int(e["experts"]) * int(e["out"]) * mx.float32.size
    shards = {base.index[k] for k in keys if k in base.index}
    return sum(Path(base.shard_path(f)).stat().st_size for f in shards) + dense


def check_export_writes(run: Path, n: int, max_gb: float, allow: bool, advice: str,
                        base: Path | None = None) -> dict:
    """The write guard (distill_train.check_writes) on `n` exports of
    `run`, each priced by export_write_bytes -> its record. `advice` says
    how the caller writes fewer."""
    each = export_write_bytes(run, base) if n else 0
    return distill_train.check_writes(
        {"exports": n, "export_bytes": each, "total_bytes": n * each}, max_gb, allow,
        detail=f"{n} export(s) of {each / 1e9:,.1f} GB", advice=advice)


def trained_on(model_dir: Path, rec: dict, run: Path) -> bool:
    """Whether `model_dir` holds the bytes run `run` (its run.json `rec`)
    trained on, checked in the run's own stamp format. A run stamped v1
    keeps that format for life (distill_train.check_run_record never
    restamps it), and v1 is blind past each shard's head, so the weaker
    check is logged."""
    stamp = rec["artifact_fingerprint"]
    if provenance.fingerprint_version(stamp) == 1:
        log.warning("%s: identity is a v1 shard fingerprint (size + head MiB only): a "
                    "same-size rewrite past the head would pass this check", run)
    return provenance.fingerprint_matches(model_dir, stamp)


def check_tuned(model_dir: Path, run: Path) -> dict:
    """Whether run `run` can be applied in place to `model_dir` (apply_tuned)
    -> its run record; raises DistillError for a run whose export is not the
    base's own tensors re-valued, or a `model_dir` that does not hold the
    bytes it trained on. Reads no model, so a scorer refuses before it loads."""
    run = Path(run)
    if not (run / distill_train.RUN_JSON).exists():
        raise DistillError(f"{run} holds no run record ({distill_train.RUN_JSON})")
    rec = read_json(run / distill_train.RUN_JSON)
    if not scores_in_place(rec):
        raise DistillError(f"{run} trained {sorted(_groups(rec))}: its export is not the "
                           f"base's own tensors re-valued; export it and score the export")
    if not trained_on(model_dir, rec, run):
        raise DistillError(f"{model_dir} does not hold the bytes {run} trained on "
                           f"({rec['artifact']}, as it was)")
    return rec


def apply_tuned(model, model_dir: Path, run: Path, step: int) -> dict:
    """A run's params at `step` (0: final) loaded onto `model`, the run's
    own base loaded from `model_dir`, cast to their storage dtypes exactly
    as `export` writes them: scoring a snapshot this way scores what its
    export would hold without writing the artifact. The base is known by
    its bytes (provenance.fingerprint_matches), not its path, so a `vqlab
    pin` of it is measured too. Refuses other bytes, and runs whose export
    is not the base's own tensors (probe groups, vq-latent codes) -> what
    was applied, for the record: the run, its step, the tensor count and
    the run's identity (its groups, the sha256 of its run record, the
    base's fingerprint it trained on), so a score of a snapshot names the
    run it measured after the run dir is gone."""
    run = Path(run)
    rec, dtypes = prepare_tuned(model, model_dir, run)
    params = distill_train.tuned_params(run, step, checkpointer(run))
    model.update(tree_unflatten(list(distill_train.storage_cast(params, dtypes).items())))
    return tuned_record(rec, run, step, len(params))


def prepare_tuned(model, model_dir: Path, run: Path) -> tuple[dict, dict]:
    """`model` (loaded from `model_dir`) made ready to take `run`'s params:
    the run checked (check_tuned) and, for a LoRA run, its adapters added
    at their initial (zero-update) values -> (run record, storage dtype per
    trainable key). Done once per model: every step's params then load
    with a plain update (apply_tuned, fit distill eval)."""
    rec = check_tuned(model_dir, Path(run))
    if lora_run(rec):
        cfg = rec["config"]
        vq_train.add_lora(model, frozenset(map(vq_train.Group, cfg["groups"])),
                          cfg["lora_rank"], cfg["lora_alpha"], cfg.get("seed", 0),
                          cfg.get("lora_rank_experts", 0))
    return rec, {k: getattr(mx, v) for k, v in rec["dtypes"].items()}


def tuned_record(rec: dict, run: Path, step: int, n_tensors: int) -> dict:
    """What applying `run`'s params at `step` measured, for a score's record
    (apply_tuned's return)."""
    return {"run": str(Path(run).resolve()), "step": step, "tensors": n_tensors,
            "groups": sorted(_groups(rec)),
            "run_identity": run_identity(rec),
            "artifact_fingerprint": rec["artifact_fingerprint"]}


def parse_tuned_spec(spec: str) -> tuple[Path, int]:
    """A scorer's `--tuned RUN[:STEP]` -> (run, step; 0: final). The one
    parser for every scorer that takes it (score kl, stream_score, so
    kl-ladder, and score gen-evals)."""
    run, _, step = spec.partition(":")
    return Path(run), int(step or 0)


def apply_tuned_spec(model, model_dir: Path, spec: str | None) -> dict | None:
    """`--tuned RUN[:STEP]` applied with `apply_tuned` -> what was applied,
    or None without a spec."""
    if not spec:
        return None
    run, step = parse_tuned_spec(spec)
    return apply_tuned(model, Path(model_dir), run, step)


def check_tuned_spec(model_dir: Path, spec: str | None, endpoint: str | None = None
                     ) -> dict | None:
    """Refuse `--tuned RUN[:STEP]` before anything loads: with `endpoint`
    (a served model cannot take params), or a run `check_tuned` refuses ->
    the run's identity for a record (the run resolved, its step and
    run_identity; not the spec's spelling), or None without a spec. The one check
    for every command that takes --tuned (score gen-evals, fit distill
    generate)."""
    if not spec:
        return None
    if endpoint:
        raise DistillError("--tuned applies a run's params to a LOADED --model; a served "
                           "model (--endpoint) cannot take them")
    run, step = parse_tuned_spec(spec)
    rec = check_tuned(model_dir, run)
    return {"run": str(run.resolve()), "step": step, "run_identity": run_identity(rec)}


def run_identity(rec: dict) -> str:
    """A run record's sha256 without what a resume restamps (the code and
    versions that last ran it, and the `restamped` history;
    distill_train.check_run_record), so a resumed run keeps its identity."""
    kept = {k: v for k, v in rec.items()
            if k not in (*distill_train.RESTAMPED, "restamped")}
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()


def applied_tuned(model, model_dir: Path, spec: str | None) -> dict | None:
    """`apply_tuned_spec` on a loaded `model` -> the record of what was
    measured: the spec, what was applied, and that it is the in-place model
    (adapters unmerged), not the export a release re-runs on; None without
    a spec."""
    tuned = apply_tuned_spec(model, model_dir, spec)
    if tuned is None:
        return None
    lora = {g.value for g in vq_train.LORA_GROUPS} & set(tuned.get("groups", []))
    return {"spec": spec, **tuned, "path": "in-place",
            **({"lora": "unmerged"} if lora else {})}


LORA_SHAPE = ("lora_rank", "lora_alpha", "lora_rank_experts")   # what an adapter's values mean


def params_sha256(params: dict[str, mx.array]) -> str:
    """A content hash of `params` (fp32 masters: key, shape and bytes, in key
    order): the identity of the values a run starts from."""
    h = hashlib.sha256()
    for k in sorted(params):
        v = params[k].astype(mx.float32)
        h.update(f"{k}:{tuple(v.shape)}\n".encode())
        h.update(memoryview(np.array(v)).tobytes())
    return h.hexdigest()


def start_from(spec: str, artifact: Path, cfg: distill_train.TrainConfig,
               trainable: dict[str, mx.array]) -> tuple[dict[str, mx.array], dict]:
    """`train --init-from RUN[:STEP]`: the fp32 params run RUN kept at STEP
    (0: final; a snapshot, best-as-final, or a retained checkpoint, exactly
    what `apply_tuned` / `export` read) as a new run's start, and the record
    of it the new run's identity carries. The source must have trained on
    `artifact`'s bytes (its own stamp format), its groups must be among the
    new run's (`cfg`; a new group starts from the base), a LoRA source's
    rank / alpha / experts' rank must be the new run's, and every value must
    be one of the new run's `trainable` tensors at its shape. A vq-latent
    source is refused: a snapshot keeps its latents as codes, and a
    latent's start is recomputed from its teacher (distill_train.initial)."""
    run, step = parse_tuned_spec(spec)
    if not (run / distill_train.RUN_JSON).exists():
        raise DistillError(f"--init-from {spec}: {run} holds no run record "
                           f"({distill_train.RUN_JSON}); is the source run gone?")
    rec = read_json(run / distill_train.RUN_JSON)
    if not trained_on(artifact, rec, run):
        raise DistillError(f"--init-from {spec}: {run} trained on {rec['artifact']}, not "
                           f"the bytes of --artifact {artifact}; a run starts only from a "
                           f"run on the same base")
    src = _groups(rec)
    if vq_train.Group.VQ_LATENT.value in src:
        raise DistillError(f"--init-from {spec}: a vq-latent run keeps its latents as codes, "
                           f"so its params cannot seed another run")
    missing = sorted(src - {g.value for g in cfg.groups})
    if missing:
        raise DistillError(f"--init-from {spec}: it trained {missing}, which --train does "
                           f"not; give --train a superset of {sorted(src)}")
    if lora_run(rec):
        mine, theirs = cfg.as_json(), rec["config"]
        odd = [k for k in LORA_SHAPE if mine.get(k, 0) != theirs.get(k, 0)]
        if odd:
            raise DistillError(f"--init-from {spec}: its adapters were trained at "
                               + ", ".join(f"{k} {theirs.get(k, 0)}" for k in odd)
                               + "; give the same LoRA flags")
    params = {k: v.astype(mx.float32) for k, v in
              distill_train.tuned_params(run, step, checkpointer(run)).items()}
    odd = sorted(k for k, v in params.items()
                 if k not in trainable or trainable[k].shape != v.shape)
    if odd:
        raise DistillError(f"--init-from {spec}: {len(odd)} of its params are not this run's "
                           f"trainable tensors at their shape (e.g. {odd[:3]})")
    return params, {"run": str(run.resolve()), "step": step,
                    "params_sha256": params_sha256(params),
                    "targets_meta_sha256": rec["targets_meta_sha256"],
                    "groups": sorted(src), "trainable": sorted(params),
                    # the source's own settings and start, so a chain of runs
                    # stays traceable after a source dir is deleted
                    "source_config": rec["config"],
                    "source_init_from": rec.get("init_from")}


def tuned_bytes(model_dir: Path, spec: str | None) -> int:
    """What `apply_tuned_spec` holds beside the model while it applies: the
    run's tuned tensors as fp32 masters (as tuned_params loads them) and
    their storage-dtype cast, priced from `model_dir`'s headers, or for a
    param the artifact does not hold (a probe group's offsets, a vq-latent)
    from the shape the run's INIT recorded; 0 without a spec."""
    if not spec:
        return 0
    run, _ = parse_tuned_spec(spec)
    rec = read_json(run / distill_train.RUN_JSON)
    base = Artifact.open(model_dir)
    init_head = {k: v for f in distill_train.init_files(run) if f.exists()
                 for k, v in read_header(f).items()}
    total = 0
    for k, name in rec["dtypes"].items():
        size = getattr(mx, name).size
        if k in base.index:
            stored = base.stored_bytes([k])
            total += stored + stored * 4 // size
        elif k in init_head:
            n = math.prod(init_head[k]["shape"])
            total += n * size + n * 4             # the cast, and the fp32 master
    return total


def _method(rec: dict, state: distill_train.State, step: int, unchanged: list[str],
            at_init: bool, plain: bool, merged: dict[str, dict] | None = None) -> dict:
    """The build record's method block (`merged`: a LoRA export's module ->
    {kind, retained}, merge_lora's)."""
    tmeta = targets.read_meta(Path(rec["targets"]))
    lora = None if merged is None else {
        "rank": rec["config"]["lora_rank"], "alpha": rec["config"]["lora_alpha"],
        "rank_experts": rec["config"].get("lora_rank_experts") or None,
        "merge": "W + (alpha/r) B A in fp32, into the weight the base computes with",
        "modules": merged,
        "retained_warn_below": RETAINED_WARN,
        "gate": "score this export itself (kl-ladder); a --tuned snapshot score does not "
                "transfer to it",
        "requantize": "a quantized module is written dequantized in the model dtype; "
                      "re-quantizing the merged model is a separate build"}
    return {**({"lora": lora} if lora else {}),
            "recipe": "output-level distillation (DWQ-style): whole-model top-k KL "
                      "against the teacher, geometry frozen",
            "calibration": "text scored by the teacher (fit distill targets): its own "
                           "generations or a prompt file's answers; house corpora held out",
            "calibration_source": tmeta.get("source"),
            "calibration_teacher": tmeta.get("teacher"),
            "calibration_seeds": tmeta.get("seeds"),
            "calibration_gen_seed": tmeta.get("gen_seed"),
            "exported_step": 0 if at_init else step or state.step,
            "materialized": "VQ modules decoded to plain weights (probe groups)"
                            if plain else None,
            "calibration_temp": tmeta.get("temp"),
            "targets_meta_sha256": rec["targets_meta_sha256"],
            "trainable_groups": rec["config"]["groups"],
            "train_config": rec["config"],
            "steps_run": state.step, "stopped": state.stopped,
            "kept_step": state.best_step if state.stopped else state.step,
            "parity": rec.get("parity"),
            "init_from": rec.get("init_from"),
            "unchanged_after_rounding": sorted(unchanged),
            "codes": "re-assigned from vq-latent (straight-through)" if any(
                g == vq_train.Group.VQ_LATENT.value for g in rec["config"]["groups"])
                else "the base's",
            "runtime_profile": "the arch's plain linears for the VQ modules" if plain
                               else "unchanged: the base's config and runtime",
            "naming": "v3 is a build/release name only, never a runtime profile value"}


def _vq_weight(base: Artifact, m: str, e: dict, params: dict[str, mx.array]) -> mx.array:
    """VQ module `m`'s (config entry `e`) whole fp16 weight as the training
    graph decodes it (`vq_train.decode_weight`), from `params` where they
    name its tensor (codebook, vq_scales, vq_offsets, expert_codebooks: the
    last replacing the shared codebook) and the base's otherwise."""
    src = {t: params.get(f"{m}.{t}") for t in (*VQ_TENSORS, *vq_train.PROBE_PARAMS)}
    if src[vq_train.EXPERT_CODEBOOKS] is not None:
        src["codebook"] = src[vq_train.EXPERT_CODEBOOKS]
    for t in VQ_TENSORS:
        if src[t] is None:
            src[t] = _base_tensor(base, f"{m}.{t}")
    spec = vq_train.VQSpec.from_entry(e)
    return vq_train.decode_weight(src["codes"], src["codebook"].astype(mx.float16),
                                  src["vq_scales"].astype(mx.float16), spec,
                                  None if src[vq_train.OFFSETS] is None
                                  else src[vq_train.OFFSETS].astype(mx.float16))


def _write_layers(out: Path, modules: Iterable[str], weight: Callable[[str], mx.array],
                  name_fmt: str, weight_map: dict, log: Callable[[str], None]) -> None:
    """One `name_fmt` file per decoder layer in `out` holding each module's
    `<module>.weight` = weight(module), evaluated as it is made and the layer
    freed before the next (a 35B's experts never sit in memory whole);
    `weight_map` gains them."""
    by_layer: dict[int, list[str]] = {}
    for m in sorted(modules):
        by_layer.setdefault(layer_of(m), []).append(m)
    for layer, names in sorted(by_layer.items()):
        tensors = {}
        for m in names:
            tensors[f"{m}.weight"] = weight(m)
            mx.eval(tensors[f"{m}.weight"])
        name = name_fmt.format(layer)
        mx.save_safetensors(str(out / name), tensors, metadata={"format": "mlx"})
        weight_map.update(dict.fromkeys(tensors, name))
        del tensors
        mx.clear_cache()
        log(f"wrote layer {layer}: {len(names)} modules")


def materialize(base: Artifact, out: Path, params: dict[str, mx.array], dtype: mx.Dtype,
                log: Callable[[str], None]) -> None:
    """Write the NEW dir `out`: `base` with every VQ module as a plain
    `<module>.weight` in `dtype`, decoded from `params` where they name its
    tensor (codebook, vq_scales, vq_offsets, expert_codebooks: the last
    replacing the shared codebook) and the base's otherwise."""
    if base.config.get("vq_skipzero") or any(
            base.config.get(k) for k in ("vq_linear", "vq_embed", "vq_ple", "vq_stages")):
        raise DistillError("materialize covers vq_modules only (no skip-zero, refinement "
                           "stages, dense VQ linear, VQ embedding or PLE)")
    mods = base.map("vq_modules")
    stored = {f"{m}.{t}" for m in mods for t in VQ_TENSORS}
    write_rewritten(base, out, {base.index[k] for k in stored},
                    lambda tens: {k: v for k, v in tens.items() if k not in stored})
    weight_map = {k: f for k, f in base.index.items() if k not in stored}
    _write_layers(out, mods, lambda m: _vq_weight(base, m, mods[m], params).astype(dtype),
                  MATERIALIZED, weight_map, log)
    cfg = dict(base.config, vq_modules={})
    write_config(out, cfg)
    write_index(out, weight_map)


def lora_modules(params: Iterable[str]) -> list[str]:
    """The modules `params` (tensor names) hold a LoRA adapter for."""
    return sorted({k.rsplit(".", 1)[0] for k in params
                   if k.rsplit(".", 1)[-1] in vq_train.LORA_PARAMS})


def _stored_linear(base: Artifact, m: str) -> StoredLinear:
    """`base.linear(m)`, refused when the base stores no linear under that
    path (a loader that renames or fuses it, e.g. a fused HF expert stack):
    an adapter on it could not be merged."""
    lin = base.linear(m)
    if lin is None:
        raise DistillError(f"{m}: the base stores no linear under this path (its loader "
                           f"renames or fuses it); the adapter cannot be merged")
    return lin


def dense_weight(base: Artifact, m: str, lin: StoredLinear) -> mx.array:
    """Linear `m`'s weight as the base computes with it ([out, in], or
    [E, out, in]): a plain one as stored, an affine one dequantized (its
    quantization-map entry, else the map's top level), a VQ one decoded."""
    if lin.kind == "vq":
        return _vq_weight(base, m, base.vq_entries[m], {})
    t = {k.rsplit(".", 1)[-1]: _base_tensor(base, k) for k in lin.stored}
    if lin.kind == "plain":
        return t["weight"]
    q = base.config.get("quantization") or {}
    own = q[m] if isinstance(q.get(m), dict) else q
    return mx.dequantize(t["weight"], t["scales"], t.get("biases"), own["group_size"],
                         own["bits"], mode=own.get("mode", "affine"))


def merge_lora(base: Artifact, out: Path, params: dict[str, mx.array], scale: float,
               dtype: mx.Dtype, log: Callable[[str], None]) -> dict[str, dict]:
    """Write the NEW dir `out`: `base` with every LoRA-adapted module's
    weight merged, W + scale * B A (`vq_train.lora_delta`) in fp32 on the
    weight the base computes with (`dense_weight`), and `params`' other
    tensors replaced in place. A plain module keeps its own dtype; an
    affine or VQ one cannot hold the sum in its format, so it is written
    DEQUANTIZED in `dtype` (the model's) and its quantization / VQ config
    entry dropped: re-quantizing the merged model is a separate build.
    Merged weights go to one `model-merged-LNNN.safetensors` per layer.
    ROUNDING. The sum is stored in a 16-bit dtype, so an update smaller
    than half an ulp of W is rounded away: per module, `retained` =
    ||stored - W'|| / ||delta|| with W' the base weight rounded to the
    stored dtype (so a VQ decode's or a dequant's own re-rounding is not
    counted), warned below RETAINED_WARN, and an export in which every
    merged module stores exactly W' is refused (nothing was merged) by a
    dry pass before anything is written
    -> module: {kind, retained}."""
    lins = {m: _stored_linear(base, m) for m in lora_modules(params)}
    rest = {k: v for k, v in params.items() if k.rsplit(".", 1)[-1] not in vq_train.LORA_PARAMS}
    dropped = {k for lin in lins.values() for k in lin.stored}

    def rewrite(tens: dict) -> dict:
        kept = {k: v for k, v in tens.items() if k not in dropped}
        for k in set(kept) & set(rest):
            if (rest[k].shape, rest[k].dtype) != (kept[k].shape, kept[k].dtype):
                raise DistillError(f"{k}: a tuned tensor's shape or dtype differs from the "
                                   f"base's")
            kept[k] = rest[k]
        return kept

    def merged(m: str) -> tuple[mx.array, float]:
        """Module m's merged weight and its retained fraction."""
        w = dense_weight(base, m, lins[m])
        delta = vq_train.lora_delta(params[f"{m}.{vq_train.LORA_A}"],
                                    params[f"{m}.{vq_train.LORA_B}"], scale)
        w32 = w.astype(mx.float32)
        out = (w32 + delta).astype(w.dtype if lins[m].kind == "plain" else dtype)
        # W as the export would store it without an adapter: re-rounding a
        # VQ base's fp16 decode or an affine dequant into the model dtype is
        # not the adapter's doing
        ref = w32.astype(out.dtype)
        norm = float(mx.linalg.norm(delta.reshape(-1)).item())
        moved = float(mx.linalg.norm((out.astype(mx.float32)
                                      - ref.astype(mx.float32)).reshape(-1)).item())
        return out, moved / norm if norm else 0.0

    # a dry pass, one module at a time, before any byte is written: an
    # export that would merge nothing (the 35B's experts: ~64 GB) is refused
    # first. It costs a second merge of each module, never a second write.
    retained = {}
    for m in lins:
        out_m, retained[m] = merged(m)
        mx.eval(out_m)
        del out_m
        mx.clear_cache()
    if all(r == 0.0 for r in retained.values()):
        raise DistillError("every merged module would store its base's bits exactly: the "
                           "adapters' updates round away in the base dtype; nothing to merge")
    write_rewritten(base, out, {base.index[k] for k in (*dropped, *rest)}, rewrite)
    weight_map = {k: f for k, f in base.index.items() if k not in dropped}
    _write_layers(out, lins, lambda m: merged(m)[0], MERGED, weight_map, log)
    kinds = {m: lin.kind for m, lin in lins.items()}
    low = sorted(m for m, r in retained.items() if r < RETAINED_WARN)
    log(f"merged {len(kinds)} LoRA modules ({sum(k != 'plain' for k in kinds.values())} "
        f"written dequantized); median retained "
        f"{sorted(retained.values())[len(retained) // 2]:.3f}")
    if low:
        log(f"WARNING: {len(low)} merged modules keep under {RETAINED_WARN:g} of their "
            f"update after rounding (e.g. {low[0]}); score the export, not the snapshot")
    cfg = dict(base.config)
    for name in ("vq_modules", "vq_linear"):
        if cfg.get(name):
            cfg[name] = {k: v for k, v in cfg[name].items() if kinds.get(k) != "vq"}
    for name in ("quantization", "quantization_config"):
        if isinstance(cfg.get(name), dict):
            cfg[name] = {**cfg[name], **{m: False for m, k in kinds.items() if k == "affine"}}
    write_config(out, cfg)
    write_index(out, weight_map)
    return {m: {"kind": kinds[m], "retained": retained[m]} for m in kinds}




def _base_tensor(base: Artifact, key: str) -> mx.array:
    """One of the base's stored tensors, read on the CPU stream."""
    with mx.stream(mx.cpu):
        t = mx.load(str(base.dir / base.index[key]))[key]
        mx.eval(t)
    return t


def latent_codes(base: Artifact, params: dict[str, mx.array],
                 coded: dict[str, mx.array] | None = None) -> tuple[dict, dict]:
    """`params` with every `<module>.vq_latent` replaced by `<module>.codes`
    (module docstring, CODE SWITCHING), plus `coded`'s already re-coded
    `<module>.codes` as they are, and per module the fraction of its codes
    that differ from the base's."""
    out, changed = dict(params), {}
    entries = base.vq_entries
    latents = {k.rsplit(".", 1)[0]: k for k in params
               if k.rsplit(".", 1)[-1] == vq_train.LATENT}
    for m in sorted({*latents, *(k.rsplit(".", 1)[0] for k in coded or {})}):
        e = entries[m]
        spec = vq_train.VQSpec.from_entry(e)
        stored = _base_tensor(base, f"{m}.codes")
        old = vq_train.unpacked_codes(stored, spec)
        if m in latents:
            cb, sc = (params.get(f"{m}.{t}") for t in ("codebook", "vq_scales"))
            cb = _base_tensor(base, f"{m}.codebook") if cb is None else cb
            sc = _base_tensor(base, f"{m}.vq_scales") if sc is None else sc
            new = vq_train.nearest_codes(out.pop(latents[m]), cb, sc, spec, old)
            out[f"{m}.codes"] = vq_train.stored_codes(new, spec, stored)
        else:
            out[f"{m}.codes"] = coded[f"{m}.codes"]
            new = vq_train.unpacked_codes(out[f"{m}.codes"], spec)
        changed[m] = float(mx.mean(new != old).item())
    return out, changed


class StageExport(NamedTuple):
    """What stage_tensors makes of a run's stage factors."""
    tensors: dict[str, mx.array]    # the params, each stage_alpha replaced
    rows: set[str]                  # the modules given row alphas
    moved: dict[str, int]           # module -> stored entries that differ from the base's
    entries: dict[str, int]         # module -> stored entries written


def stage_tensors(base: Artifact, params: dict[str, mx.array]) -> StageExport:
    """`params` with every `<module>.stage_alpha` replaced by the stage
    tensors it becomes (module docstring, STAGE ALPHA): refolded stage
    codebooks for a scalar factor, fp32 row alphas for a row one, each
    counted against what the base stores (its codebook; its row alpha, or
    ones)."""
    out, rows = dict(params), set()
    moved: dict[str, int] = {}
    entries: dict[str, int] = {}
    for key in sorted(k for k in params if k.rsplit(".", 1)[-1] == vq_train.STAGE_ALPHA):
        m, alpha = key.rsplit(".", 1)[0], out.pop(key).astype(mx.float32)
        moved[m] = entries[m] = 0
        for k in range(alpha.shape[0]):
            bkey = refine_write.stage_key(m, k, refine_write.CODEBOOK)
            if alpha.ndim == 1:
                old = _base_tensor(base, bkey)
                new = (old.astype(mx.float32) * alpha[k]).astype(old.dtype)
                key_k = bkey
            else:
                key_k = refine_write.stage_key(m, k, refine_write.ROW_ALPHA)
                old = (_base_tensor(base, key_k).astype(mx.float32) if key_k in base.index
                       else mx.ones(alpha[k].shape, dtype=mx.float32))
                new = alpha[k] * old
                rows.add(m)
            out[key_k] = new
            moved[m] += int(mx.sum(new != old).item())
            entries[m] += new.size
    return StageExport(out, rows, moved, entries)


def write_row_alphas(base: Artifact, out: Path, new: dict[str, mx.array],
                     rows: set[str]) -> None:
    """Write the NEW dir `out`: `base` with `new`'s tensors (stage tensors
    among them) in place, each new row alpha added to its unit's book shard
    (the one holding that unit's codebook), the index and the `vq_stages`
    entries of `rows` amended. Refuses a base whose model.py does not end
    with the current vq_stage.py (it could not serve a row alpha)."""
    from vqlab.core.artifacts import staged_bundle
    if not staged_bundle.split((base.dir / "model.py").read_text())[1]:
        raise DistillError(f"{base.dir}/model.py is not bundled with the current "
                           f"runtime/vq_stage.py, which serves row alphas; rebundle the "
                           f"base (vqlab bundle moe) and train on it")
    staged = base.config["vq_stages"]["modules"]
    added = {rkey: base.index[refine_write.stage_key(m, s, refine_write.CODEBOOK)]
             for m in rows for s in range(int(staged[m]["stages"]))
             if (rkey := refine_write.stage_key(m, s, refine_write.ROW_ALPHA)) not in base.index}
    by_shard: dict[str, list[str]] = {}
    for k, shard in added.items():
        by_shard.setdefault(shard, []).append(k)

    def place(tens: dict) -> dict:
        shard = base.index[next(iter(tens))]
        for k in [*(k for k in tens if k in new), *by_shard.get(shard, ())]:
            tens[k] = new[k]
        return tens
    write_rewritten(base, out, {base.index[k] for k in new if k in base.index} | set(by_shard),
                    place)
    write_index(out, {**base.index, **added})
    cfg = json.loads(json.dumps(base.config))
    for m in rows:
        cfg["vq_stages"]["modules"][m][refine_write.ROW_ALPHA] = True
    write_config(out, cfg)


def _unchanged(kept: Iterable[str], new: dict[str, mx.array], init: dict[str, mx.array],
               dtypes: dict, moved: dict[str, int]) -> list[str]:
    """The tuned params that store the base's values: a stage factor judged
    by the stage tensors it writes (`moved`, rounded to their dtype), not by
    its fp32 master; any other by its storage cast."""
    return [k for k in kept if (moved[k.rsplit(".", 1)[0]] == 0
                                if k.rsplit(".", 1)[-1] == vq_train.STAGE_ALPHA
                                else mx.array_equal(new[k], init[k].astype(dtypes[k])).item())]


def _record_stage_moves(staged: StageExport, modules: dict, log: Callable[[str], None]
                        ) -> None:
    """Each stage factor's stored entries that differ from the base's, into
    the build record's `modules` and one log line."""
    for m, n in staged.moved.items():
        modules.setdefault(f"{m}.{vq_train.STAGE_ALPHA}", {})["stored_changed_vs_base"] = n
    if staged.moved:
        log(f"stage-alpha: {sum(staged.moved.values()):,} of {sum(staged.entries.values()):,} "
            f"stored stage entries differ from the base's, in "
            f"{sum(1 for v in staged.moved.values() if v)} of {len(staged.moved)} modules")


def _model_dtype(base: Artifact) -> mx.Dtype:
    """The dtype the base's activations run in (its text config's), which a
    materialized weight is cast to."""
    name = text_config(base.config).get("dtype") \
        or base.config.get("torch_dtype", "bfloat16")
    return getattr(mx, name)


def export(run: Path, out: Path, step: int, ap: argparse.ArgumentParser,
           args: argparse.Namespace, log: Callable[[str], None], at_init: bool = False,
           before_write: Callable[[], None] | None = None,
           base: Path | None = None) -> Path:
    """Write the run's params at `step` (0: final; `at_init`: its step-0
    params, materialized runs only) into the NEW dir `out`; `ap`/`args` are
    the command line the build record keeps. A run that trained a probe
    group is materialized (module docstring). `base` reads the run's base
    from another copy of the same bytes (a pin; default: the dir it trained
    on), refused unless it holds them. Raises DistillError when the run,
    the base or `out` forbids it; `before_write` (a write guard) runs once
    they all pass, before the first byte."""
    run, out = Path(run), Path(out)
    rec = read_json(run / distill_train.RUN_JSON)
    state = distill_train.run_state(run)
    plain = materialized(rec)
    if at_init and not plain:
        raise DistillError("--init exports the step-0 params, which are the base itself "
                           "unless the run is materialized (a probe group)")
    final = (distill_train.initial_params(run) if at_init
             else distill_train.tuned_params(run, step, checkpointer(run)))
    base = Path(base or rec["artifact"])
    if not trained_on(base, rec, run):
        raise DistillError(f"{base} changed since training (shard fingerprint); the "
                           f"tuned params describe the artifact as it was")
    if out.exists() or out.resolve() == base.resolve():
        raise DistillError(f"{out} exists; export always writes a NEW dir (give another "
                           f"--out)")
    config.require_storage(out.parent)
    if before_write is not None:
        before_write()
    dtypes = {k: getattr(mx, v) for k, v in rec["dtypes"].items()}
    init = distill_train.initial_params(run)
    # a disk-streamed vq-latent run's latents, already codes (stream_train)
    coded = {k: final.pop(k) for k in list(final) if k not in dtypes}
    new = distill_train.storage_cast(final, dtypes)
    # a latent has no initial value on record (`distill_train.initial`; a run
    # recorded before that held a deferred one empty)
    kept = {k: v for k, v in final.items() if k in init and init[k].shape == v.shape}
    drift = distill_train.rel_delta(kept, init)
    modules = {k: {"rel_delta": drift[k], "dtype": rec["dtypes"][k],
                   "max_abs_init": float(mx.max(mx.abs(init[k])).item()),
                   "max_abs_tuned": float(mx.max(mx.abs(new[k].astype(mx.float32))).item())}
               for k in sorted(kept)}
    staged = stage_tensors(Artifact.open(base), new)
    new, rows = staged.tensors, staged.rows
    unchanged = _unchanged(kept, new, init, dtypes, staged.moved)
    _record_stage_moves(staged, modules, log)
    # a run started --init-from another holds values its start already had;
    # nothing equal to the start is still a change from the base
    if len(unchanged) == len(final) and not plain and not coded and "init_from" not in rec:
        raise DistillError("after rounding to the storage dtype no tuned tensor differs "
                           "from the base; nothing to write")
    new, switched = latent_codes(Artifact.open(base), new, coded)
    if switched:
        log(f"vq-latent: {len(switched)} modules re-coded, "
            f"{sum(switched.values()) / len(switched):.4%} of codes switched on average")
        for m, f in switched.items():
            modules.setdefault(f"{m}.codes", {})["changed_vs_base"] = f
    merged, n_new = None, len(new)   # write_with_tensors consumes new
    with building(out, log, what="export") as part:
        if plain:
            materialize(Artifact.open(base), part, new, _model_dtype(Artifact.open(base)), log)
        elif rows:
            write_row_alphas(Artifact.open(base), part, new, rows)
        elif lora_modules(new):
            merged = merge_lora(Artifact.open(base), part, new, lora_scale(rec),
                                _model_dtype(Artifact.open(base)), log)
        else:
            write_with_tensors(Artifact.open(base), part, new)
        provenance.write_build_record(
            part, tool="distill", script=__file__, ap=ap, args=args,
            method=_method(rec, state, step, unchanged, at_init, plain, merged),
            inputs=[("base", base), ("targets", Path(rec["targets"])), ("run", run)],
            modules=modules)
    worst = max(drift, key=drift.get, default=None)
    log(f"EXPORT-DONE: {n_new} tensors ({len(unchanged)} unchanged after rounding)"
        + (f", max rel delta {drift[worst]:.2e} ({worst})" if worst else "") + f" -> {out}")
    return out
