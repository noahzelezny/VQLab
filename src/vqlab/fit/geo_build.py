"""vqlab geo-build — rebuild an artifact with a NEW PER-LAYER GEOMETRY MAP.

The diff-style builder behind every mixed-geometry (v2) candidate: modules
named in the GEOMAP are refit from the bf16 teacher at their new (d, K);
every other module keeps its EXACT shipped bytes (symlinked, not copied).
That is what makes whole-artifact allocation probes cheap enough to replace
proxy scores entirely — the rule that produced the only trustworthy results
of the 2026-09 geometry campaign (docs/GEOMETRY-CAMPAIGN.md).

    vqlab geo-build --artifact <shipped dir> --teacher <bf16 dir> \
        --family qwen4_exp --geomap map.json --out <dir> [--reuse DIR ...]

GEOMAP is {module_name: {"dim": d, "k": K}}. Module names are runtime names
(e.g. model.layers.30.mlp.switch_mlp.gate_proj, or a dense family's
language_model.model.layers.3.mlp.gate_proj); the teacher key is derived per
family from families.FAMILY. MoE and dense families build alike: a dense
module is one expert (E=1), its teacher weight is read as [1, OUT, IN], and
its tensors are written back [OUT, *] into the config's `vq_linear` map, the
layout runtime/dense_shim.py builds its VQLinear from.

THREE THINGS THIS ENFORCES, each of which cost a real run to learn:

1. **Exact packing.** The pack format stores ceil(nsub/32)*bits words per
   row, so a geometry whose nsub is not a multiple of 32 silently pads. The
   shipped Flash-2.1 carried 46 such modules and 1.69 GB of literal zero
   words (F96/F97). A ragged (d, K) is REFUSED here with the arithmetic in
   the message, not discovered later by an audit -- for every geomap
   module, refit or reused, against the IN the base ships it at.
2. **pack_bits in config.** The loader derives the codes shape from
   `pack_bits`; omitting it on a changed module makes the artifact fail to
   load with a shape error that names the wrong cause. A dense module that
   geo-build writes has its codes in core/artifacts/codepack.py's layout
   whatever their origin (refit, reused, pooled): packed unless
   byte-aligned, so the modules it writes never hold one geometry in two
   layouts (modules it does not touch keep their shipped bytes).
3. **A fit is named for its MODULE AND ITS GEOMETRY** (`<module>.d4-K256.
   safetensors`). Naming it after the module alone let two rungs' different
   geometries share one filename with different bytes, which makes an archive
   un-deduplicable and a cross-rung reuse silently wrong. Legacy unstamped
   parts are still accepted on the shape check below.
4. **Fit reuse is verified by CODEBOOK SHAPE *and* MODULE SHAPE, never by
   filename.** A part named for the right module at the wrong geometry loads
   silently and poisons the build. The codebook shape alone only pins (K, d),
   which a fit from ANOTHER MODEL at the same geometry also satisfies -- the
   2026-09-15 Flash pool holds 240 such d4-K2048 parts. The shipped artifact
   carries every module at its old geometry, and (experts, out) survive a
   change of K or d, so its codes (or, for a module shipped affine, its
   weight) give a free exact identity check. A dense family's store fits
   are keyed and filed under the dense fitter's source spelling
   (registry.dense_fitter_names); a reused one is re-keyed to the runtime
   name in its safetensors header, bytes untouched.

Fit recipe: k-means++ init, Lloyd, then scale<->codebook alternation with
per-group least-squares scales (F80/F81 — the max-abs scale heuristic was
the one never-optimized component of the original recipe).
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import pathlib
import shutil
import time

import numpy as np
import mlx.core as mx

from vqlab.core.artifacts import codepack
from vqlab.family.registry import FAMILY, dense_families, dense_fitter_names
from vqlab.records import provenance
from vqlab.fit.recipe import fitter_recipe, recipe_diff, recipe_matches
from vqlab.core.source import expert_src
from vqlab.core.source import fit_store as fitstore
from vqlab.util.log import make_log
# Packing is the shipped runtime's (runtime/vq_pack.py): one packer.
from vqlab.runtime.vq_pack import bits_for_k, pack, unpack, words_per_row
# k-means lives in fit/kmeans.py (one home); fit_additive.py reads these
# private names through this module.
from vqlab.fit.kmeans import (
    EMEANS_EPOCHS,
    KMeansMethod,
    assign_chunked as _assign,
    chunk_rows as _chunk,
    emeans_weighted as _emeans,
    kmeanspp_init_pooled as _kmeanspp,
    lloyd_weighted as _lloyd,
    sq_dists as _dists,
)

from vqlab.util.fs import GIB, read_json, write_json
from vqlab.core.artifacts.artifact import Artifact, write_index
from vqlab.core.box import memory
from vqlab.util.hashing import sha256_file

GSZ = 64
CHUNK = 1 << 18
NFITG = 1 << 17
ITERS_LLOYD = 20
ITERS_ALT = 12
EXT = ".safetensors"


def part_name(module, d, k, tag=None):
    """Fit filename: MODULE, GEOMETRY, and optionally a content tag.

    Three levels of identity, each of which was learned the hard way on
    2026-09-15:

    * MODULE alone (the original scheme) collides across rungs -- two
      geometries produced `model.layers.28...gate_proj` with identical names
      and sizes and different bytes. The original scheme survived that only
      because the enclosing *_parts dir named the fit run; flatten the two
      levels into one and the run identity is lost.
    * + GEOMETRY still collides, because fitting is STOCHASTIC (k-means++
      seeding): 138 (module, d, K) slots in the 2026-09 Flash pool hold two
      DIFFERENT valid codebooks from two different runs.
    * + a short CONTENT TAG is unique. Pass `tag` when pooling fits from
      several runs into one directory (an archive); omit it inside a single
      build's parts dir, where the dir already names the run.
    """
    stem = f"{module}.d{int(d)}-K{int(k)}"
    return f"{stem}.{tag}{EXT}" if tag else f"{stem}{EXT}"


def parse_part(fname):
    """(module, d, K) from a part filename; (module, None, None) if legacy.

    Tolerates an optional trailing content tag written by `part_name(tag=...)`.
    """
    base = fname[:-len(EXT)] if fname.endswith(EXT) else fname
    for _ in range(2):                      # strip an optional content tag
        head, _, tail = base.rpartition(".")
        if head and tail.startswith("d") and "-K" in tail:
            dpart, _, kpart = tail.partition("-K")
            if dpart[1:].isdigit() and kpart.isdigit():
                return head, int(dpart[1:]), int(kpart)
        if not head:
            break
        base = head
    return (fname[:-len(EXT)] if fname.endswith(EXT) else fname), None, None


_log = make_log(stamp=True)


def check_exact(name: str, IN: int, D: int, K: int) -> int:
    """Refuse ragged geometries up front (F97). Returns nsub."""
    nsub = IN // D
    if nsub % 32:
        ideal = math.ceil(nsub * math.ceil(math.log2(K)) / 32)
        got = words_per_row(nsub, math.ceil(math.log2(K)))
        raise SystemExit(
            f"REFUSING {name}: d{D} on IN={IN} gives nsub={nsub}, which is not "
            f"a multiple of 32. The packer charges whole 32-subvector blocks, "
            f"so each row would store {got} words where {ideal} carry the "
            f"information — {100*(got-ideal)/ideal:.0f}% dead bytes. "
            f"Pick a d that divides IN/32 (d4 -> nsub={IN//4}, d2 -> {IN//2}).")
    return nsub


def store_names(module: str, family: str) -> list[str]:
    """The names a fit of runtime module `module` may be keyed under: its own,
    then `family`'s dense fitter spelling (registry.dense_fitter_names)."""
    return [module, *(n for n in dense_fitter_names(module, family) if n != module)]


def store_name(module: str, family: str) -> str:
    """The name the fit store files `module`'s fit under: the dense fitter's
    source spelling for a dense family (so geo-build and fit-dense fits of one
    module sit in one place), the runtime name otherwise."""
    return store_names(module, family)[-1]


def experts_out_mismatch(module: str, a_index: dict, codes_shape) -> str | None:
    """Why a fit's codes cannot stand in for the shipped module, or None.
    The shipped (experts, out) is read off its codes, or off its weight when
    it shipped affine (the restore case); a fit with another expert count or
    OUT is a different tensor, refused whether it came from the store or was
    just fitted."""
    shipped = a_index.get(module + ".codes") or a_index.get(module + ".weight")
    if shipped is None:
        return "no shipped codes or weight to compare"
    want_eo = fitstore.experts_out(shipped[1]["shape"])
    got_eo = fitstore.experts_out(codes_shape)
    return None if got_eo == want_eo else f"codes {got_eo} != shipped {want_eo}"


def shipped_in(module: str, cfg: dict, a_index: dict) -> int:
    """IN of `module` as the base artifact ships it: its VQ entry's `in`, else
    (a module shipped affine, the restore case) its affine weight's uint32
    width times 32 over its quantization bits, else a float weight's last
    axis. Never read off codes, whose packed width hides a ragged tail."""
    for key in ("vq_modules", "vq_linear"):
        ent = (cfg.get(key) or {}).get(module)
        if ent and "in" in ent:
            return int(ent["in"])
    if module + ".weight" not in a_index:
        raise SystemExit(f"FAIL: {module} ships neither a VQ entry with `in` nor "
                         "a weight; its input width is unknown")
    h = a_index[module + ".weight"][1]
    cols = int(h["shape"][-1])
    if h["dtype"] != "U32":
        return cols
    q = cfg.get("quantization") or {}
    bits = (q.get(module) or {}).get("bits", q.get("bits"))
    if not bits:
        raise SystemExit(f"FAIL: {module} ships a packed affine weight but the "
                         "config's quantization gives no bits for it; its input "
                         "width is unknown")
    return cols * 32 // int(bits)


def dense_codes(codes: mx.array, k: int, dim: int, in_: int) -> mx.array:
    """A dense module's codes in the one packing rule's layout
    (core/artifacts/codepack.py, as pack-dense writes): packed uint32 unless
    byte-aligned, where raw uint8/uint16 is kept (FINDINGS II). Converts
    either way, at the input's rank; codes already in the layout come back as
    they are."""
    nsub = in_ // dim
    packed, pb = codes.dtype == mx.uint32, codepack.pack_bits_for(k, nsub)
    if packed == bool(pb):
        return codes                     # already in the layout
    c3 = codes if codes.ndim == 3 else codes[None]
    if packed:                           # byte-aligned: back to raw codes
        out = mx.array(unpack(np.array(c3), nsub, bits_for_k(k)))
    else:
        out = codepack.pack_codes("dense module", c3, k)[0]
    return out if codes.ndim == 3 else out[0]


def teacher_weight(teacher: str, index: dict, family: str, name: str) -> mx.array:
    """[E, OUT, IN] fp32 from the bf16 teacher, per the family's key map. A
    dense family's 2-D [OUT, IN] weight comes back as [1, OUT, IN]: the
    layout fit_module and the store's dense fits share."""
    li = int(name.split("layers.")[1].split(".")[0])
    proj = name.rsplit(".", 1)[1]
    # expert_src is the one reader of a family's source keys (every expert,
    # fused or per-expert 2-D, and the key-prefix fallback). It creates the
    # reads on the CPU stream: a stream binds at op-creation, not at eval
    # (quantlab IV.1), and a teacher read paid inside a GPU command buffer is
    # a watchdog kill on slow storage (GPU Timeout in teacher_weight,
    # 2026-09-16). The fp32 cast is created on that stream too.
    W = expert_src.load_expert_stack(teacher, index, FAMILY[family], li, proj)
    with mx.stream(mx.cpu):
        W = W.astype(mx.float32)
        mx.eval(W)
    return W


def _at_rank(t: mx.array, ndim: int) -> mx.array:
    """A part tensor at the rank the artifact writes: parts are [E, OUT, *], a
    dense artifact's codes and scales are [OUT, *] (build_dense.spliced)."""
    return t[0] if t.ndim == 3 and ndim == 2 else t


def fit_module(W, D, K, rng, tail_pow=0.0, plain=False,
               kmeans: KMeansMethod = KMeansMethod.LLOYD, epochs: int = EMEANS_EPOCHS,
               batch: int | None = None, all_groups: bool = False):
    """Returns (codebook fp16, packed codes uint32, scales fp16).

    tail_pow > 0 is E112's magnitude-weighted k-means: each subvector's
    weight in every Lloyd update is its norm in ORIGINAL weight units raised
    to tail_pow, normalized to mean 1 (fit_moe.py --tail-weight-pow).
    That norm is independent of the per-group scale, so the same weights
    apply in the alternation rounds, where they multiply the s**2 term --
    applying them only to the first Lloyd pass would let alternation undo
    them. tail_pow = 0 takes the original unweighted path bit-for-bit.

    plain=True is E112's fitter (fit_moe.py): Lloyd on max-abs-scaled
    subvectors, NO scale alternation, max-abs scales at encode. Needed to
    replicate E112 faithfully: with alternation on, least-squares scales
    drift against a tail-weighted codebook and the tail error gets WORSE,
    not better (measured 2026-09-25: top-0.1% relerr 0.224 -> 0.292).

    kmeans=EMEANS swaps the FIRST refinement (ITERS_LLOYD Lloyd passes) for
    `epochs` e-means epochs (kmeans.emeans_weighted, mini-batches of `batch`
    rows, None = its default) from the same ++ seeds, so an A/B against Lloyd
    isolates the update rule; the alternation rounds' 2-pass Lloyd refits are
    unchanged. all_groups fits on every group of W instead of the NFITG
    sample (seeding still draws from its 2^18-row pool).
    """
    E_, OUT_, IN_ = W.shape
    NGRP, bits = IN_ // GSZ, math.ceil(math.log2(K))
    Wg = np.array(W.reshape(-1, GSZ))
    if all_groups:
        Gf = Wg.astype(np.float32)
    else:
        fidx = rng.choice(Wg.shape[0], min(NFITG, Wg.shape[0]), replace=False)
        Gf = Wg[fidx].astype(np.float32)
    s = np.abs(Gf).max(axis=1) + 1e-8
    Xs = (Gf / s[:, None]).reshape(-1, D)
    if tail_pow:
        wt = np.linalg.norm(Gf.reshape(-1, D), axis=1).astype(np.float64) ** tail_pow
        wt = (wt / max(wt.mean(), 1e-20)).astype(np.float32)
    else:
        wt = np.ones(Xs.shape[0], np.float32)
    C0 = mx.array(_kmeanspp(Xs, K, rng))
    C = (_emeans(Xs, C0, wt, epochs, K, rng, batch=batch) if kmeans is KMeansMethod.EMEANS
         else _lloyd(Xs, C0, wt, ITERS_LLOYD, K, rng))
    for _ in range(0 if plain else ITERS_ALT):       # F80/F81 alternation
        Xs = (Gf / s[:, None]).reshape(-1, D)
        rec = np.array(C)[_assign(Xs, C)].reshape(-1, GSZ)
        s = np.clip((Gf * rec).sum(1) / ((rec * rec).sum(1) + 1e-12),
                    1e-8, None).astype(np.float32)
        C = _lloyd((Gf / s[:, None]).reshape(-1, D), C,
                   (np.repeat(s ** 2, GSZ // D) * wt).astype(np.float32), 2, K, rng)
    C_np = np.array(C)
    codes = np.empty((Wg.shape[0], GSZ // D), dtype=np.uint16)
    scales = np.empty(Wg.shape[0], dtype=np.float32)
    B = _chunk(K) // (GSZ // D)
    for i in range(0, Wg.shape[0], B):
        wb = Wg[i:i + B].astype(np.float32)
        sb = np.abs(wb).max(axis=1) + 1e-8
        for it in range(1 if plain else 2):
            a = mx.argmin(_dists(mx.array((wb / sb[:, None]).reshape(-1, D)), C), axis=1)
            mx.eval(a)
            a = np.array(a)
            rec = C_np[a].reshape(wb.shape[0], GSZ)
            if plain:
                break                                # keep the max-abs scale
            sb = np.clip((wb * rec).sum(1) / ((rec * rec).sum(1) + 1e-12),
                         1e-8, None).astype(np.float32)
        codes[i:i + B] = a.reshape(wb.shape[0], GSZ // D).astype(np.uint16)
        scales[i:i + B] = sb
    return (mx.array(C_np.astype(np.float16)),
            mx.array(pack(codes.reshape(E_, OUT_, NGRP * (GSZ // D)), bits)),
            mx.array(scales.reshape(E_, OUT_, NGRP).astype(np.float16)))


def _pool_dir(geo, family, teacher, parts, method=None, allow_unknown=False,
              allow_other=False, strict=False):
    """Stage matching store fits as a --reuse dir: symlinks named the way the
    reuse loop expects, plus an origins.json carrying each fit's recipe.

    A fit matches on teacher, module and (d, K) AND on the fitter recipe
    (RECIPE_KEYS): a tail-weighted or plain-Lloyd fit filed under the same
    d4-K256 key must never be pooled into a build of the other recipe
    (2026-09-26, the 397B E112 arms). Fits with no recorded recipe are
    skipped unless allow_unknown. A module whose only same-geometry fits
    were made by ANOTHER recipe is refit, loudly: each is logged with the
    keys its recipe differs on and returned, for the build record. With
    allow_other those fits are pooled instead (their recipe in the ledger);
    with strict such a module is refused. Among twins, prefer the build's
    own recipe, then its seed, then the earliest filed: deterministic, so a
    rerun picks the same fit.

    Returns (pool dir, {module: {fit_id: [differing RECIPE_KEYS]}} for the
    modules refit on recipe)."""
    pool = os.path.join(parts, "_pool")
    os.makedirs(pool, exist_ok=True)
    origins, picked, other = {}, 0, {}
    for root in fitstore.roots():
        recs = fitstore.read_index(root)
        for n, g in geo.items():
            want = part_name(n, g["dim"], g["k"])
            if want in origins:
                continue
            names = store_names(n, family)
            cands = [r for r in recs.values()
                     if r["module"] in names and r["teacher"] == teacher
                     and r["family"] == family and r["d"] == int(g["dim"])
                     and r["K"] == int(g["k"])]
            if method is not None:
                ok = [r for r in cands if recipe_matches(r.get("recipe"), method)
                      or (allow_unknown and not r.get("recipe"))]
                foreign = [r for r in cands if r.get("recipe") and r not in ok]
                if not ok and foreign and not allow_other:
                    other[n] = foreign
                cands = ok or (foreign if allow_other else [])
            if not cands:
                continue
            seed = (method or {}).get("seed")
            best = min(cands, key=lambda r: (
                method is not None and not recipe_matches(r.get("recipe"), method),
                not r.get("recipe"),
                ((r.get("recipe") or {}).get("fitter") or {}).get("seed") != seed,
                r.get("filed") or "~", r["fit_id"]))
            src = best["location"].split("#", 1)[0]
            dst = os.path.join(pool, want)
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(src, dst)
            origins[want] = {"origin": "store", "fit_id": best["fit_id"],
                             "store": str(root), "recipe": best.get("recipe"),
                             "twins": len(cands)}
            picked += 1
    refit = {n: {r["fit_id"]: recipe_diff(r["recipe"], method)
                 for r in sorted(rs, key=lambda r: r["fit_id"])}
             for n, rs in sorted(other.items())
             if part_name(n, geo[n]["dim"], geo[n]["k"]) not in origins}
    lines = [f"  {n}: stored fit {fid} differs on {', '.join(keys)}"
             for n, fits in refit.items() for fid, keys in fits.items()]
    if refit and strict:
        raise SystemExit(
            f"REFUSED --pool-strict: {len(refit)} module(s) have a stored fit at "
            "this geometry only by another recipe:\n" + "\n".join(lines) +
            "\nPass --pool-other-recipe to pool them, or drop --pool-strict to "
            "refit them by this build's recipe.")
    if refit:
        _log(f"pool: REFITTING {len(refit)} module(s) whose only stored fits are "
             "another recipe's (--pool-other-recipe pools them):")
        for line in lines:
            _log(line)
    write_json(os.path.join(pool, "origins.json"), origins, indent=1)
    _log(f"pool: {picked}/{len(geo)} modules have a stored fit for {teacher}")
    return pool, refit


def _method(a):
    """The fitter settings a refit here actually used -- including the ones
    that are module constants, not flags, so no record depends on reading
    this file at the right commit to know them."""
    em = a.kmeans == KMeansMethod.EMEANS.value
    return fitter_recipe(
        init="kmeans++ (pool 2^18)", lloyd_iters=None if em else ITERS_LLOYD,
        sample_groups="all" if a.kmeans_all_groups else NFITG,
        kmeans=a.kmeans, kmeans_epochs=a.kmeans_epochs if em else None,
        kmeans_batch=(a.kmeans_batch or "auto") if em else None,
        group=GSZ, alternation_rounds=0 if a.plain_lloyd else ITERS_ALT,
        scales="max-abs" if a.plain_lloyd else "least-squares (F80/F81)",
        tail_weight_pow=a.tail_weight_pow, tail_weight_from=a.tail_weight_from,
        seed=a.seed, rng="numpy default_rng, one stream across modules")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="shipped artifact to diff from")
    ap.add_argument("--teacher", required=True, help="bf16 teacher dir")
    ap.add_argument("--family", required=True, choices=sorted(FAMILY))
    ap.add_argument("--geomap", required=True, help='{module: {"dim":d,"k":K}}')
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default=None, help="checkpoint dir (default <out>_parts)")
    ap.add_argument("--reuse", action="append", default=[],
                    help="parts dir to reuse fits from; repeatable")
    ap.add_argument("--pool", action="store_true",
                    help="also reuse matching fits from the FIT STORE (vqlab fits): "
                         "same teacher, module, (d, K) AND fitter recipe (init, "
                         "alternation, scales, tail weighting, ...). Verified by the same "
                         "shape checks as --reuse; the chosen fit's recipe is "
                         "carried into the build record")
    ap.add_argument("--pool-unknown-recipe", action="store_true",
                    help="with --pool: also reuse store fits whose recipe was never "
                         "recorded (pre-record fits). Off by default: an unknown "
                         "recipe may not be this build's")
    ap.add_argument("--pool-other-recipe", action="store_true",
                    help="with --pool: also reuse store fits made by ANOTHER recipe "
                         "(e.g. fit-dense's) when no fit of this build's recipe "
                         "exists; the fit's recipe is recorded. Without it such a "
                         "module is refit, and logged and recorded as such")
    ap.add_argument("--pool-strict", action="store_true",
                    help="with --pool: refuse instead of refitting a module whose "
                         "only stored fits are another recipe's")
    ap.add_argument("--memory-limit-gb", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1234,
                    help="RNG seed. Default 1234, the lab-wide default, so an "
                         "unflagged build is reproducible. -1 = unseeded (an "
                         "explicit choice to draw fresh). Builds before "
                         "2026-09-25 defaulted to 13: pass --seed 13 to "
                         "reproduce one; its build record or log names it.")
    ap.add_argument("--tail-weight-pow", type=float, default=0.0,
                    help="E112 magnitude-weighted k-means (see fit_module). "
                         "0 = the unweighted objective, bit-identical.")
    ap.add_argument("--tail-weight-from", type=int, default=0,
                    help="apply --tail-weight-pow only to layers >= this "
                         "index (shallow layers are heavy-tailed, E110)")
    ap.add_argument("--plain-lloyd", action="store_true",
                    help="E112's fitter: no scale alternation, max-abs scales. "
                         "Use for BOTH arms of a tail-weighting pair.")
    ap.add_argument("--kmeans", choices=[m.value for m in KMeansMethod],
                    default=KMeansMethod.LLOYD.value,
                    help="centroid update for the first refinement: lloyd "
                         f"({ITERS_LLOYD} passes, the default) or emeans (mini-batch "
                         "EMA k-means, arXiv 2611.09501; recorded in the recipe, so "
                         "--pool never mixes the two)")
    ap.add_argument("--kmeans-epochs", type=int, default=EMEANS_EPOCHS,
                    help="e-means epochs over the point set (--kmeans emeans)")
    ap.add_argument("--kmeans-batch", type=int, default=None,
                    help="e-means mini-batch rows; default kmeans.emeans_batch(n, K)")
    ap.add_argument("--kmeans-all-groups", action="store_true",
                    help=f"fit on every group of a tensor, not the {NFITG}-group "
                         "sample (recorded as sample_groups='all')")
    ap.add_argument("--preflight", action="store_true",
                    help="build ONE module of --geomap (a small real run for "
                         "`vqlab queue --preflight`); the artifact is partial. The "
                         "module is the first one this build's flags actually "
                         "change (with tail weighting: the first layer >= "
                         "--tail-weight-from), else the first; --preflight-module "
                         "names it")
    ap.add_argument("--preflight-module", help="with --preflight: this geomap module")
    a = ap.parse_args()
    for flag in ("pool_strict", "pool_other_recipe", "pool_unknown_recipe"):
        if getattr(a, flag) and not a.pool:
            ap.error(f"--{flag.replace('_', '-')} needs --pool")
    from vqlab import config as _cfg
    _cfg.require_free(a.out, sum(os.path.getsize(f) for f in glob.glob(
        os.path.join(a.artifact, "*.safetensors"))), "geo-build")

    memory.apply_limit(a.memory_limit_gb * GIB)
    rng = np.random.default_rng(None if a.seed < 0 else a.seed)
    geo = read_json(a.geomap)
    if not geo:
        # a no-op build: the output would be the shipped artifact relinked
        raise SystemExit(f"REFUSED: {a.geomap} names no module; nothing to rebuild")
    if a.preflight or a.preflight_module:
        names = list(geo)
        pick = a.preflight_module
        if pick is None and a.tail_weight_pow:
            import re as _re
            pick = next((n for n in names if (m := _re.search(r"layers\.(\d+)\.", n))
                         and int(m.group(1)) >= a.tail_weight_from), None)
        pick = pick or names[0]
        if pick not in geo:
            raise SystemExit(f"--preflight-module {pick!r} is not in the geomap")
        geo = {pick: geo[pick]}
        _log(f"PREFLIGHT: first module only ({next(iter(geo), None)})")
    t_index = Artifact(a.teacher).index
    a_index = {}            # tensor -> (real shard path, its header entry)
    for f in sorted(glob.glob(os.path.join(a.artifact, "*" + EXT))):
        rp = os.path.realpath(f)
        for k, v in fitstore.read_header(rp)[0].items():
            a_index[k] = (rp, v)
    # A geomap name the artifact does not carry (a typo, another family's
    # spelling) would be fit from the teacher and then never swapped in.
    have = {k.rsplit(".", 1)[0] for k in a_index}
    absent = sorted(n for n in geo if n not in have)
    if absent:
        raise SystemExit(f"REFUSED: {len(absent)} geomap module(s) are not in "
                         f"{a.artifact}, e.g. {absent[:3]}")
    # Ragged geometries are refused up front for EVERY module, refit or
    # reused (F97): a reused part's codes cannot be trusted to say IN.
    base_cfg = read_json(pathlib.Path(a.artifact) / "config.json")
    ins = {n: shipped_in(n, base_cfg, a_index) for n in geo}
    for n, g in geo.items():
        check_exact(n, ins[n], int(g["dim"]), int(g["k"]))
    # created only once every refusal above has passed: none leaves a dir
    parts = a.parts or (a.out.rstrip("/") + "_parts")
    os.makedirs(parts, exist_ok=True)

    # ---- reuse: verified by CODEBOOK SHAPE *and* MODULE SHAPE ----
    # The codebook shape only pins (K, d). It does NOT pin the module the fit
    # came from, so a fit for a DIFFERENT model with the same geometry passes
    # it: the 2026-09-15 Flash pool holds 240 d4-K2048 parts whose codes are
    # [256, 512, ...] against Flash's [512, 640, ...] -- another family's
    # experts entirely. Only the `language_model.` name prefix kept those out,
    # which is luck, not verification. The shipped artifact already carries
    # this module at its OLD geometry, and (experts, out) do not change with
    # K or d -- so the shipped codes give a free, exact identity check.
    # Per-part ORIGIN ledger, kept in the parts dir so it survives a resume:
    # a checkpoint that exists says nothing about whether it was fit here, by
    # which recipe, or harvested from another rung (docs/PROVENANCE.md).
    origins_path = os.path.join(parts, "origins.json")
    origins = (read_json(origins_path)
               if os.path.exists(origins_path) else {})

    def _note(fname, rec):
        origins[fname] = rec
        write_json(origins_path, origins, indent=1)

    teacher = fitstore.teacher_slug(a.teacher)
    pool_refit = {}         # module -> the other-recipe store fits it was refit beside
    if a.pool:
        pool, pool_refit = _pool_dir(geo, a.family, teacher, parts, method=_method(a),
                                     allow_unknown=a.pool_unknown_recipe,
                                     allow_other=a.pool_other_recipe,
                                     strict=a.pool_strict)
        a.reuse.append(pool)

    reused = 0
    rejected = []
    for src in a.reuse:
        for f in glob.glob(os.path.join(src, "*" + EXT)):
            n, fd, fk = parse_part(os.path.basename(f))
            if n not in geo:
                continue
            want = part_name(n, geo[n]["dim"], geo[n]["k"])
            dst = os.path.join(parts, want)
            if os.path.exists(dst):
                continue
            # A geometry-stamped name that disagrees is the wrong fit: skip it
            # without paying the load. Legacy unstamped parts fall through to
            # the shape check, which is why that check stays.
            if fd is not None and (fd, fk) != (geo[n]["dim"], geo[n]["k"]):
                continue
            # Shapes come from the safetensors headers: nothing is loaded.
            h, base = fitstore.read_header(f, metadata=True)
            # a dense store fit is keyed by the fitter's source spelling
            key = next((m for m in store_names(n, a.family) if m + ".codebook" in h), n)
            cb = h.get(key + ".codebook")
            if cb is None or tuple(cb["shape"]) != (geo[n]["k"], geo[n]["dim"]):
                continue
            codes = h.get(key + ".codes")
            if codes is None:
                rejected.append((os.path.basename(f), "no codes to compare"))
                continue
            why = experts_out_mismatch(n, a_index, codes["shape"])
            if why:
                rejected.append((os.path.basename(f), why))
                continue
            if key == n:
                shutil.copy(f, dst)
            else:
                # Re-key under the runtime name by rewriting the header only:
                # the tensor bytes and metadata are copied as stored, with no
                # MLX read (a lazy load forced inside a GPU save is the
                # watchdog / silent-zero hazard teacher_weight documents).
                extra = sorted(k for k in h if k != "__metadata__"
                               and k not in {key + s for s in fitstore.VQ_SUFFIXES})
                if extra:
                    raise SystemExit(
                        f"FAIL: {f} holds keys outside {key}'s VQ triple, e.g. "
                        f"{extra[0]}; a re-keyed fit would drop them")
                fitstore.extract(f, h, base, key, dst, as_module=n)
            # The reused part's OWN recipe is whatever its source dir recorded;
            # carry that forward rather than letting it pass as a fit here.
            src_orig = {}
            op = os.path.join(src, "origins.json")
            if os.path.exists(op):
                src_orig = read_json(op).get(os.path.basename(f), {})
            _note(want, {"origin": "reuse", "from": os.path.realpath(f),
                         "sha256": sha256_file(f), "source_origin": src_orig})
            reused += 1
    for fn, why in rejected[:10]:
        _log(f"  REJECTED reuse {fn}: {why}")
    if rejected:
        _log(f"rejected {len(rejected)} reuse candidates on module shape")
    if a.reuse:
        _log(f"reused {reused}/{len(geo)} fits (codebook-shape verified)")

    # ---- fit what is missing ----
    done = 0
    for n in sorted(geo):
        part = os.path.join(parts, part_name(n, geo[n]["dim"], geo[n]["k"]))
        if os.path.exists(part):
            # RESUME MUST VERIFY, NOT ASSUME. A part that exists is not a part
            # that is finished: a fit killed mid-save leaves a truncated file
            # with a valid name, resume skips it, and the failure surfaces
            # much later in assemble as "invalid data offsets ... exceeding
            # the size of the file" -- a corrupt-download message for a file
            # nobody downloaded. Cheap to check, and checkpoints exist
            # precisely because these runs get interrupted.
            try:
                mx.eval(list(mx.load(part).values()))
                done += 1
                continue
            except Exception as e:
                _log(f"  REFITTING {os.path.basename(part)}: unreadable "
                     f"checkpoint ({str(e)[:60]})")
                os.remove(part)
        D, K = int(geo[n]["dim"]), int(geo[n]["k"])
        t0 = time.time()
        W = teacher_weight(a.teacher, t_index, a.family, n)
        check_exact(n, W.shape[2], D, K)
        li = int(n.split("layers.")[1].split(".")[0])
        P = a.tail_weight_pow if li >= a.tail_weight_from else 0.0
        cb, codes, scales = fit_module(W, D, K, rng, tail_pow=P, plain=a.plain_lloyd,
                                       kmeans=KMeansMethod(a.kmeans), epochs=a.kmeans_epochs,
                                       batch=a.kmeans_batch, all_groups=a.kmeans_all_groups)
        del W
        # The same identity check a stored fit must pass, before anything is
        # written or filed: a wrong expert count is never built or stored.
        why = experts_out_mismatch(n, a_index, codes.shape)
        if why:
            raise SystemExit(f"REFUSED: fresh fit of {n}: {why}")
        mx.save_safetensors(part, {n + ".codebook": cb, n + ".codes": codes,
                                   n + ".vq_scales": scales})
        rec = {"origin": "fit", "tool": "geo-build",
               "commit": provenance.code_state()["commit"],
               "fitter": _method(a), "tail_pow": P,
               "run_id": os.environ.get("VQLAB_RUN_ID"),
               "sha256": sha256_file(part)}
        _note(os.path.basename(part), rec)
        # File it in the fit store the moment it exists: a fit is the
        # expensive thing, and the store is what makes it findable later.
        stored = fitstore.put(part, n, a.family, teacher, recipe=rec,
                              store_as=store_name(n, a.family))
        _log(f"    stored {stored['fit_id']} -> {stored['location']}")
        mx.clear_cache()
        done += 1
        _log(f"  {done}/{len(geo)} {n} d{D}-K{K}"
             f"{f' tailw{P:g}' if P else ''} [{time.time()-t0:.0f}s]")

    # ---- assemble: shipped bytes + refit parts + config ----
    dense = a.family in dense_families()
    # Materialized on the CPU stream at load (FINDINGS IV.1): a lazy read
    # forced inside save_safetensors is paid in a GPU command buffer.
    new = {}
    with mx.stream(mx.cpu):
        for f in glob.glob(os.path.join(parts, "*" + EXT)):
            new.update(mx.load(f))
        mx.eval(list(new.values()))
        if dense:                # one layout per geometry (codepack's rule)
            for n, g in geo.items():
                new[n + ".codes"] = dense_codes(new[n + ".codes"], int(g["k"]),
                                                int(g["dim"]), ins[n])
            mx.eval(list(new.values()))
    os.makedirs(a.out, exist_ok=True)
    for f in glob.glob(os.path.join(a.artifact, "*")):
        b = os.path.basename(f)
        # never inherit the PARENT's build record: it describes other bytes
        if b.endswith(EXT) or b == "__pycache__" or b == provenance.RECORD:
            continue
        shutil.copy(os.path.realpath(f), os.path.join(a.out, b))
    cfg_path = os.path.join(a.out, "config.json")
    cfg = read_json(cfg_path)
    # the dense runtime (dense_shim) reads vq_linear; the MoE one vq_modules
    vm_key = next((k for k in ("vq_modules", "vq_linear") if cfg.get(k)),
                  "vq_linear" if dense else "vq_modules")
    vm = cfg.setdefault(vm_key, {})
    for n, g in geo.items():
        # A module ABSENT from vq_modules is the RESTORE case: it shipped
        # unquantized (affine) and is being given a VQ fit for the first
        # time. 397B rungs 2.4/2.6/3.1 shipped layers 57-59 that way -- 171
        # of 180 modules quantized -- so `vm[n]` raised KeyError and the
        # build died after doing all the work. Derive the entry from the
        # tensors actually being written; every field is a shape, so there
        # is nothing to guess.
        # A dense module's entry has the same fields with experts=1: the
        # shipped dense artifacts' vq_linear entries are exactly that, and
        # dense_shim builds its VQLinear from out/in/k/dim/group/pack_bits.
        # A SWAPPED module's shape fields are re-derived the same way: its
        # group in particular is the written scales', not the shipped value.
        # IN is the shipped module's (shipped_in), never read off codes.
        c_, sc_ = new[n + ".codes"], new[n + ".vq_scales"]
        E_, OUT_ = fitstore.experts_out(c_.shape)
        IN_ = ins[n]
        shape = {"experts": E_, "out": OUT_, "in": IN_,
                 "group": IN_ // int(sc_.shape[-1])}
        if n not in vm:
            vm[n] = dict(shape)
            _log(f"  RESTORED {n}: was not in {vm_key} "
                 f"(experts={E_} out={OUT_} in={IN_} group={shape['group']})")
        ent = vm[n]
        ent.update(shape, dim=int(g["dim"]), k=int(g["k"]))
        # pack_bits must describe the BYTES, not the geometry: the loader
        # derives the codes shape from it. Fits made here are packed uint32,
        # but a part harvested from a shipped rung may carry that rung's raw
        # uint8 codes (every shipped d2-K256 module does) -- stamping
        # pack_bits on those makes the runtime expect (.., IN/d*bits/32)
        # words and refuse the (.., IN/d) bytes it gets. (A dense module's
        # codes were brought to codepack's layout above.)
        if c_.dtype == mx.uint32:
            ent["pack_bits"] = int(math.ceil(math.log2(int(g["k"]))))
        else:
            ent.pop("pack_bits", None)
    # A RESTORED module must also leave the affine `quantization` map. The
    # loader walks that map and calls mlx's quantizer on every entry, so a
    # module that is now VQ but still listed affine dies at load with
    # "Unable to quantize model of type VQSwitchLinear" -- measured, not
    # theorised: the first restored 3.1 build assembled cleanly, passed its
    # shape audit, and could not be loaded at all.
    # A refit module that shipped vq-skipzero (sz_codes + row mask) comes
    # out as plain codes: it leaves the skip-zero map (the loader would
    # otherwise look for its sz tensors), and its sz tensors are dropped
    # below like a restored module's affine ones. Untouched modules keep
    # their skip-zero bytes and entries.
    szc = cfg.get("vq_skipzero")
    if isinstance(szc, dict) and isinstance(szc.get("modules"), dict):
        was_sz = [n for n in geo if n in szc["modules"]]
        for n in was_sz:
            szc["modules"].pop(n)
        if was_sz:
            _log(f"  {len(was_sz)} refit modules leave the vq_skipzero map "
                 f"(now plain codes)")
    qmap = cfg.get("quantization")
    if isinstance(qmap, dict):
        gone = [n for n in geo if n in qmap]
        for n in gone:
            qmap.pop(n)
        if gone:
            _log(f"  removed {len(gone)} restored modules from the affine "
                 f"quantization map")
    write_json(cfg_path, cfg, indent=1)
    # ---- RESTORE bookkeeping -------------------------------------------
    # A module that shipped UNQUANTIZED has no `.codes` to swap, so the
    # plain swap loop below would write nothing for it (measured: 9 modules
    # "RESTORED" in config and "ASSEMBLE-DONE: 0 tensors"). Restoring one
    # means three edits the swap path never needs: ADD its VQ tensors, DROP
    # the affine tensors they supersede, and REWRITE the index, because the
    # key set changes. The VQ tensors go into the shard that held the
    # affine ones so the module's bytes stay co-located.
    a_wm = dict(Artifact.open(a.artifact).index)
    restored = [n for n in geo if (n + ".codes") not in a_wm]
    drop, add_to = set(), {}
    for n in restored:
        host = None
        for suf in (".weight", ".scales", ".biases",
                    ".sz_codes", ".sz_scales", ".sz_rowmask", ".sz_shape"):
            if n + suf in a_wm:
                drop.add(n + suf)
                host = host or a_wm[n + suf]
        if host is None:
            raise SystemExit(
                f"FAIL: {n} has neither codes nor affine tensors; there is "
                "nothing to restore and nowhere to put it")
        for suf in (".codes", ".codebook", ".vq_scales"):
            add_to.setdefault(host, []).append(n + suf)
    if restored:
        _log(f"restoring {len(restored)} modules: +{sum(len(v) for v in add_to.values())} "
             f"VQ tensors, -{len(drop)} affine tensors, index rewritten")

    swapped = 0
    wm_out = {k: v for k, v in a_wm.items() if k not in drop}
    for f in sorted(glob.glob(os.path.join(a.artifact, "*" + EXT))):
        rp, b = os.path.realpath(f), os.path.basename(f)
        keys = fitstore.read_header(rp)[0]
        hit = [k for k in keys if k in new]
        adds = add_to.get(b, [])
        dels = [k for k in keys if k in drop]
        dst = os.path.join(a.out, b)
        if os.path.lexists(dst):
            os.remove(dst)
        if not hit and not adds and not dels:
            os.symlink(rp, dst)          # unchanged shard: shipped bytes, no copy
            continue
        # FINDINGS IV.1, as for the parts: every op whose result is saved --
        # the kept tensors' reads and the rank slices of new ones -- is
        # created on the CPU stream and evaluated there. Tensors replaced or
        # dropped are never read.
        with mx.stream(mx.cpu):
            tens = mx.load(rp)
            out = {}
            for k, v in tens.items():
                if k in drop:
                    continue
                out[k] = _at_rank(new[k], len(keys[k]["shape"])) if k in new else v
                swapped += k in new
            for k in adds:               # a dense family writes [OUT, *]
                out[k] = _at_rank(new[k], 2 if dense else 3)
                wm_out[k] = b
            mx.eval(list(out.values()))
        mx.save_safetensors(dst, out)
        del tens, out
        mx.clear_cache()
    # The index is always REWRITTEN with total_size measured from the output
    # shards: a refit at a new K changes shard sizes, and a copied
    # total_size describes the PARENT (the stale-size bug that made exo
    # refuse to place the flagship, 2026-08-21; geo-build kept it until
    # 2026-10-02).
    write_index(a.out, wm_out)
    modules = {}
    for n in sorted(geo):
        fn = part_name(n, geo[n]["dim"], geo[n]["k"])
        modules[n] = {"dim": int(geo[n]["dim"]), "k": int(geo[n]["k"]),
                      "restored": n in restored,
                      **({"refit_beside_other_recipe": pool_refit[n]}
                         if n in pool_refit else {}),
                      **origins.get(fn, {"origin": "resume",
                                         "note": "checkpoint predates origin ledger"})}
    provenance.write_build_record(
        a.out, tool="geo-build", script=__file__, ap=ap, args=a,
        method=_method(a),
        inputs=[("base", a.artifact), ("teacher", a.teacher),
                *[("reuse", r) for r in a.reuse]],
        modules=modules,
        full_hash={os.path.basename(p) for p in glob.glob(os.path.join(a.out, "*"))
                   if not os.path.islink(p)})
    _log(f"ASSEMBLE-DONE: {swapped} tensors swapped, "
         f"{sum(len(v) for v in add_to.values())} tensors added, {len(drop)} dropped "
         f"-> {a.out} ({vm_key} entries rewritten from the written tensors)")


if __name__ == "__main__":
    main()
