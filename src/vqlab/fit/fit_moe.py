#!/usr/bin/env python
"""M2: fused VQ-fit + assemble the REAL 397B codes artifact (no proxy).

vq_397b_fused.py's twin, emitting the M1 runtime format instead of a bf16
reconstruction: each 2-bit expert tensor in --vq-layers becomes

    {mod}.codes      uint8 (K<=256) / uint16   [E, out, in/d]
    {mod}.codebook   fp16                      [K, d]
    {mod}.vq_scales  fp16                      [E, out, in/group]

and the artifact is born SELF-CONTAINED: config.json gains
  "model_file": "model.py"   +   "vq_modules": {path: geometry}
and model.py (generated here from runtime/vq_switch.py + a shim) gives any
stock `pip install mlx-lm` user a working model with zero patching —
mlx_lm.utils.load_model imports the model class from inside the checkpoint.

Scales are FP16-rounded (matches the M1 kernels exactly; the E35 proxies
used bf16 — sub-0.1% referee difference, see M1_KERNEL_PLAN M1e).

Designed to run on a second box while the first grinds its own queue:
  --base     staged LOCAL copy of the shipped artifact (local disk: mmap must not stall)
  --src      bf16 source; over a network share use --stage-dir (cp -> mx.load -> evict)
  --ship-to  after each output shard is written, rsync it to this dir
             (plain file IO, network-share-safe) and delete the local copy so
             base(122G) + output(~40G VQ region) never overflows the disk.

  vqlab fit-moe --base <affine-skeleton-dir> --vq-layers 0-56 --k 256 \
      --out <new-output-dir> --stage-dir <fast-local-scratch> \
      --src "<bf16-source-dir>" \
      --ship-to "<final-artifact-dir>"
"""
import argparse
import gc
import glob
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import NamedTuple

import mlx.core as mx
import numpy as np

from vqlab import _layout
from vqlab import config as _cfg
from vqlab.core.artifacts import (
    codepack,  # --pack: the same packing rule as `vqlab pack`
)
from vqlab.core.artifacts.artifact import Artifact, read_header, write_index
from vqlab.core.box import memory
from vqlab.core.source import expert_src  # shared source-layout loader (incl. unfused)
from vqlab.core.source import fit_store as fitstore
from vqlab.family.registry import FAMILY  # shared registry (family/registry.py)
from vqlab.fit import trellis
from vqlab.fit.recipe import fitter_recipe
from vqlab.records import provenance
from vqlab.runtime.vq_switch import trellis_window
from vqlab.util.fs import GIB, read_json, write_json


class Geom(NamedTuple):
    """One module's geometry. `step` > 0 is a trellis code (fit/trellis.py):
    that many stored bits a subvector, reading a table of K."""
    d: int
    k: int
    step: int = 0


@dataclass
class FitRun:
    """One fit's settings and source tables, passed to every helper (no
    module globals: the fitter is callable as a library function)."""
    args: argparse.Namespace
    G: int                      # VQ scale group
    SRC: pathlib.Path           # bf16 source dir
    OUT: pathlib.Path
    SHIP: pathlib.Path | None   # --ship-to
    GEOM: dict[str, Geom]       # by projection
    TAIL_GEOM: Geom | None
    TAIL_FROM: int | None
    FAM: dict                   # family registry row
    LAYER_SET: frozenset
    base_cfg: dict
    src_idx: dict
    staged: dict = field(default_factory=dict)   # the one staged source shard
    layer_geom: dict[int, Geom] = field(default_factory=dict)  # --layer-geom
    by_input: frozenset = frozenset()                          # --by-input
    dead: dict = field(default_factory=dict)                   # dead_units, one layer


def geom_for(run, li, proj):
    """The Geom for this layer+projection: its --layer-geom, else the tail's,
    else the body's."""
    if li in run.layer_geom:
        return run.layer_geom[li]
    if run.TAIL_GEOM is not None and li >= run.TAIL_FROM:
        return run.TAIL_GEOM
    return run.GEOM[proj]


def parse_dk(text: str) -> Geom:
    """'d4k256' -> Geom(4, 256); 'd2k1024s5' -> a trellis, 5 bits a pair."""
    m = re.fullmatch(r"d(\d+)k(\d+)(?:s(\d+))?", text.strip())
    if m is None:
        raise SystemExit(f"geometry {text!r}: want d<dim>k<K>, or d2k<K>s<bits> for a trellis")
    g = Geom(int(m[1]), int(m[2]), int(m[3] or 0))
    if g.step and (g.d != 2 or not trellis_window(g.k, g.step)):
        raise SystemExit(f"geometry {text!r}: a trellis is d2 with a step under log2(K) bits")
    return g


def parse_layer_geom(text: str) -> dict[int, Geom]:
    """'d4k1024=4,5,8;d4k256=3,7' -> {4: Geom(4, 1024), ..., 7: Geom(4, 256)}. A layer
    named twice is refused: which geometry it meant is not ours to pick."""
    out: dict[int, Geom] = {}
    for part in filter(None, text.split(";")):
        dk, _, layers = part.partition("=")
        for li in map(int, layers.split(",")):
            if li in out:
                raise SystemExit(f"--layer-geom names layer {li} twice")
            out[li] = parse_dk(dk)
    return out


def code_dtype(k):
    return mx.uint8 if k <= 256 else mx.uint16

def layer_of(name):
    try:
        return int(name.split("layers.")[1].split(".")[0])
    except (IndexError, ValueError):
        return -1


def is_vq_target(run, name):
    if run.FAM["target_substr"] not in name:
        return False
    li = layer_of(name)
    if li not in run.LAYER_SET:
        return False
    mod = name.rsplit(".", 1)[0]
    q = run.base_cfg["quantization"].get(mod)
    if not isinstance(q, dict):
        return False
    # a struct base marks experts 2-bit; a family whose SOURCE is already
    # mxfp4 (deepseek_v4) can use its mxfp4 conversion as the base directly
    return q.get("bits") == 2 or (run.FAM.get("src_quant") == "mxfp4"
                                  and q.get("mode") == "mxfp4")

from vqlab.fit.kmeans import kmeans, kmeanspp_init_mx as kmeanspp_init  # noqa: F401

def _shard_path(run, fname):
    if not run.args.stage_dir:
        return str(run.SRC / fname)
    st = pathlib.Path(run.args.stage_dir)
    st.mkdir(parents=True, exist_ok=True)
    local = st / fname
    if fname not in run.staged:
        for old in run.staged.values():
            old.unlink(missing_ok=True)
        run.staged.clear()
        shutil.copy2(run.SRC / fname, local)
        run.staged[fname] = local
    return str(local)


def load_src_expert(run, li, proj):
    # All source layouts (fused-3D half-slice, pre-stacked 3D, unfused
    # per-expert 2D as on glm5_next) live in expert_src.load_expert_stack —
    # including the CPU-stream materialization (IV.1: the lazy shard read of
    # a remote bf16 source stalls on disk INSIDE a GPU command buffer and the
    # Metal watchdog kills the wait; the stream binds at op-creation time, so
    # load AND slice must be created under mx.cpu). _shard_path keeps the
    # staging behaviour: unfused reads are grouped per shard, so the
    # one-staged-shard cache is never thrashed.
    return expert_src.load_expert_stack(run.SRC, run.src_idx, run.FAM, li, proj,
                                        shard_path=lambda f: _shard_path(run, f))


# Weights a trellis table learns from, and its rounds. At K1024, 24 rounds over
# 3M weights left 0.1-1% less held-out error than 12 (Flash blocks 16, 36, F254).
_TRELLIS_SAMPLE, _TRELLIS_ITERS = 6_000_000, 24


def dead_units(run, li):
    """[experts, units] mask of the hidden units a layer's experts never use: the
    second matrix's column is exactly zero, so the unit's row in the first may be
    anything. None unless --drop-dead-units."""
    if not run.args.drop_dead_units:
        return None
    if li not in run.dead:
        run.dead.clear()                     # one layer's mask at a time
        out = load_src_expert(run, li, run.FAM["hidden"][1])
        run.dead[li] = mx.abs(out).max(axis=1) == 0
        mx.eval(run.dead[li])
    return run.dead[li]


def trellis_tensor_codes(run, li, proj, want_shape):
    """vq_tensor_codes for a trellis geometry: -> (steps uint8, table fp16,
    scales fp16, relerr). A --by-input projection is coded one row an input, and
    a dead unit's row gets scale 0 and code 0 (sz-pack drops it)."""
    _, k, step = geom_for(run, li, proj)
    stack = load_src_expert(run, li, proj)
    assert tuple(stack.shape) == tuple(want_shape), (li, proj, stack.shape, want_shape)
    unit_rows = proj == run.FAM.get("hidden", (None,))[0]
    if proj in run.by_input:
        stack, unit_rows = stack.transpose(0, 2, 1), True
    n_exp, n_rows, width = stack.shape
    dead = dead_units(run, li) if unit_rows else None
    alive = np.ones(n_exp * n_rows, bool) if dead is None else ~np.array(dead).reshape(-1)
    stack, alive = stack.reshape(-1, width), np.flatnonzero(alive)
    pick = mx.random.randint(0, len(alive), (max(1, _TRELLIS_SAMPLE // width),))
    pick = mx.sort(mx.array(alive)[pick])
    table = trellis.fit_table(stack[pick].astype(mx.float32), k, step, run.G, _TRELLIS_ITERS)
    codes = np.zeros((n_exp * n_rows, width // 2), np.uint8)
    scales = np.zeros((n_exp * n_rows, width // run.G), np.float16)
    num, den, some = 0.0, 0.0, max(1, 45_000_000 // width)
    for at in np.split(alive, range(some, len(alive), some)):
        rows = stack[mx.array(at)].astype(mx.float32)
        s = trellis.max_abs_scales(rows, run.G)
        w = trellis.encode(rows, s, table, step)
        off = ((trellis.decode(w, s, table, step) - rows) ** 2).sum()
        size = (rows ** 2).sum()
        mx.eval(w, s, off, size)
        codes[at], scales[at] = np.array(trellis.newest_bits(w, step)), np.array(s)
        num, den = num + off.item(), den + size.item()
    mx.clear_cache()
    shape = (n_exp, n_rows)
    return (mx.array(codes.reshape(*shape, -1)), table, mx.array(scales.reshape(*shape, -1)),
            math.sqrt(num / den))


def vq_tensor_codes(run, li, proj, want_shape):
    """Fit one expert tensor -> (codes, codebook fp16, scales fp16, relerr)."""
    args, G = run.args, run.G
    D, K, step = geom_for(run, li, proj)
    if step:
        return trellis_tensor_codes(run, li, proj, want_shape)
    T = load_src_expert(run, li, proj)
    assert tuple(T.shape) == tuple(want_shape), (li, proj, T.shape, want_shape)
    n_exp, out_d, in_d = T.shape
    EC = args.expert_chunk

    def normalize(blk):
        Wg = blk.reshape(-1, in_d // G, G)
        scale = mx.maximum(mx.max(mx.abs(Wg), axis=2, keepdims=True), 1e-6)
        scale = scale.astype(mx.float16).astype(mx.float32)   # SHIPPED rounding
        return (Wg / scale).reshape(-1, D), scale

    # --- codebook from sampled subvectors
    P = args.tail_weight_pow if li >= args.tail_weight_from else 0.0
    samples, sample_w = [], []
    per = max(1, args.sample // max(1, (n_exp // EC)))
    for s in range(0, n_exp, EC):
        sub, sc = normalize(T[s:s + EC].astype(mx.float32))
        idx = mx.random.randint(0, sub.shape[0], (min(per, sub.shape[0]),))
        samples.append(sub[idx])
        if P:
            # scale is per (row, group-of-G); a subvector lives wholly inside
            # one group (G % D == 0) and the flatten order is
            # (rows, groups, G//D, D), so repeating each group's scale G//D
            # times CONSECUTIVELY lines the two up. Getting this wrong is
            # silent: it mislabels which subvectors are the tail.
            ssub = mx.repeat(sc.reshape(-1, in_d // G), G // D,
                             axis=1).reshape(-1)
            # magnitude in ORIGINAL weight units — the same quantity E102
            # bucketed on, lifted from per-weight to per-subvector.
            mag = ssub[idx] * mx.sqrt(mx.sum(sub[idx] ** 2, axis=1))
            sample_w.append(mag ** P)
            mx.eval(sample_w[-1])
        mx.eval(samples[-1])
        del sub, sc
    Xs = mx.concatenate(samples, axis=0)
    Ws = None
    if P:
        Ws = mx.concatenate(sample_w, axis=0)
        Ws = Ws / mx.maximum(mx.mean(Ws), 1e-20)   # mean 1: keeps the fp32
        mx.eval(Ws)                                # scatter sums well-scaled
    C16 = kmeans(Xs, K, args.iters,
                 init=args.init, W=Ws).astype(mx.float16)
    mx.eval(C16)
    del samples, sample_w, Xs, Ws
    Cf = C16.astype(mx.float32)               # assign against SHIPPED values
    cn = mx.sum(Cf * Cf, axis=1)

    # --- assign per chunk; relerr against the bf16 source with shipped values
    codes_parts, scales_parts = [], []
    num = den = 0.0
    step = max(50_000, int(5e8 / K))
    for s in range(0, n_exp, EC):
        blk = T[s:s + EC].astype(mx.float32)
        sub, scale = normalize(blk)
        aparts = []
        for c in range(0, sub.shape[0], step):
            xb = sub[c:c + step]
            aparts.append(mx.argmin(mx.sum(xb * xb, axis=1, keepdims=True)
                                    - 2 * (xb @ Cf.T) + cn[None, :], axis=1))
            mx.eval(aparts[-1])
        a = mx.concatenate(aparts)
        R = (Cf[a].reshape(-1, in_d // G, G) * scale).reshape(blk.shape)
        mx.eval(R)
        num += float(mx.sum((R - blk) ** 2))
        den += float(mx.sum(blk ** 2))
        e = blk.shape[0]
        codes_parts.append(a.astype(code_dtype(K)).reshape(e, out_d, in_d // D))
        scales_parts.append(scale.astype(mx.float16).reshape(e, out_d, in_d // G))
        mx.eval(codes_parts[-1], scales_parts[-1])
        del blk, sub, scale, a, R, aparts
        gc.collect()
        mx.clear_cache()
    del T, Cf
    codes = mx.concatenate(codes_parts, axis=0)
    scales = mx.concatenate(scales_parts, axis=0)
    del codes_parts, scales_parts
    return codes, C16, scales, math.sqrt(num / den)


def ship(run, shard_name):
    if run.SHIP is None:
        return
    run.SHIP.mkdir(parents=True, exist_ok=True)
    src = run.OUT / shard_name
    subprocess.run(["rsync", "-a", str(src), str(run.SHIP) + "/"], check=True)
    src.unlink()


def main(argv=None) -> int:
    memory.cap_cache()
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True,
                    help="output dir. EXISTING SHARDS ARE SKIPPED (the fit RESUMES). "
                         "Do NOT delete this dir to 'start clean' on a retry -- that "
                         "throws away hours of completed, valid work. Two relaunches "
                         "cost ~107 GiB of finished shards to exactly that reflex.")
    ap.add_argument("--vq-layers", required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--dim", type=int, default=4)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--init", choices=("kmeans++", "random"),
                    default="kmeans++",
                    help="codebook seeding. Artifacts built before 08-18 used 'random'.")
    ap.add_argument("--expert-chunk", type=int, default=32)
    ap.add_argument("--family", default="qwen3_5", choices=sorted(FAMILY),
                    help="module naming / source-key family. Default reproduces "
                         "the shipped 397B behaviour exactly.")
    ap.add_argument("--sample", type=int, default=2_000_000)
    ap.add_argument("--stage-dir", default=None)
    ap.add_argument("--ship-to", default=None,
                    help="rsync each finished shard here, then delete local")
    ap.add_argument("--layer-geom", default="",
                    help="geometry of named layers, all projections, over --geom and "
                         "the tail: 'd4k1024=4,5,8;d4k256=3,7' (layer-leverage says "
                         "which layers earn the bits). 'd2k1024s5' is a trellis: "
                         "5 stored bits a pair, a table of 1024 (fit/trellis.py)")
    ap.add_argument("--geom", default=None,
                    help="per-projection geometry override, e.g. "
                         "'gate_proj=d4k256,up_proj=d4k256,down_proj=d8k4096' "
                         "(E36: down_proj prefers d8; gate/up never recovers)")
    ap.add_argument("--seed", type=int, default=1234,
                    help="RNG seed for the k-means++ subsample and centroid "
                         "draws. Default 1234 = seeded, so the fit is "
                         "reproducible from recipe plus seed. Pass -1 for "
                         "unseeded fresh draws — required when measuring a "
                         "noise floor, and the behaviour that produced the "
                         "paper's MoE artifacts.")
    ap.add_argument("--relerr-abort", type=float, default=0.35,
                    help="refit, then abort, if any tensor exceeds this relerr. "
                         "GEOMETRY-DEPENDENT: healthy d4k2048 ~0.19, d2k2048 "
                         "~0.032 — the 0.35 default suits those. d8 runs much "
                         "higher by nature (397B d8k16384 MEAN was 0.3156; "
                         "flash-next d8 worst 0.3539 aborted a run that was "
                         "fine, 2026-08-28) — pass ~0.45 for d8. A collapse "
                         "reads ~1.0 either way.")
    ap.add_argument("--max-refit", type=int, default=2,
                    help="refit attempts for a tensor over --relerr-abort")
    ap.add_argument("--tail-weight-from", type=int, default=0,
                    help="apply --tail-weight-pow only from this layer onward. "
                         "Shallow layers are HEAVY-TAILED (E110: L00-L10 excess "
                         "kurtosis +1.25 vs body -0.38) and magnitude weighting "
                         "destroys them — L00 down_proj went 0.118 -> 0.487 mean "
                         "relerr at p=4 and aborted a 397B fit (E106). The body "
                         "is sub-Gaussian and is where the tail trade is live. "
                         "0 = every layer.")
    ap.add_argument("--tail-weight-pow", type=float, default=0.0,
                    help="MAGNITUDE-WEIGHTED k-means for the codebook fit. 0.0 "
                         "(default) is the unweighted objective every existing "
                         "artifact was fit with — bit-identical code path. p>0 "
                         "weights each training subvector by its WEIGHT-SPACE L2 "
                         "norm to the p: w = (scale_g * ||x||_2)^p, where scale_g "
                         "is the group-64 max-abs the subvector was normalized by "
                         "(64 %% d == 0, so a subvector never straddles two "
                         "groups). p=2 makes Lloyd minimize true weight-space MSE "
                         "instead of normalized-space MSE; p>2 buys the tail at "
                         "the bulk's expense. WHY (E102): k-means minimizes "
                         "AVERAGE distortion, so at low K it packs centroids into "
                         "the dense middle and abandons the rare large weights "
                         "that dominate the output — measured as a monotonic "
                         "crossover, better on |w| 0-90 pct, worse on 99-100. "
                         "Only expected to matter where centroids are scarce; at "
                         "K2048/K8192 the codebook already serves both.")
    ap.add_argument("--tail-from", type=int, default=None,
                    help="first layer index of the TAIL (see --tail-geom)")
    ap.add_argument("--tail-geom", default=None,
                    help="geometry for layers >= --tail-from, e.g. 'd2k2048', "
                         "applied to all three projections. Spends bytes where "
                         "they help: E25/E29 put the 397B knee at ~tail30 of 60. "
                         "This is a QWEN-FAMILY law and does NOT transfer to "
                         "gemma (LADDER_GEMMA.md:180; gemma vq-tail10 scored "
                         "BELOW flat K256, 76.92 vs 79.81).")
    ap.add_argument("--pack", action="store_true",
                    help="pack codes to their true bit width as each shard is "
                         "written (same rule and bytes as `vqlab pack`: K256 stays "
                         "uint8, NSUB %% 32 != 0 stays unpacked), so unpacked K>256 "
                         "uint16 codes never land on disk. The output is the "
                         "packed artifact, bundled by add_model_file.py; byte for "
                         "byte what fit-then-`vqlab pack` writes "
                         "(tests/test_fit_pack.py).")
    ap.add_argument("--pack-unaligned", action="store_true",
                    help="with --pack: also pack NSUB %% 32 != 0 tensors (same "
                         "GPU-pending gate as `vqlab pack --pack-unaligned`)")
    ap.add_argument("--by-input", default="",
                    help="projections stored one row an INPUT (trellis geometries only): "
                         "'fc2'. For the matrix after a ReLU, whose zero inputs then cost "
                         "nothing (vq_switch.VQSwitchByInput)")
    ap.add_argument("--drop-dead-units", action="store_true",
                    help="hidden units whose column in the second matrix is exactly zero "
                         "get scale 0 in both matrices (lossless; needs the family's "
                         "'hidden' pair and the second one --by-input). Run `vqlab "
                         "sz-pack` after the fit to drop their rows")
    args = ap.parse_args(argv)
    if args.pack_unaligned and not args.pack:
        raise SystemExit("--pack-unaligned needs --pack")
    # Disk preflight: every base shard not yet written is rewritten; codes for
    # K > 256 are written unpacked (uint16, ~2x) unless --pack.
    _cfg.require_free(args.out, int(sum(
        os.path.getsize(f) for f in glob.glob(os.path.join(args.base, "*.safetensors"))
        if not os.path.exists(os.path.join(args.out, os.path.basename(f))))
        * (2 if args.k > 256 and not args.pack else 1)), "fit-moe")

    # SEEDING. mx.random is process-global, so seeding once here covers every
    # random draw in this fitter: the k-means++ subsample (kmeanspp), the first
    # centroid, the k-means++ selection draw, and the random-init path. No numpy
    # RNG is used.
    #
    # Default is SEEDED. Note this DIVERGES from the fitter that produced the
    # paper's MoE artifacts, which had no seed at all and whose every build is a
    # single unseeded draw — upstream keeps that file unseeded on purpose so the
    # vintage-comparison arms stay valid. Use `--seed -1` for the historical
    # behaviour: it is the pre-seeding code path exactly (no seed call), and it
    # is what you want when MEASURING a noise floor, where independent draws are
    # the point. Seeding is necessary but not sufficient for bitwise
    # reproducibility: with the RNG pinned, ~0.01% of codes still differ from a
    # second, unidentified nondeterminism source. See METHODOLOGY.md §3.
    if args.seed >= 0:
        mx.random.seed(args.seed)
        print(f"SEEDED mx.random with {args.seed} — this fit is reproducible "
              f"from its recipe plus this seed (but not bitwise; see docs)",
              flush=True)
    else:
        print("UNSEEDED (--seed -1) — this fit is a fresh draw", flush=True)

    BASE, SRC, OUT = pathlib.Path(args.base), pathlib.Path(args.src), pathlib.Path(args.out)

    # Records (docs/PROVENANCE.md): every fit is filed in the fit store with this
    # recipe, and the artifact gets a build record at the end.
    TEACHER = fitstore.teacher_slug(SRC)
    # The fitter settings in the shared recipe vocabulary (fit/recipe.py), so
    # geo-build --pool can tell whether a fit-moe fit is its recipe.
    METHOD = {**fitter_recipe(init=args.init, lloyd_iters=args.iters,
                              sample_rows=args.sample, group=args.group,
                              alternation_rounds=0, scales="max-abs", seed=args.seed,
                              rng="mx.random", tail_weight_pow=args.tail_weight_pow,
                              tail_weight_from=args.tail_weight_from),
              "tail_from": args.tail_from, "tail_geom": args.tail_geom,
              "geom": args.geom, "dim": args.dim, "k": args.k,
              "by_input": args.by_input, "drop_dead_units": args.drop_dead_units,
              "relerr_abort": args.relerr_abort, "max_refit": args.max_refit}
    RECIPE = {"origin": "fit", "tool": "fit-moe", "run_id": os.environ.get("VQLAB_RUN_ID"),
              "commit": provenance.code_state()["commit"], "fitter": METHOD}
    SHIP = pathlib.Path(args.ship_to) if args.ship_to else None
    # "LO-HI" range, or a comma list ("3,8,11") for leverage-guided scatter
    # fits. LAYER_SET is the membership test; LO/HI remain for range prints
    # and --tail-from, which stays range-based.
    if "," in args.vq_layers:
        LAYER_SET = frozenset(int(x) for x in args.vq_layers.split(","))
        LO, HI = min(LAYER_SET), max(LAYER_SET)
    else:
        _lo, _, _hi = args.vq_layers.partition("-")   # "30" or "0-56"
        LO, HI = int(_lo), int(_hi or _lo)
        LAYER_SET = frozenset(range(LO, HI + 1))
    G = args.group

    # FAMILY TABLE. Default is qwen3_5 and is BIT-IDENTICAL to the behaviour that
    # produced the shipped 397B artifacts — the constants below are exactly what
    # was hardcoded before. gemma4 differs only in the module substring and the
    # source-key template; its fused gate_up stack and split axis are the same
    # (mlx_lm gemma4_text.py:627 splits axis=-2 of a rank-3 [E,2I,H], which IS
    # axis 1, the same OUT-dim half-slice used here).
    FAM = FAMILY[args.family]

    # per-projection (D, K); default = the uniform --dim/--k
    GEOM = {p: Geom(args.dim, args.k) for p in FAM["proj"]}
    if args.geom:
        for part in args.geom.split(","):
            proj, dk = part.split("=")
            assert proj in GEOM, proj
            GEOM[proj] = parse_dk(dk)

    # tail override: layers >= TAIL_FROM use TAIL_GEOM for every projection
    TAIL_GEOM, TAIL_FROM = None, args.tail_from
    if args.tail_geom:
        assert TAIL_FROM is not None, "--tail-geom requires --tail-from"
        TAIL_GEOM = parse_dk(args.tail_geom)
    LAYER_GEOM = parse_layer_geom(args.layer_geom)
    if unfitted := sorted(set(LAYER_GEOM) - LAYER_SET):
        raise SystemExit(f"--layer-geom names layers outside --vq-layers: {unfitted}")


    base_idx = Artifact(BASE).index
    src_idx = Artifact(SRC).index
    base_cfg = read_json(BASE / "config.json")

    _fam_probe = expert_src.probe_key(FAM, src_idx, LO)
    if not any(k.startswith(_fam_probe.rsplit(".", 1)[0]) or k == _fam_probe
               for k in src_idx):
        _near = [k for k in list(src_idx) if "mlp" in k or "expert" in k][:3]
        raise SystemExit(
            f"FAIL: this source does not match --family {args.family!r}.\n"
            f"  expected key like: {_fam_probe}\n"
            f"  source has e.g.:   " + ("\n                     ".join(_near) or "(no mlp/expert keys)") + "\n"
            "To onboard a new model family: add its key template to FAMILY "
            "(src/vqlab/family/registry.py) AND run docs/ONBOARDING.md's "
            "characterisation pass first. If the family is right, check the "
            "source dir (HF vs mlx layout differ; see family/registry.py comments).")
    BY_INPUT = frozenset(filter(None, args.by_input.split(",")))
    if BY_INPUT - set(FAM["proj"]):
        raise SystemExit(f"--by-input: not a projection of {args.family}: "
                         f"{sorted(BY_INPUT - set(FAM['proj']))}")
    if args.drop_dead_units and FAM.get("hidden", (None, None))[1] not in BY_INPUT:
        raise SystemExit("--drop-dead-units needs a family with a 'hidden' projection pair "
                         "and its second projection in --by-input")
    run = FitRun(args=args, G=G, SRC=SRC, OUT=OUT, SHIP=SHIP, GEOM=GEOM,
                 TAIL_GEOM=TAIL_GEOM, TAIL_FROM=TAIL_FROM, FAM=FAM,
                 LAYER_SET=LAYER_SET, base_cfg=base_cfg, src_idx=src_idx,
                 layer_geom=LAYER_GEOM, by_input=BY_INPUT)


    # ---- plan -----------------------------------------------------------------
    targets = sorted({n.rsplit(".", 1)[0] for n in base_idx if is_vq_target(run, n)})
    plain = [m for m in targets if m.rsplit(".", 1)[1] in BY_INPUT
             and not geom_for(run, layer_of(m), m.rsplit(".", 1)[1]).step]
    if plain:
        raise SystemExit(f"--by-input needs a trellis geometry; modules without one: {plain}")


    if any(g.step for g in (*GEOM.values(), *LAYER_GEOM.values(), *filter(None, [TAIL_GEOM]))) \
            and not args.pack:
        raise SystemExit("a trellis geometry needs --pack (the runtime reads it packed only)")

    def priced(g):
        return (f"d{g.d}k{g.k}{f's{g.step}' if g.step else ''} "
                f"({codepack.stored_bpw(g.d, g.k, G, g.step):.2f} bpw stored)")

    geom_str = ", ".join(f"{p}={priced(g)}" for p, g in GEOM.items())
    if TAIL_GEOM is not None:
        geom_str += f"  ||  TAIL layers {TAIL_FROM}-{HI}: {priced(TAIL_GEOM)}"
    if LAYER_GEOM:
        geom_str += f"  ||  per layer: {args.layer_geom}"
    print(f"base {BASE.name}: {len(targets)} expert tensors -> CODES "
          f"(layers {LO}-{HI})  {geom_str}", flush=True)
    if not targets:
        raise SystemExit("no 2-bit expert tensors in range")

    OUT.mkdir(parents=True, exist_ok=True)
    new_cfg = json.loads(json.dumps(base_cfg))
    vq_modules = {}
    for m in targets:
        new_cfg["quantization"].pop(m, None)
        new_cfg.get("quantization_config", {}).pop(m, None)

    t0 = time.time()
    out_map, errs = {}, []
    shard_sizes = {}
    shards = sorted(set(base_idx.values()))
    for si, sh in enumerate(shards):
        dst = OUT / sh
        def _complete(f):
            # A shard is resumable only if its safetensors header parses AND the
            # header-declared payload matches the bytes on disk. Existence alone
            # is NOT enough: a file caught mid-transfer is indistinguishable from
            # a finished one by name, and the skip would then bake a truncated
            # shard into the artifact silently. (Caught live: model-00005 at
            # 3.6/8.2 GiB during a resume-copy. Same failure family as the
            # tokenizer that loaded and encoded nothing.)
            try:
                hdr, base = read_header(f, with_base=True)
                want = base + max(v["data_offsets"][1] for v in hdr.values())
                return f.stat().st_size == want
            except Exception:
                return False

        shipped = SHIP / sh if SHIP else None
        if dst.exists() and not _complete(dst):
            print(f"[{si+1}/{len(shards)}] {sh} PARTIAL on disk — refitting it",
                  flush=True)
            dst.unlink()
        if dst.exists() or (shipped is not None and shipped.exists()):
            for k in (k for k, v in base_idx.items() if v == sh):
                mod = k.rsplit(".", 1)[0]
                if is_vq_target(run, k):
                    # codes live in the shard that holds the module's .weight
                    # (its .scales may sit in the next shard)
                    for suf in (".codes", ".codebook", ".vq_scales"):
                        out_map[mod + suf] = base_idx.get(mod + ".weight", sh)
                else:
                    out_map[k] = sh
            have = dst if dst.exists() else shipped
            shard_sizes[sh] = have.stat().st_size
            print(f"[{si+1}/{len(shards)}] {sh} exists, skip", flush=True)
            continue
        # Materialize the BASE shard ON THE CPU STREAM. Tensors we pass through
        # untouched go into `new` still LAZY, so the only pending work when
        # mx.save_safetensors fires below is this read — and it would then be paid
        # INSIDE a GPU command buffer, where a slow (e.g. network-mounted) read
        # trips the Metal watchdog. That failure presents at the SAVE, which is
        # misleading: the write is fine, the read never happened yet. General rule:
        # any lazy read still pending when a save forces evaluation is paid inside
        # a GPU command buffer. Stream binds at op creation, so the load must be
        # created here, not merely evaluated here.
        with mx.stream(mx.cpu):
            data = mx.load(str(BASE / sh))
            # This eval is LOAD-BEARING, not belt-and-braces. Empirical, two runs
            # on the same box differing only in this line (08-20): with it, 65 min
            # clean; without it (cpu-stream creation only), watchdog kill at the
            # save, original traceback. So creation-under-cpu is necessary but not
            # sufficient -- the deferred read still lands on a GPU command buffer
            # when save forces it. It also costs ~2x per tensor by materialising
            # the full base shard eagerly. Both facts are measured. Do not
            # "optimise" this line out.
            mx.eval(list(data.values()))
        new = {}
        done = set()
        for name, val in data.items():
            if is_vq_target(run, name):
                mod = name.rsplit(".", 1)[0]
                if mod in done:
                    continue
                # A module's tensors can straddle a shard boundary (mlx-community
                # DeepSeek-V4: layer 1's switch_mlp .weight in one shard, .scales
                # in the next). Fit it ONCE, in the shard holding .weight; in any
                # other shard its tensors are simply dropped.
                if base_idx.get(mod + ".weight", sh) != sh:
                    continue
                proj = mod.rsplit(".", 1)[1]
                li = layer_of(mod)
                if mod + ".scales" in data:
                    sc = data[mod + ".scales"]
                else:
                    with mx.stream(mx.cpu):
                        sc = mx.load(str(BASE / base_idx[mod + ".scales"]))[mod + ".scales"]
                        mx.eval(sc)
                bg = base_cfg["quantization"][mod].get("group_size", G)
                want = (sc.shape[0], sc.shape[1], sc.shape[2] * bg)
                codes, cb, vsc, err = vq_tensor_codes(run, li, proj, want)
                # SANITY GATE. kmeans init is random and unseeded, and a fit can
                # collapse: tail30 (08-18) produced L26 down_proj at relerr
                # 1.0000 (reconstruction ~= zero, i.e. that weight destroyed)
                # plus four more >0.12, while the SAME layers fitted cleanly at
                # 0.032 in tail20. Non-deterministic, so retry with a fresh init;
                # a silently broken tensor must never reach an artifact.
                for attempt in range(args.max_refit):
                    if err <= args.relerr_abort:
                        break
                    print(f"    !! L{li:02d} {proj} relerr {err:.4f} > "
                          f"{args.relerr_abort} — refit {attempt + 1}/"
                          f"{args.max_refit}", flush=True)
                    codes, cb, vsc, err = vq_tensor_codes(run, li, proj, want)
                if err > args.relerr_abort:
                    sys.exit(f"FATAL: L{li} {proj} relerr {err:.4f} still above "
                             f"{args.relerr_abort} after {args.max_refit} refits. "
                             f"The fit is unstable for this tensor — do not ship "
                             f"this artifact.")
                pd, pk, step = geom_for(run, li, proj)
                pbits = 0
                if args.pack:
                    # pack HERE, before the shard is written: the uint16 codes
                    # never reach the disk (devlist #13)
                    codes, pbits = codepack.pack_codes(
                        mod, codes, 1 << step if step else pk, args.pack_unaligned,
                        always=bool(step))
                new[mod + ".codes"] = codes
                new[mod + ".codebook"] = cb
                new[mod + ".vq_scales"] = vsc
                vq_modules[mod] = {"experts": want[0], "out": want[1],
                                  "in": want[2], "k": pk, "dim": pd, "group": G}
                if pbits:
                    vq_modules[mod]["pack_bits"] = pbits
                if proj in run.by_input:
                    vq_modules[mod]["by_input"] = True
                errs.append(err)
                done.add(mod)
                print(f"    L{li:02d} {proj:10s} relerr {err:.4f}", flush=True)
                del codes, cb, vsc
                gc.collect()
                mx.clear_cache()
            elif name.rsplit(".", 1)[0] in done:
                continue
            else:
                new[name] = val
        tmp = OUT / sh.replace(".safetensors", ".tmp.safetensors")
        # --pack writes the header metadata `vqlab pack` writes, so the shard is
        # byte for byte the after-the-fact pack of the unpacked one
        if args.pack:
            mx.save_safetensors(str(tmp), dict(sorted(new.items())), metadata={"format": "mlx"})
        else:
            mx.save_safetensors(str(tmp), new)
        tmp.rename(dst)
        # File this shard's fits in the fit store BEFORE ship() can move the
        # shard: the fits are the expensive part and must outlive the candidate.
        for _m in sorted(done):
            _pd, _pk, _step = geom_for(run, layer_of(_m), _m.rsplit(".", 1)[1])
            fitstore.put(dst, _m, args.family, TEACHER,
                         recipe={**RECIPE, "fitter": {**RECIPE["fitter"], "dim": _pd, "k": _pk,
                                                                 **({"trellis_step": _step,
                                                                     "sample_rows": _TRELLIS_SAMPLE,
                                                                     "lloyd_iters": _TRELLIS_ITERS}
                                                                    if _step else {})}})
        shard_sizes[sh] = dst.stat().st_size
        for k in new:
            out_map[k] = sh
        del data, new
        gc.collect()
        mx.clear_cache()
        ship(run, sh)
        print(f"[{si+1}/{len(shards)}] {sh}  ({time.time()-t0:.0f}s)", flush=True)

    # vq_modules may be partial on resume — rebuild for every target from config
    for m in targets:
        if m not in vq_modules:
            q = base_cfg["quantization"][m]
            # shapes recoverable only from the base scales tensor; load lazily
            sc = mx.load(str(BASE / base_idx[m + ".scales"]))[m + ".scales"]
            # geom_for, NOT GEOM: this rebuild runs for shards SKIPPED on resume,
            # and GEOM alone ignores --tail-geom — a resumed tail shard would get
            # stamped with the SHALLOW K and the runtime would decode against the
            # wrong codebook size, silently. (Latent until a tail run resumes;
            # audited tonight's rung's config — it did not fire.)
            li = int(re.search(r"layers\.(\d+)\.", m).group(1))
            pd, pk, step = geom_for(run, li, m.rsplit(".", 1)[1])
            # the BASE's group (32 for an mxfp4 base), not the VQ group
            vq_modules[m] = {"experts": sc.shape[0], "out": sc.shape[1],
                             "in": sc.shape[2] * q.get("group_size", G),
                             "k": pk, "dim": pd, "group": G}
            if m.rsplit(".", 1)[1] in run.by_input:
                vq_modules[m]["by_input"] = True
            if args.pack:
                # a resumed shard was packed by the same rule when it was written
                _pb = step or codepack.pack_bits_for(pk, vq_modules[m]["in"] // pd,
                                                     args.pack_unaligned)
                if _pb:
                    vq_modules[m]["pack_bits"] = _pb

    new_cfg["model_file"] = "model.py"
    new_cfg["vq_modules"] = vq_modules

    write_index(OUT, out_map)          # total_size = tensor bytes of the shards written
    tsz = sum(shard_sizes.values())    # on-disk bytes, for the closing summary line
    write_json(OUT / "config.json", new_cfg, indent=1)

    # ---- model.py: vq_switch runtime + loader shim, one self-contained file ---
    runtime = _layout.runtime_file("vq_switch.py").read_text()
    from vqlab.runtime.arch_resolve import PRELUDE as _ARCH_PRELUDE
    shim = '''

# ---------------------------------------------------------------------------
# mlx_lm `model_file` shim: stock mlx_lm imports Model/ModelArgs from THIS
# file (it lives inside the checkpoint). We reuse the registry architecture
# and swap each VQ'd expert module for VQSwitchLinear before weights load.
# ---------------------------------------------------------------------------
import importlib as _importlib
import json as _json
import pathlib as _pathlib

_cfg = _json.load(open(_pathlib.Path(__file__).parent / "config.json"))
''' + _ARCH_PRELUDE + '''


class Model(_arch.Model):
    def __init__(self, args):
        super().__init__(args)
        for _path, _m in _cfg.get("vq_modules", {}).items():
            _obj = self
            _parts = _path.split(".")
            for _c in _parts[:-1]:
                _obj = _obj[int(_c)] if _c.isdigit() else getattr(_obj, _c)
            _ct = mx.uint8 if _m["k"] <= 256 else mx.uint16
            setattr(_obj, _parts[-1], VQSwitchLinear(
                mx.zeros((_m["experts"], _m["out"], _m["in"] // _m["dim"]),
                         dtype=_ct),
                mx.zeros((_m["k"], _m["dim"]), dtype=mx.float16),
                mx.zeros((_m["experts"], _m["out"], _m["in"] // _m["group"]),
                         dtype=mx.float16),
                group_size=_m["group"],
            ))
'''
    (OUT / "model.py").write_text(runtime + shim)

    for extra in BASE.iterdir():
        if extra.is_file() and extra.suffix != ".safetensors" \
                and extra.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copy2(extra, OUT / extra.name)

    if args.pack:
        # The shim above only knows unpacked codes. Bundle the packed artifact the
        # way `vqlab pack` does (add_model_file reads pack_bits/in from the config
        # just written), so model.py and config match fit-then-pack.
        subprocess.run([sys.executable, str(_layout.find("add_model_file.py")),
                        "--artifact", str(OUT), "--group", str(G)], check=True)

    provenance.write_build_record(
        OUT, tool="fit-moe", script=__file__, ap=ap, args=args, method=METHOD,
        inputs=[("base", BASE), ("teacher", SRC)],
        modules={m: {**v, "origin": "fit"} for m, v in vq_modules.items()})

    if SHIP is not None:
        for f in OUT.iterdir():
            if f.is_file():
                subprocess.run(["rsync", "-a", str(f), str(SHIP) + "/"], check=True)

    print(f"\ndone in {time.time()-t0:.0f}s  {tsz/GIB:.1f} GiB total "
          f"-> {SHIP or OUT}")
    print(f"VQ'd {len(errs)} tensors, mean relerr {sum(errs)/max(len(errs),1):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
